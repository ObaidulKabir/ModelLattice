"""Connection health: endpoint uptime (OpenRouter publishes it per
endpoint), limits on uptime and quantization, and p95 latency measured from
ModelLattice's own evaluation calls (app/monitoring/latency.py).
"""
import datetime as dt

from sqlalchemy import func, select

import app.connectors.openrouter as openrouter
from app.connectors.base import RawEndpoint, RawOffering, ingest
from app.models.catalog import Deployment, Model, Offering, Provider
from app.models.evaluation import EvalResult, EvalRun
from app.models.measurement import EvidenceSource, Measurement
from app.models.pricing import PricePoint
from app.models.types import EvidenceType, PriceType, ProviderType
from app.monitoring import latency
from app.monitoring.latency import MIN_CALLS, p95, refresh_latency

NOW = dt.datetime.now(dt.timezone.utc)
PROFILE = "structured-extraction@1"


def _ep(route, price=1.0, uptime=None, quantization="fp8"):
    return RawEndpoint(
        route=route, host_name=route.split("/")[0].title(), quantization=quantization, status=0, context_tokens=100_000,
        price_input_per_token_usd=price / 1e6, price_output_per_token_usd=price / 1e6, uptime_1d=uptime,
    )


def _ingest(db, endpoints, slug="acme/one"):
    evidence = EvidenceSource(type=EvidenceType.OFFICIAL_DOC.value, uri=openrouter.MODELS_URL, collected_at=NOW)
    db.add(evidence)
    db.flush()
    raw = RawOffering(
        developer_name="Acme", model_family=slug, model_version=None, provider_model_name=slug, modalities=["text"],
        context_length=100_000, supports_tool_calling=True, supports_json_schema_output=True, supports_vision_input=False,
        price_input_per_token_usd=1e-6, price_output_per_token_usd=1e-6,
        endpoints=endpoints, endpoints_source_uri=openrouter.ENDPOINTS_URL.format(listing=slug),
    )
    return ingest(db, "OpenRouter", ProviderType.HOST.value, [raw], evidence)


def _recommend(client, **constraints):
    resp = client.post("/v1/recommend", json={"task_profile": PROFILE, "policy": "cost_first", "constraints": constraints})
    assert resp.status_code == 200, resp.text
    return resp.json()


# --- uptime ---------------------------------------------------------------------------------


def test_uptime_is_read_as_a_percent_or_left_unknown():
    payload = {"data": {"endpoints": [
        {"tag": "a", "uptime_last_1d": 99.5, "uptime_last_5m": 0},
        {"tag": "b", "uptime_last_1d": None},
        {"tag": "c", "uptime_last_1d": 140},
        {"tag": "d", "uptime_last_1d": "100"},
    ]}}
    assert [e.uptime_1d for e in openrouter.parse_endpoints(payload)] == [99.5, None, None, None]


def test_uptime_is_refreshed_every_run_without_new_evidence(db_session):
    _ingest(db_session, [_ep("a/fp8", uptime=99.0)])
    sources = db_session.scalar(select(func.count()).select_from(EvidenceSource))
    _ingest(db_session, [_ep("a/fp8", uptime=91.5)])
    endpoint = db_session.execute(select(Deployment).where(Deployment.route == "a/fp8")).scalar_one()
    assert endpoint.uptime_1d == 91.5
    assert db_session.scalar(select(func.count()).select_from(EvidenceSource)) == sources + 1  # only the run's listing row


def test_min_uptime_skips_endpoints_below_it_and_flags_unknown_ones(client, db_session):
    _ingest(db_session, [_ep("cheap/fp8", 0.1, uptime=80.0), _ep("solid/fp8", 1.0, uptime=99.9), _ep("quiet/fp8", 0.5)])
    rec = _recommend(client, min_uptime_percent=99)["recommendations"][0]
    assert [e["route"] for e in rec["endpoints"]] == ["solid/fp8", "quiet/fp8"]  # checked ones first, then unknown
    assert rec["endpoints"][0]["uptime_1d_percent"] == 99.9 and rec["endpoints"][0]["uptime_checked_at"]
    assert rec["endpoints"][1]["unverified_constraints"] == ["min_uptime_percent"]
    assert rec["unverified_constraints"] == [] and rec["connection"]["request_options"]["provider"]["order"][0] == "solid/fp8"
    assert any("99.9% uptime over the last day" in w for w in rec["why"])

    out = _recommend(client, min_uptime_percent=99.95)
    assert out["recommendations"][0]["unverified_constraints"] == ["min_uptime_percent"]  # only quiet/fp8 is left


def test_every_endpoint_below_the_uptime_floor_excludes_the_offering(client, db_session):
    _ingest(db_session, [_ep("a/fp8", uptime=80.0), _ep("b/fp8", uptime=90.0)])
    out = _recommend(client, min_uptime_percent=95)
    assert out["excluded"][0]["reason"] == "no endpoint meets the request: of its 2 endpoints, 2 below the required uptime"


def test_without_endpoint_data_uptime_and_quantization_are_unverified(client, db_session):
    _ingest(db_session, None)
    rec = _recommend(client, min_uptime_percent=90, min_quantization_bits=8)["recommendations"][0]
    assert rec["unverified_constraints"] == ["min_quantization_bits", "min_uptime_percent"]


# --- quantization ---------------------------------------------------------------------------


def test_min_quantization_bits(client, db_session):
    _ingest(db_session, [
        _ep("q4/fp4", 0.1, quantization="fp4"), _ep("q8/mxfp8", 0.3, quantization="mxfp8"),
        _ep("odd/x", 0.2, quantization="q5_k_m"), _ep("full/bf16", 1.0, quantization="bf16"),
    ])
    at8 = _recommend(client, min_quantization_bits=8)["recommendations"][0]
    assert [e["route"] for e in at8["endpoints"]] == ["q8/mxfp8", "full/bf16", "odd/x"]  # an unknown name is not guessed
    assert at8["endpoints"][2]["unverified_constraints"] == ["min_quantization_bits"]
    at16 = _recommend(client, min_quantization_bits=16)["recommendations"][0]
    assert [e["route"] for e in at16["endpoints"]] == ["full/bf16", "odd/x"]


def test_quantization_bits_must_be_a_known_width(client):
    resp = client.post("/v1/recommend", json={"task_profile": PROFILE, "constraints": {"min_quantization_bits": 12}})
    assert resp.status_code == 422 and "min_quantization_bits" in resp.text


def test_select_takes_both_limits_and_says_so(client, db_session):
    _ingest(db_session, [_ep("q4/fp4", 0.1, uptime=99.9, quantization="fp4"), _ep("q8/fp8", 0.3, uptime=99.9)])
    resp = client.post("/v1/select", json={"constraints": {"min_uptime_percent": 99.5, "min_quantization_bits": 8}})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "endpoint uptime >= 99.5% over the last day" in body["interpretation"]["hard_requirements"]
    assert "endpoint quantization >= 8-bit" in body["interpretation"]["hard_requirements"]
    assert [e["route"] for e in body["candidates"][0]["endpoints"]] == ["q8/fp8"]


def test_mcp_tools_take_both_limits(db_session, monkeypatch):
    from sqlalchemy.orm import sessionmaker

    from mcp_server import server

    monkeypatch.setattr(server, "SessionLocal", sessionmaker(bind=db_session.get_bind(), autoflush=False, autocommit=False))
    _ingest(db_session, [_ep("q4/fp4", 0.1, uptime=99.9, quantization="fp4"), _ep("q8/fp8", 0.3, uptime=99.9)])
    rec = server.recommend_model(PROFILE, policy="cost_first", min_quantization_bits=8, min_uptime_percent=99)
    assert [e["route"] for e in rec["recommendations"][0]["endpoints"]] == ["q8/fp8"]
    sel = server.select_models(min_quantization_bits=8)
    assert [e["route"] for e in sel["candidates"][0]["endpoints"]] == ["q8/fp8"]


# --- latency from ModelLattice's own calls ---------------------------------------------------------


def test_p95_is_the_nearest_rank():
    assert p95(list(range(100, 2001, 100))) == 1900.0  # 20 values: the 19th
    assert p95([5]) == 5.0


def _offering(db, name):
    host = db.query(Provider).filter_by(name="Host").first()
    if host is None:
        host = Provider(name="Host", type="both")
        db.add(host)
        db.flush()
    model = Model(family=name, developer_id=host.id, modalities=["text"])
    db.add(model)
    db.flush()
    o = Offering(model_id=model.id, provider_id=host.id, provider_model_name=name, api_features={})
    db.add(o)
    db.flush()
    for price_type in (PriceType.INPUT_TOKEN, PriceType.OUTPUT_TOKEN):
        db.add(PricePoint(offering_id=o.id, price_type=price_type.value, unit="per_1m_tokens", amount=1.0,
                          effective_from=NOW, last_verified_at=NOW))
    db.commit()
    return o


def _calls(db, offering, latencies, profile=("structured-extraction", 1), at=NOW, **raw):
    run = EvalRun(task_profile_key=profile[0], task_profile_version=profile[1], offering_id=offering.id)
    db.add(run)
    db.flush()
    for i, ms in enumerate(latencies):
        db.add(EvalResult(eval_run_id=run.id, task_id=f"t{i}", score=1.0, latency_ms=ms, raw=dict(raw), created_at=at))
    db.commit()


def _rows(db, offering):
    return db.execute(
        select(Measurement).where(Measurement.subject_id == offering.id, Measurement.attribute_key == "p95_latency_ms")
        .order_by(Measurement.observed_at)
    ).scalars().all()


def test_latency_is_written_per_task_profile_and_overall(db_session):
    o = _offering(db_session, "acme-one")
    _calls(db_session, o, range(100, 2001, 100))
    _calls(db_session, o, [9_000] * 5, infrastructure_failure=True)  # no response: not a latency
    summary = refresh_latency(db_session)
    rows = {(m.context or {}).get("task_profile"): m for m in _rows(db_session, o)}
    assert summary.written == 2
    assert rows[PROFILE].value == {"raw": 1900} and rows[PROFILE].sample_size == 20
    assert rows[None].value == {"raw": 1900} and rows[None].unit == "ms"
    source = db_session.get(EvidenceSource, rows[PROFILE].evidence_id)
    assert source.type == "platform_eval" and source.uri == latency.SOURCE_URI


def test_too_few_calls_write_nothing(db_session):
    o = _offering(db_session, "acme-one")
    _calls(db_session, o, [500] * (MIN_CALLS - 1))
    summary = refresh_latency(db_session)
    assert _rows(db_session, o) == [] and summary.too_few_calls == 2


def test_an_unchanged_figure_is_reconfirmed_not_rewritten(db_session):
    o = _offering(db_session, "acme-one")
    _calls(db_session, o, [700] * MIN_CALLS)
    refresh_latency(db_session)
    summary = refresh_latency(db_session, NOW + dt.timedelta(hours=6))
    assert (summary.written, summary.reconfirmed) == (0, 2) and len(_rows(db_session, o)) == 2


def test_a_figure_whose_calls_aged_out_is_withdrawn(db_session):
    o = _offering(db_session, "acme-one")
    _calls(db_session, o, [700] * MIN_CALLS, at=NOW - dt.timedelta(days=20))
    refresh_latency(db_session)
    summary = refresh_latency(db_session, NOW + dt.timedelta(days=15))
    assert summary.withdrawn == 2
    latest = _rows(db_session, o)[-1]
    assert latest.status == "unknown" and latest.value is None and "fewer than 20" in latest.missing_reason
    assert refresh_latency(db_session, NOW + dt.timedelta(days=16)).withdrawn == 0  # once


def test_a_latency_limit_is_now_checked(client, db_session):
    fast, slow, unmeasured = (_offering(db_session, n) for n in ("fast", "slow", "unmeasured"))
    _calls(db_session, fast, [800] * MIN_CALLS)
    _calls(db_session, slow, [5_000] * MIN_CALLS)
    refresh_latency(db_session)

    out = _recommend(client, max_p95_latency_ms=2_000)
    recs = {r["offering_id"]: r for r in out["recommendations"]}
    assert str(slow.id) not in recs
    assert any(e["reason"] == "p95 latency 5000 ms exceeds ceiling 2000 ms" for e in out["excluded"])
    assert recs[str(fast.id)]["p95_latency_ms"] == 800 and recs[str(fast.id)]["unverified_constraints"] == []
    assert recs[str(fast.id)]["latency_source"]["uri"] == latency.SOURCE_URI
    assert any(w.startswith("p95 latency 800 ms from 20 calls on structured-extraction@1") for w in recs[str(fast.id)]["why"])
    assert recs[str(unmeasured.id)]["unverified_constraints"] == ["max_p95_latency_ms"]
    assert out["recommendations"][0]["offering_id"] == str(fast.id)  # checked limits rank first


def test_select_uses_the_figure_over_all_calls(client, db_session):
    o = _offering(db_session, "acme-one")
    _calls(db_session, o, [800] * MIN_CALLS, profile=("summarization", 1))
    refresh_latency(db_session)
    cand = client.post("/v1/select", json={"constraints": {"max_p95_latency_ms": 1_000}}).json()["candidates"][0]
    assert cand["p95_latency_ms"] == 800 and cand["unverified_constraints"] == []
    assert cand["latency_source"]["origin"] == "modellattice_measured"
    assert any("across all task types" in w for w in cand["why"])
