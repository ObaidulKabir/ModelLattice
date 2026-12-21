"""The agent selection contract v1 (POST /v1/select, GET /v1/capabilities,
MCP select_models / list_capabilities): docs/specs/agent-selection-contract-v1.md.
"""
import datetime as dt

import pytest

from app.evals.stats import wilson_interval
from app.models.catalog import Deployment, Model, Offering, Provider
from app.models.decision import RecommendationLog
from app.models.measurement import AttributeDefinition, EvidenceSource, Measurement
from app.models.pricing import PricePoint
from app.models.types import MeasurementStatus, PriceType, SubjectType
from app.schemas.recommend import Workload

NOW = dt.datetime.now(dt.timezone.utc)
EXTRACTION = "structured-extraction@1"


def _provider(db, name):
    provider = db.query(Provider).filter_by(name=name).first()
    if provider is None:
        provider = Provider(name=name, type="both")
        db.add(provider)
        db.flush()
    return provider


def _offering(db, slug, provider="Host", model=None, modalities=("text",), features=None, prices=(1.0, 2.0), regions=()):
    host = _provider(db, provider)
    if model is None:
        model = Model(family=slug, developer_id=host.id, modalities=list(modalities))
        db.add(model)
        db.flush()
    o = Offering(model_id=model.id, provider_id=host.id, provider_model_name=slug, api_features=features or {})
    db.add(o)
    db.flush()
    for region, residency in regions:
        db.add(Deployment(offering_id=o.id, region=region, data_residency=residency))
    if prices:
        for price_type, amount in zip((PriceType.INPUT_TOKEN, PriceType.OUTPUT_TOKEN), prices):
            db.add(PricePoint(offering_id=o.id, price_type=price_type.value, unit="per_1m_tokens", amount=amount, effective_from=NOW))
    db.commit()
    return o


def _evidence(db, type_="platform_eval", uri="eval_run:test", method=None):
    e = EvidenceSource(type=type_, uri=uri, method=method, collected_at=NOW)
    db.add(e)
    db.flush()
    return e


def _measure(db, offering, key, value, *, profile=None, status=MeasurementStatus.SUPPORTED.value, at=NOW, evidence=None, **kw):
    if db.get(AttributeDefinition, key) is None:
        db.add(AttributeDefinition(key=key, dimension="D00", label=key, value_type="number"))
    on_model = key in ("intelligence_index", "coding_index", "agentic_index")  # third-party scores belong to the model
    db.add(Measurement(
        subject_type=(SubjectType.MODEL if on_model else SubjectType.OFFERING).value,
        subject_id=offering.model_id if on_model else offering.id, attribute_key=key,
        value=value if isinstance(value, dict) else {"raw": value}, status=status, observed_at=at,
        context={"task_profile": profile} if profile else {}, evidence_id=evidence.id if evidence else None, **kw,
    ))
    db.commit()


def _scored(db, offering, mean, n, profile=EXTRACTION, at=NOW):
    lo, hi = wilson_interval(mean, n)
    _measure(db, offering, "task_quality_score", {"raw": mean, "ci": [lo, hi]}, profile=profile, at=at,
             sample_size=n, maturity="S3" if n >= 30 else "S2", evidence=_evidence(db))


def _select(client, **body):
    resp = client.post("/v1/select", json=body)
    assert resp.status_code == 200, resp.text
    out = resp.json()
    return out, {c["offering"]["id"]: c for c in out["candidates"]}


def _ids(out):
    return [c["offering"]["id"] for c in out["candidates"]]


# --- the request: refused when not understood ------------------------------------------


@pytest.mark.parametrize("body, named", [
    ({"requirements": {"capabilities": ["vision"]}}, "input_modalities"),
    ({"requirements": {"capabilities": ["reasoning"]}}, "general_reasoning"),
    ({"requirements": {"domains": ["astrology"]}}, "unknown domain astrology; valid: mathematics, science"),
    ({"constraints": {"data_residency": ["eu"]}}, "EU"),
    ({"constraints": {"maximum_cost_per_task": 0.1}}, "maximum_cost_per_task"),
    ({"preferences": {"quality": "high"}}, "quality"),
    ({"preferences": {"quality": 0, "cost": 0}}, "at least one preference weight"),
    ({"contract_version": "2"}, "contract_version"),
    ({"limit": 0}, "limit"),
])
def test_anything_not_understood_is_refused_by_name(client, db_session, body, named):
    _offering(db_session, "any")
    resp = client.post("/v1/select", json=body)
    assert resp.status_code == 422
    assert named in resp.text


def test_the_capability_list_names_its_evidence(client):
    out = client.get("/v1/capabilities").json()
    assert out["capability_list_version"] == "2" and "law" in [d["id"] for d in out["domains"]]
    by_id = {c["id"]: c for c in out["capabilities"]}
    assert by_id["tool_calling"]["kind"] == "required" and by_id["tool_calling"]["origin"] == "provider_declared"
    assert by_id["code_editing"]["kind"] == "graded" and by_id["code_editing"]["origin"] == "modellattice_measured"
    assert by_id["general_reasoning"]["origin"] == "third_party_measured"
    assert "coding_index" not in str(out)  # its source stopped publishing it: not offered
    assert set(out["origins"]) == {"provider_declared", "third_party_measured", "modellattice_measured", "modellattice_inferred"}


# --- requirements --------------------------------------------------------------------------


def test_required_capability_excludes_and_graded_capability_ranks(client, db_session):
    good = _offering(db_session, "good", features={"tool_calling": True})
    unscored = _offering(db_session, "unscored", features={"tool_calling": True})
    no_tools = _offering(db_session, "no-tools", features={"tool_calling": False})
    for o in (good, no_tools):
        _scored(db_session, o, 0.9, 40)

    out, cands = _select(client, requirements={"capabilities": ["tool_calling", "information_extraction"]})

    assert _ids(out) == [str(good.id), str(unscored.id)]
    assert out["excluded"][0]["offering_id"] == str(no_tools.id) and out["excluded_by_reason"] == {"missing required feature": 1}
    assert "tool_calling (provider-declared)" in out["interpretation"]["hard_requirements"]
    (scored_on,) = [s for s in out["interpretation"]["scored_on"] if s["objective"] == "information_extraction"]
    assert EXTRACTION in scored_on["evidence"] and scored_on["candidates_with_evidence"] == 1

    ev = {e["capability"]: e for e in cands[str(unscored.id)]["capabilities"]}
    assert ev["information_extraction"]["status"] == "not_evaluated" and ev["information_extraction"]["value"] is None
    assert ev["tool_calling"]["status"] == "supported" and ev["tool_calling"]["origin"] == "provider_declared"
    assert cands[str(unscored.id)]["coverage"] == 0.5  # cost is known, extraction is not
    assert cands[str(unscored.id)]["pareto_optimal"] is None  # an objective is unknown, so it can't be placed


def test_modalities_context_and_cost_per_task_are_hard_limits(client, db_session):
    reader = _offering(db_session, "reader", modalities=("text", "image", "file"), prices=(1.0, 2.0))
    text_only = _offering(db_session, "text-only", modalities=("text",), prices=(0.1, 0.1))
    pricey = _offering(db_session, "pricey", modalities=("text", "image", "file"), prices=(30.0, 60.0))
    for o, ctx in ((reader, 200_000), (text_only, 200_000), (pricey, 200_000)):
        _measure(db_session, o, "max_context_tokens", ctx)

    out, cands = _select(
        client, requirements={"input_modalities": ["text", "image", "file"]},
        constraints={"max_cost_per_task_usd": 0.15, "min_context_tokens": 100_000},
        workload={"avg_input_tokens": 100_000, "avg_output_tokens": 1_000},
    )
    assert _ids(out) == [str(reader.id)]
    assert cands[str(reader.id)]["cost"] == {
        "per_task_usd": 0.102, "per_1k_tasks_usd": 102.0, "pricing_age_hours": 0.0,
        "breakdown": {"input": 100.0, "output": 2.0}, "long_context_tier": None,
    }
    # Image and file inputs aren't costed, so being under the ceiling isn't proven.
    assert cands[str(reader.id)]["unverified_constraints"] == ["max_cost_per_task_usd"]
    assert any("cost leaves out image input, file input" in w for w in cands[str(reader.id)]["why"])
    assert out["cost_assumptions"] == {**Workload().model_dump(), "avg_input_tokens": 100_000, "avg_output_tokens": 1_000}
    assert out["excluded_by_reason"] == {"input_modalities": 1, "cost": 1}


def test_a_limit_without_evidence_is_named_and_ranked_lower(client, db_session):
    fast = _offering(db_session, "fast", prices=(5.0, 5.0))
    unknown = _offering(db_session, "unknown", prices=(0.1, 0.1))
    _measure(db_session, fast, "p95_latency_ms", 800)
    out, cands = _select(client, constraints={"max_p95_latency_ms": 1000})
    assert _ids(out) == [str(fast.id), str(unknown.id)]
    assert cands[str(unknown.id)]["unverified_constraints"] == ["max_p95_latency_ms"]
    assert cands[str(unknown.id)]["why"][0].startswith("NOT checked")


# --- ranking ----------------------------------------------------------------------------------


def test_a_small_perfect_sample_does_not_beat_a_large_consistent_one(client, db_session):
    lucky = _offering(db_session, "lucky")
    steady = _offering(db_session, "steady")
    _scored(db_session, lucky, 1.0, 3)
    _scored(db_session, steady, 0.98, 50)

    out, cands = _select(client, requirements={"capabilities": ["information_extraction"]}, preferences={"quality": 1, "cost": 0})

    assert _ids(out) == [str(steady.id), str(lucky.id)]
    lucky_ev = cands[str(lucky.id)]["capabilities"][0]
    assert lucky_ev["value"] == 1.0 and lucky_ev["ranked_on"] == pytest.approx(wilson_interval(1.0, 3)[0])
    assert "3 tasks, ranked on" in " ".join(cands[str(lucky.id)]["why"])


def test_trade_off_front_and_dominated_candidates(client, db_session):
    best = _offering(db_session, "best", prices=(10.0, 10.0))
    cheap = _offering(db_session, "cheap", prices=(0.5, 0.5))
    worse = _offering(db_session, "worse", prices=(12.0, 12.0))
    _scored(db_session, best, 0.95, 60)
    _scored(db_session, cheap, 0.80, 60)
    _scored(db_session, worse, 0.85, 60)

    out, cands = _select(client, requirements={"capabilities": ["information_extraction"]}, preferences={"quality": 3, "cost": 1})

    assert out["candidates"][0]["offering"]["id"] == str(best.id)
    assert set(out["pareto_front"]) == {str(best.id), str(cheap.id)}
    assert cands[str(worse.id)]["pareto_optimal"] is False
    trade = next(w for w in cands[str(cheap.id)]["why"] if w.startswith("on the trade-off front"))
    assert "costs 0.05x as much" in trade and "information_extraction" in trade
    assert {s["objective"]: s["weight"] for s in out["interpretation"]["scored_on"]} == {"information_extraction": 3.0, "cost": 1.0}

    by_cost = _select(client, requirements={"capabilities": ["information_extraction"]}, preferences={"quality": 1, "cost": 3})[0]
    assert by_cost["candidates"][0]["offering"]["id"] == str(cheap.id)


def test_evaluation_versions_are_never_mixed(client, db_session):
    old_only = _offering(db_session, "old-only")
    new_a = _offering(db_session, "new-a")
    new_b = _offering(db_session, "new-b")
    _scored(db_session, old_only, 0.99, 50, profile="structured-extraction@1")
    _scored(db_session, new_a, 0.70, 50, profile="structured-extraction@2")
    _scored(db_session, new_b, 0.60, 50, profile="structured-extraction@2")

    out, cands = _select(client, requirements={"capabilities": ["information_extraction"]}, preferences={"quality": 1, "cost": 0})

    assert "structured-extraction@2" in out["interpretation"]["scored_on"][0]["evidence"]
    assert _ids(out) == [str(new_a.id), str(new_b.id), str(old_only.id)]
    assert cands[str(old_only.id)]["capabilities"][0]["status"] == "not_evaluated"


def test_quality_weight_without_a_graded_capability_is_explained(client, db_session):
    _offering(db_session, "any")
    out, _ = _select(client, preferences={"quality": 1, "cost": 0})
    assert any("quality weight was not used" in n for n in out["interpretation"]["notes"])
    assert out["candidates"][0]["score"] is None


# --- evidence: origin, source, freshness ---------------------------------------------------------


def test_evidence_carries_origin_source_and_freshness(client, db_session):
    fresh = _offering(db_session, "fresh")
    stale = _offering(db_session, "stale")
    disputed = _offering(db_session, "disputed")
    aa = _evidence(db_session, "third_party", "https://openrouter.ai/api/v1/models", "OpenRouter catalog: bundled Artificial Analysis data")
    _measure(db_session, fresh, "intelligence_index", 60, evidence=aa, at=NOW - dt.timedelta(days=90), last_verified_at=NOW)
    _measure(db_session, stale, "intelligence_index", 70, evidence=aa, at=NOW - dt.timedelta(days=30))
    _measure(db_session, disputed, "intelligence_index", 99, evidence=aa, status=MeasurementStatus.CONFLICTING.value,
             missing_reason="another source disagrees")

    out, cands = _select(client, requirements={"capabilities": ["general_reasoning"]}, preferences={"quality": 1, "cost": 0})

    ev = {oid: c["capabilities"][0] for oid, c in cands.items()}
    assert ev[str(fresh.id)]["origin"] == "third_party_measured" and ev[str(fresh.id)]["freshness"] == "current"
    source = ev[str(fresh.id)]["source"]
    assert {k: source[k] for k in ("type", "origin", "uri", "method", "id")} == {
        "type": "third_party", "origin": "third_party_measured", "uri": "https://openrouter.ai/api/v1/models",
        "method": "OpenRouter catalog: bundled Artificial Analysis data", "id": str(aa.id),
    }
    assert ev[str(fresh.id)]["scope"] == "model"  # a score of the model, shared by every offering of it
    assert ev[str(stale.id)]["freshness"] == "outdated"
    assert any("evidence is outdated" in w for w in cands[str(stale.id)]["why"])
    assert ev[str(disputed.id)]["status"] == "conflicting" and ev[str(disputed.id)]["ranked_on"] is None
    assert _ids(out)[-1] == str(disputed.id)  # a disputed 99 is not ranked on


def test_an_old_evaluation_is_outdated(client, db_session):
    o = _offering(db_session, "o")
    _scored(db_session, o, 0.9, 40, at=NOW - dt.timedelta(days=20))
    _, cands = _select(client, requirements={"capabilities": ["information_extraction"]})
    assert cands[str(o.id)]["capabilities"][0]["freshness"] == "outdated"
    assert cands[str(o.id)]["capabilities"][0]["origin"] == "modellattice_measured"


def test_quality_follows_the_model_and_says_where_it_was_measured(client, db_session):
    direct = _offering(db_session, "acme-one", provider="Acme")
    resold = _offering(db_session, "acme/one", provider="OpenRouter", model=direct.model)
    unknown = _offering(db_session, "other-model", provider="Acme")
    _scored(db_session, resold, 0.9, 40)
    out, cands = _select(client, requirements={"capabilities": ["information_extraction"]}, preferences={"quality": 1, "cost": 0})
    ev = cands[str(direct.id)]["capabilities"][0]
    assert ev["status"] == "supported" and ev["scope"] == "same_model" and ev["value"] == 0.9
    assert ev["ranked_on"] == pytest.approx(wilson_interval(0.9, 40)[0])
    assert ev["same_model_evaluation"]["provider_name"] == "OpenRouter"
    assert ev["source"]["type"] == "platform_eval" and ev["origin"] == "modellattice_measured"
    assert any("measured on the same model through OpenRouter" in w for w in cands[str(direct.id)]["why"])
    assert cands[str(resold.id)]["capabilities"][0]["scope"] == "this_offering"
    assert _ids(out)[-1] == str(unknown.id)


def test_require_capability_evidence_excludes_the_unevaluated(client, db_session):
    scored = _offering(db_session, "scored")
    unscored = _offering(db_session, "unscored")
    _scored(db_session, scored, 0.9, 40)
    out, _ = _select(client, requirements={"capabilities": ["information_extraction"]},
                     constraints={"require_capability_evidence": True})
    assert _ids(out) == [str(scored.id)]
    assert out["excluded_by_reason"] == {"no usable evidence": 1}
    assert "information_extraction" in out["excluded"][0]["reason"] and out["excluded"][0]["offering_id"] == str(unscored.id)


# --- connection, logging, limits -------------------------------------------------------------------


def test_residency_gives_a_regional_connection_and_batch_is_never_selected(client, db_session):
    gemini = _offering(db_session, "gemini-x", provider="Google", regions=[("europe-west1", "EU")])
    _offering(db_session, "acme/one:batch", provider="OpenRouter", regions=[("eu", "EU")])
    out, cands = _select(client, constraints={"data_residency": ["EU"]})
    assert _ids(out) == [str(gemini.id)]
    assert cands[str(gemini.id)]["connection"]["api_base_url"].startswith("https://europe-west1-aiplatform.googleapis.com/")
    assert out["excluded_by_reason"] == {"batch-only listing": 1}


def test_selection_is_logged_and_can_be_accepted(client, db_session):
    _offering(db_session, "one")
    _offering(db_session, "two")
    out, _ = _select(client, task="Summarize support tickets", limit=1)
    assert len(out["candidates"]) == 1 and out["eligible_count"] == 2 and len(out["fallback_chain"]) == 1
    log = db_session.get(RecommendationLog, __import__("uuid").UUID(out["selection_id"]))
    assert log.request["task"] == "Summarize support tickets" and log.request["channel"] == "rest"
    assert log.explanation["contract"] == "select"
    assert client.post(f"/v1/recommend/{out['selection_id']}/accept?accepted=true").json()["accepted"] is True


# --- MCP: the same contract ------------------------------------------------------------------------


def test_mcp_select_models_matches_rest(mcp_session, db_session):
    from mcp_server.server import list_capabilities, select_models

    a = _offering(db_session, "a")
    _scored(db_session, a, 0.9, 40)
    _offering(db_session, "b")
    out = select_models(capabilities=["information_extraction"], avg_input_tokens=2000)
    assert out["candidates"][0]["offering"]["id"] == str(a.id)
    assert out["cost_assumptions"]["avg_input_tokens"] == 2000
    assert list_capabilities()["capability_list_version"] == "2"
    for bad in ({"capabilities": ["vision"]}, {"domains": ["astrology"]}, {"data_residency": ["eu"]}, {"quality_weight": 0, "cost_weight": 0}):
        assert list(select_models(**bad)) == ["error"], bad


def test_mcp_select_models_refuses_unknown_arguments(mcp_session, db_session):
    import asyncio

    from mcp.shared.memory import create_connected_server_and_client_session

    from mcp_server.server import mcp

    _offering(db_session, "a")

    async def call(arguments):
        async with create_connected_server_and_client_session(mcp._mcp_server) as session:
            return await session.call_tool("select_models", arguments)

    ok = asyncio.run(call({"capabilities": ["summarization"]}))
    assert not ok.isError and '"contract_version"' in ok.content[0].text
    refused = asyncio.run(call({"preferences": {"quality": "high"}}))
    assert refused.isError and "preferences" in refused.content[0].text


@pytest.fixture()
def mcp_session(db_session, monkeypatch):
    """Points the MCP tools at the test database."""
    from sqlalchemy.orm import sessionmaker

    factory = sessionmaker(bind=db_session.get_bind(), autoflush=False, autocommit=False)
    monkeypatch.setattr("mcp_server.server.SessionLocal", factory)
    return db_session
