"""Task costs beyond input and output tokens: per-request fees, cached
input, reasoning, audio and web searches, long-context price tiers, and
what can't be costed (app/services/cost.py::estimate_task_cost).
"""
import datetime as dt
from types import SimpleNamespace

import pytest
from sqlalchemy import select

import app.connectors.openrouter as openrouter
from app.connectors.base import RawEndpoint, RawOffering, ingest
from app.models.catalog import Model, Offering, Provider
from app.models.measurement import EvidenceSource
from app.models.pricing import PricePoint
from app.models.types import EvidenceType, PriceType, ProviderType
from app.schemas.recommend import Workload
from app.services.cost import PriceBook, estimate_task_cost, per_request_tokens
from app.services.ranking import _cost_values

NOW = dt.datetime.now(dt.timezone.utc)
PROFILE = "structured-extraction@1"
T = PriceType


def _pp(price_type, amount, unit="per_1m_tokens", tier=None):
    return PricePoint(price_type=price_type.value, unit=unit, amount=amount, state="known",
                      effective_from=NOW, last_verified_at=NOW, min_prompt_tokens=tier)


def _book(*rows):
    book = PriceBook({}, {})
    for r in rows:
        (book.base if r.min_prompt_tokens is None else book.tiers.setdefault(r.min_prompt_tokens, {}))[r.price_type] = r
    return book


BASIC = (_pp(T.INPUT_TOKEN, 1.0), _pp(T.OUTPUT_TOKEN, 4.0))


# --- reading OpenRouter's prices ---------------------------------------------------------------


def test_extra_prices_and_tiers_are_read_with_their_units():
    extra, tiers = openrouter.parse_pricing({
        "prompt": "0.000001", "completion": "0.000004", "input_cache_read": "0.0000001", "input_cache_write": "0.00000125",
        "internal_reasoning": "0.000004", "audio": "0.000003", "audio_output": "0", "request": "0.1", "web_search": "0.01",
        "image": "0.000001", "image_output": "0.00003",  # documented per image, published per token: not used
        "overrides": [
            {"min_prompt_tokens": 200000, "prompt": "0.000002", "completion": "0.000006"},
            {"utc_start": 1630, "utc_end": 2230, "prompt": "0.0000005"},  # a time-of-day price: skipped
            {"min_prompt_tokens": 100000, "region": "eu", "prompt": "0.000009"},  # a condition we don't know: skipped
        ],
    })
    assert extra == pytest.approx({
        T.CACHED_INPUT_TOKEN.value: 0.1, T.CACHE_WRITE_TOKEN.value: 1.25, T.REASONING_TOKEN.value: 4.0,
        T.AUDIO_INPUT_TOKEN.value: 3.0, T.REQUEST.value: 0.1, T.WEB_SEARCH.value: 0.01,
    })
    assert tiers == {200000: pytest.approx({T.INPUT_TOKEN.value: 2.0, T.OUTPUT_TOKEN.value: 6.0})}


def _evidence(db):
    e = EvidenceSource(type=EvidenceType.OFFICIAL_DOC.value, uri=openrouter.MODELS_URL, collected_at=NOW)
    db.add(e)
    db.flush()
    return e


def _listing(extra, tiers, endpoints=None):
    return RawOffering(
        developer_name="Acme", model_family="One", model_version=None, provider_model_name="acme/one", modalities=["text"],
        context_length=1_000_000, supports_tool_calling=True, supports_json_schema_output=True, supports_vision_input=False,
        price_input_per_token_usd=1e-6, price_output_per_token_usd=4e-6, extra_prices=extra, price_tiers=tiers,
        endpoints=endpoints, endpoints_source_uri=openrouter.ENDPOINTS_URL.format(listing="acme/one") if endpoints else None,
    )


def _current(db, deployment=False):
    rows = db.execute(select(PricePoint).where(PricePoint.effective_to.is_(None))).scalars()
    return {(p.price_type, p.min_prompt_tokens, p.unit): p.amount for p in rows if (p.deployment_id is not None) == deployment}


def test_extra_prices_and_tiers_are_stored_and_closed_when_gone(db_session):
    extra = {T.CACHED_INPUT_TOKEN.value: 0.1, T.REQUEST.value: 0.02}
    tiers = {200000: {T.INPUT_TOKEN.value: 2.0}}
    ingest(db_session, "OpenRouter", ProviderType.HOST.value, [_listing(extra, tiers)], _evidence(db_session))
    assert _current(db_session) == {
        ("input_token", None, "per_1m_tokens"): 1.0, ("output_token", None, "per_1m_tokens"): 4.0,
        ("cached_input_token", None, "per_1m_tokens"): 0.1, ("request", None, "per_request"): 0.02,
        ("input_token", 200000, "per_1m_tokens"): 2.0,
    }
    again = ingest(db_session, "OpenRouter", ProviderType.HOST.value, [_listing(extra, tiers)], _evidence(db_session))
    assert (again.price_points_written, again.prices_closed) == (0, 0)

    gone = ingest(db_session, "OpenRouter", ProviderType.HOST.value, [_listing({T.CACHED_INPUT_TOKEN.value: 0.1}, {})], _evidence(db_session))
    assert gone.prices_closed == 2
    assert set(_current(db_session)) == {
        ("input_token", None, "per_1m_tokens"), ("output_token", None, "per_1m_tokens"), ("cached_input_token", None, "per_1m_tokens"),
    }


def test_a_connector_that_reads_no_extra_prices_closes_nothing(db_session):
    ingest(db_session, "OpenRouter", ProviderType.HOST.value, [_listing({T.REQUEST.value: 0.02}, {})], _evidence(db_session))
    ingest(db_session, "OpenRouter", ProviderType.HOST.value, [_listing(None, None)], _evidence(db_session))
    assert ("request", None, "per_request") in _current(db_session)


def test_endpoint_extra_prices_are_stored_on_the_endpoint(db_session):
    ep = RawEndpoint(route="host/fp8", host_name="Host", price_input_per_token_usd=1e-6, price_output_per_token_usd=4e-6,
                     extra_prices={T.REASONING_TOKEN.value: 5.0}, price_tiers={128000: {T.OUTPUT_TOKEN.value: 8.0}})
    ingest(db_session, "OpenRouter", ProviderType.HOST.value, [_listing({}, {}, [ep])], _evidence(db_session))
    assert _current(db_session, deployment=True) == {
        ("input_token", None, "per_1m_tokens"): 1.0, ("output_token", None, "per_1m_tokens"): 4.0,
        ("reasoning_token", None, "per_1m_tokens"): 5.0, ("output_token", 128000, "per_1m_tokens"): 8.0,
    }


# --- estimating ---------------------------------------------------------------------------


def test_a_plain_task_costs_what_it_did_before():
    est = estimate_task_cost(_book(*BASIC), Workload())
    assert est.per_1k_tasks_usd == pytest.approx(1.7)  # 500 x $1 + 300 x $4 per 1M, x 1000
    assert est.breakdown == {"input": 0.5, "output": 1.2} and est.missing == [] and est.long_context_tier is None


def test_a_per_request_fee_is_charged_per_request():
    est = estimate_task_cost(_book(_pp(T.INPUT_TOKEN, 0), _pp(T.OUTPUT_TOKEN, 0), _pp(T.REQUEST, 0.1, "per_request")),
                             Workload(requests_per_task=2))
    assert est.per_1k_tasks_usd == pytest.approx(200.0) and est.breakdown["requests"] == 200.0


def test_cached_input_uses_the_cache_price_or_says_it_was_not_on_file():
    w = Workload(avg_input_tokens=10_000, cached_input_share=0.8)
    with_cache = estimate_task_cost(_book(*BASIC, _pp(T.CACHED_INPUT_TOKEN, 0.1)), w)
    assert with_cache.breakdown["input"] == pytest.approx(2.0) and with_cache.breakdown["cached_input"] == pytest.approx(0.8)
    without = estimate_task_cost(_book(*BASIC), w)
    assert without.breakdown["cached_input"] == pytest.approx(8.0)
    assert without.notes == ["cached input costed at the full input price: no cache-read price on file"]


def test_reasoning_falls_back_to_the_output_price_and_says_so():
    w = Workload(avg_reasoning_tokens=2_000)
    assert estimate_task_cost(_book(*BASIC, _pp(T.REASONING_TOKEN, 2.0)), w).breakdown["reasoning"] == pytest.approx(4.0)
    fallback = estimate_task_cost(_book(*BASIC), w)
    assert fallback.breakdown["reasoning"] == pytest.approx(8.0) and "reasoning costed at the output price" in fallback.notes[0]


def test_a_charge_with_no_price_makes_the_cost_unknown():
    w = Workload(avg_audio_input_tokens=1_000, web_searches_per_task=1)
    est = estimate_task_cost(_book(*BASIC, _pp(T.WEB_SEARCH, 0.01, "per_search")), w)
    assert est.per_1k_tasks_usd is None and est.missing == ["audio input price"]
    priced = estimate_task_cost(_book(*BASIC, _pp(T.WEB_SEARCH, 0.01, "per_search"), _pp(T.AUDIO_INPUT_TOKEN, 3.0)), w)
    assert priced.breakdown["web_search"] == pytest.approx(10.0) and priced.breakdown["audio_input"] == pytest.approx(3.0)


def test_the_long_context_tier_applies_per_request():
    book = _book(*BASIC, _pp(T.INPUT_TOKEN, 2.0, tier=200_000), _pp(T.OUTPUT_TOKEN, 6.0, tier=200_000),
                 _pp(T.INPUT_TOKEN, 3.0, tier=500_000))
    assert estimate_task_cost(book, Workload(avg_input_tokens=200_000)).long_context_tier is None  # strictly over
    big = estimate_task_cost(book, Workload(avg_input_tokens=300_000, avg_output_tokens=1_000))
    assert big.long_context_tier == 200_000 and big.breakdown == pytest.approx({"input": 600.0, "output": 6.0})
    huge = estimate_task_cost(book, Workload(avg_input_tokens=600_000, avg_output_tokens=1_000))
    # Only the highest tier applies; a price it doesn't list is the base price (OpenRouter's rule), not the lower tier's.
    assert huge.long_context_tier == 500_000 and huge.breakdown == pytest.approx({"input": 1800.0, "output": 4.0})
    split = estimate_task_cost(book, Workload(avg_input_tokens=300_000, avg_output_tokens=1_000, requests_per_task=2))
    assert split.long_context_tier is None  # 150,000 per request


def test_per_request_tokens_spread_the_task():
    w = SimpleNamespace(avg_input_tokens=1_000, avg_output_tokens=100, avg_reasoning_tokens=300, avg_audio_input_tokens=1_000,
                        avg_audio_output_tokens=0, requests_per_task=2)
    assert per_request_tokens(w) == (1_000, 200)


# --- in answers -----------------------------------------------------------------------------


def _offering(db, name, *rows, modalities=("text",)):
    host = db.query(Provider).filter_by(name="Host").first()
    if host is None:
        host = Provider(name="Host", type="both")
        db.add(host)
        db.flush()
    model = Model(family=name, developer_id=host.id, modalities=list(modalities))
    db.add(model)
    db.flush()
    o = Offering(model_id=model.id, provider_id=host.id, provider_model_name=name, api_features={}, limits={"max_context_tokens": 1_000_000})
    db.add(o)
    db.flush()
    for r in rows:
        db.add(PricePoint(offering_id=o.id, price_type=r.price_type, unit=r.unit, amount=r.amount, state="known",
                          effective_from=NOW, last_verified_at=NOW, min_prompt_tokens=r.min_prompt_tokens))
    db.commit()
    return o


def _recommend(client, constraints=None, **workload):
    resp = client.post("/v1/recommend", json={"task_profile": PROFILE, "policy": "cost_first",
                                              "constraints": constraints or {}, "workload": workload or None})
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_a_model_priced_per_request_is_not_read_as_free(client, db_session):
    music = _offering(db_session, "music", _pp(T.INPUT_TOKEN, 0), _pp(T.OUTPUT_TOKEN, 0), _pp(T.REQUEST, 0.1, "per_request"))
    rec = _recommend(client)["recommendations"][0]
    assert rec["offering_id"] == str(music.id) and rec["est_cost_per_1k_tasks_usd"] == 100.0
    assert rec["is_free_variant"] is False and rec["cost_breakdown"]["requests"] == 100.0


def test_recommendations_show_the_breakdown_and_tier(client, db_session):
    _offering(db_session, "long", *BASIC, _pp(T.INPUT_TOKEN, 2.0, tier=200_000))
    rec = _recommend(client, avg_input_tokens=300_000, avg_output_tokens=1_000)["recommendations"][0]
    assert rec["est_cost_per_1k_tasks_usd"] == pytest.approx(604.0) and rec["long_context_tier"] == 200_000
    assert rec["cost_breakdown"] == {"input": 600.0, "output": 4.0}
    assert "long-context prices: each request's prompt is over 200,000 tokens" in rec["why"]


def test_a_missing_price_is_explained(client, db_session):
    _offering(db_session, "speech", *BASIC, modalities=("text", "audio"))
    rec = _recommend(client, avg_audio_input_tokens=2_000)["recommendations"][0]
    assert rec["est_cost_per_1k_tasks_usd"] is None and "cost: unknown, no audio input price on file" in rec["why"]


def test_media_the_cost_leaves_out_unproves_the_ceiling_but_over_it_still_excludes(client, db_session):
    cheap = _offering(db_session, "cheap", *BASIC, modalities=("text", "image"))
    pricey = _offering(db_session, "pricey", _pp(T.INPUT_TOKEN, 100.0), _pp(T.OUTPUT_TOKEN, 400.0), modalities=("text", "image"))
    out = _recommend(client, {"input_modalities": ["text", "image"], "max_cost_per_1k_tasks_usd": 10})
    recs = {r["offering_id"]: r for r in out["recommendations"]}
    assert recs[str(cheap.id)]["unverified_constraints"] == ["max_cost_per_1k_tasks_usd"]
    assert any("cost leaves out image input" in w for w in recs[str(cheap.id)]["why"])
    assert str(pricey.id) not in recs  # even without the images it is over the ceiling


def test_the_context_window_must_hold_one_request(client, db_session):
    o = _offering(db_session, "small", *BASIC)
    o.limits = {"max_context_tokens": 100_000}
    db_session.commit()
    assert _recommend(client, avg_input_tokens=150_000)["recommendations"] == []
    assert len(_recommend(client, avg_input_tokens=150_000, requests_per_task=2)["recommendations"]) == 1


def test_select_shows_the_breakdown(client, db_session):
    _offering(db_session, "a", *BASIC, _pp(T.REQUEST, 0.001, "per_request"))
    cand = client.post("/v1/select", json={"workload": {"requests_per_task": 3}}).json()["candidates"][0]
    assert cand["cost"]["breakdown"] == pytest.approx({"input": 0.5, "output": 1.2, "requests": 3.0})


def test_price_listings_show_tiers(client, db_session):
    o = _offering(db_session, "long", *BASIC, _pp(T.INPUT_TOKEN, 2.0, tier=200_000))
    prices = client.get(f"/v1/offerings/{o.id}/prices").json()
    assert sorted((p["price_type"], p["min_prompt_tokens"] or 0) for p in prices) == [
        ("input_token", 0), ("input_token", 200000), ("output_token", 0),
    ]


def test_the_ranking_cost_ignores_tiers(db_session):
    o = _offering(db_session, "long", *BASIC, _pp(T.INPUT_TOKEN, 50.0, tier=200_000))
    assert _cost_values(db_session, {o.id}) == {o.id: pytest.approx(1.7)}


def test_mcp_recommend_takes_the_task_size_fields(db_session, monkeypatch):
    from sqlalchemy.orm import sessionmaker

    from mcp_server import server

    monkeypatch.setattr(server, "SessionLocal", sessionmaker(bind=db_session.get_bind(), autoflush=False, autocommit=False))
    _offering(db_session, "a", *BASIC)
    out = server.recommend_model(PROFILE, policy="cost_first", avg_reasoning_tokens=1_000, requests_per_task=2)
    assert out["cost_assumptions"]["avg_reasoning_tokens"] == 1_000
    assert out["recommendations"][0]["cost_breakdown"] == pytest.approx({"input": 0.5, "output": 1.2, "reasoning": 4.0})
    sel = server.select_models(cached_input_share=0.5)
    assert sel["candidates"][0]["cost"]["breakdown"] == pytest.approx({"input": 0.25, "cached_input": 0.25, "output": 1.2})
