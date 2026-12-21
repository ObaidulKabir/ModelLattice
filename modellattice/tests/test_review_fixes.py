"""Five fixes from the platform review:

1. a request that needs a feature and no training on inputs could never be
   met: the feature was confirmed only on OpenRouter listings, the training
   policy only on providers' own offerings;
2. a reader that found nothing it could use reported "ok";
3. write endpoints accepted a default key published in this repository;
4. cost_first and quality_first left candidates without both cost and
   quality in arbitrary order;
5. /v1/alternatives (and MCP get_alternatives) never showed quality.
"""
import datetime as dt

import pytest
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.api import deps
from app.attribute_registry import ensure_attribute_definitions
from app.config import Settings
from app.connectors import registry
from app.models.catalog import Deployment, Model, Offering, Provider
from app.models.measurement import EvidenceSource, Measurement
from app.models.pricing import PricePoint
from app.models.types import EvidenceType, MeasurementStatus, PriceType, SubjectType
from app.relationships.infer import infer_naming_convention_tiers
from app.services.alternatives import find_alternatives

NOW = dt.datetime.now(dt.timezone.utc)
PROFILE = "structured-extraction@1"


def _provider(db, name, type_="both"):
    p = db.query(Provider).filter_by(name=name).first()
    if p is None:
        p = Provider(name=name, type=type_)
        db.add(p)
        db.flush()
    return p


def _model(db, family, developer="OpenAI"):
    m = Model(family=family, developer_id=_provider(db, developer).id, modalities=["text"])
    db.add(m)
    db.flush()
    return m


def _offering(db, model, host, listing, features=None, prices=(1.0, 2.0)):
    o = Offering(model_id=model.id, provider_id=_provider(db, host).id, provider_model_name=listing, api_features=features or {})
    db.add(o)
    db.flush()
    if prices:
        for t, amount in zip((PriceType.INPUT_TOKEN, PriceType.OUTPUT_TOKEN), prices):
            db.add(PricePoint(offering_id=o.id, price_type=t.value, unit="per_1m_tokens", amount=amount, effective_from=NOW))
    db.commit()
    return o


def _endpoint(db, offering, host, route, features):
    e = EvidenceSource(type=EvidenceType.OFFICIAL_DOC.value, uri=f"https://openrouter.ai/api/v1/models/{offering.provider_model_name}/endpoints",
                       collected_at=NOW)
    db.add(e)
    db.flush()
    d = Deployment(offering_id=offering.id, host_name=host, route=route, features=features, status=0,
                   source_evidence_id=e.id, last_verified_at=NOW)
    db.add(d)
    db.commit()
    return d


def _recommend(client, **body):
    resp = client.post("/v1/recommend", json={"task_profile": PROFILE, **body})
    assert resp.status_code == 200, resp.text
    return resp.json()


# --- 1. a provider's own API, as OpenRouter lists it -------------------------------------------------


def _direct_and_listed(db, provider="OpenAI", host_on_openrouter="OpenAI", features=None):
    model = _model(db, "GPT X", developer=provider)
    listing = _offering(db, model, "OpenRouter", "openai/gpt-x", features={"tool_calling": True})
    _endpoint(db, listing, host_on_openrouter, "openai", features or {"tool_calling": True, "json_schema_output": True})
    _endpoint(db, listing, "Azure", "azure", {"tool_calling": False})  # another host: says nothing about the provider's own API
    direct = _offering(db, model, provider, "gpt-x", features={"no_training_on_inputs": True}, prices=(1.5, 3.0))
    return listing, direct


def test_a_feature_and_no_training_together_can_be_met(client, db_session):
    _, direct = _direct_and_listed(db_session)
    out = _recommend(client, constraints={"requires": ["tool_calling"], "no_training_on_inputs": True})
    recs = {r["offering_id"]: r for r in out["recommendations"]}
    assert list(recs) == [str(direct.id)]
    assert "tool_calling: as OpenRouter lists OpenAI's own API for this model (endpoint openai)" in recs[str(direct.id)]["why"]


def test_select_names_where_the_feature_was_confirmed(client, db_session):
    _, direct = _direct_and_listed(db_session)
    resp = client.post("/v1/select", json={"requirements": {"capabilities": ["tool_calling"]},
                                           "constraints": {"no_training_on_inputs": True}})
    assert resp.status_code == 200, resp.text
    (cand,) = resp.json()["candidates"]
    assert cand["offering"]["id"] == str(direct.id)
    (ev,) = cand["capabilities"]
    assert ev["evidence"] == "api_features.tool_calling: as OpenRouter lists OpenAI's own API for this model (endpoint openai)"
    assert ev["source"]["uri"] == "https://openrouter.ai/api/v1/models/openai/gpt-x/endpoints"
    assert (ev["origin"], ev["freshness"]) == ("provider_declared", "current")


def test_google_is_matched_to_ai_studio_not_vertex(client, db_session):
    _direct_and_listed(db_session, provider="Google", host_on_openrouter="Google")  # "Google" on OpenRouter is Vertex AI
    out = _recommend(client, constraints={"requires": ["tool_calling"], "no_training_on_inputs": True})
    assert out["recommendations"] == []
    assert any("required feature not confirmed" in e["reason"] for e in out["excluded"])


def test_google_ai_studio_confirms_the_gemini_api(client, db_session):
    _, direct = _direct_and_listed(db_session, provider="Google", host_on_openrouter="Google AI Studio")
    out = _recommend(client, constraints={"requires": ["tool_calling"], "no_training_on_inputs": True})
    assert [r["offering_id"] for r in out["recommendations"]] == [str(direct.id)]


def test_disagreeing_endpoints_or_the_offerings_own_fact_win(client, db_session):
    listing, direct = _direct_and_listed(db_session)
    _endpoint(db_session, listing, "OpenAI", "openai/flex", {"tool_calling": False})  # two of its own endpoints disagree
    assert _recommend(client, constraints={"requires": ["tool_calling"], "no_training_on_inputs": True})["recommendations"] == []
    direct.api_features = {**direct.api_features, "tool_calling": True}  # stated on the offering itself
    db_session.commit()
    rec = _recommend(client, constraints={"requires": ["tool_calling"], "no_training_on_inputs": True})["recommendations"][0]
    assert rec["offering_id"] == str(direct.id) and not any("as OpenRouter lists" in w for w in rec["why"])


# --- 2. a reader that found nothing it could use ------------------------------------------------------


@pytest.fixture
def connector_db(db_session, monkeypatch):
    monkeypatch.setattr(registry, "SessionLocal", sessionmaker(bind=db_session.get_bind(), autoflush=False, autocommit=False))
    return db_session


def test_a_missing_privacy_statement_is_a_failed_run(connector_db, monkeypatch):
    monkeypatch.setitem(registry.CONNECTORS["openai_governance"], "fetch", lambda: (None, "<html>changed</html>", "hash"))
    result = registry.run_connector("openai_governance")
    assert result.ok is False and "statement not found" in result.error
    assert connector_db.execute(select(EvidenceSource).where(EvidenceSource.uri.like("%enterprise-privacy%"))).first() is None


def test_a_reader_whose_targets_are_not_on_file_yet_fails(connector_db, monkeypatch):
    monkeypatch.setitem(registry.CONNECTORS["openai_pricing"], "fetch", lambda: (["row"], "", "hash"))
    result = registry.run_connector("openai_pricing")
    assert result.ok is False and "no 'OpenAI' provider on file yet" in result.error


# --- 3. write keys --------------------------------------------------------------------------------


def _with(monkeypatch, **settings):
    monkeypatch.setattr(deps, "get_settings", lambda: Settings(**settings))


@pytest.mark.parametrize("settings", [
    {"api_write_keys": ""},
    {"api_write_keys": "dev-local-key", "environment": "production"},  # the published example key
])
def test_writes_are_refused_until_a_real_key_is_set(monkeypatch, settings):
    _with(monkeypatch, **settings)
    with pytest.raises(HTTPException) as e:
        deps.require_write_key("dev-local-key")
    assert e.value.status_code == 503 and "API_WRITE_KEYS" in e.value.detail


def test_a_configured_key_is_required(monkeypatch):
    _with(monkeypatch, api_write_keys="k1, k2", environment="production")
    assert deps.require_write_key("k2") == "k2"
    for bad in (None, "", "k3", "dev-local-key"):
        with pytest.raises(HTTPException) as e:
            deps.require_write_key(bad)
        assert e.value.status_code == 401


def test_the_example_key_works_in_development(monkeypatch):
    _with(monkeypatch, api_write_keys="dev-local-key", environment="development")
    assert deps.require_write_key("dev-local-key") == "dev-local-key"


def test_feedback_is_refused_with_no_key_configured(client, monkeypatch):
    _with(monkeypatch, api_write_keys="")
    resp = client.post("/v1/feedback", json={}, headers={"X-API-Key": "dev-local-key"})
    assert resp.status_code == 503


# --- 4. unevaluated candidates follow the policy ----------------------------------------------------


def _scored(db, offering, score, n=40):
    ensure_attribute_definitions(db)
    db.add(Measurement(subject_type=SubjectType.OFFERING.value, subject_id=offering.id, attribute_key="task_quality_score",
                       value={"raw": score, "ci": [score - 0.1, score + 0.1]}, status=MeasurementStatus.SUPPORTED.value,
                       context={"task_profile": PROFILE}, sample_size=n, maturity="S3", observed_at=NOW))
    db.commit()


def test_cost_first_orders_unevaluated_candidates_by_cost(client, db_session):
    host = "Host"
    pricey = _offering(db_session, _model(db_session, "Pricey"), host, "pricey", prices=(9.0, 9.0))
    unpriced = _offering(db_session, _model(db_session, "Unpriced"), host, "unpriced", prices=None)
    cheap = _offering(db_session, _model(db_session, "Cheap"), host, "cheap", prices=(0.1, 0.2))
    mid = _offering(db_session, _model(db_session, "Mid"), host, "mid", prices=(1.0, 1.0))
    evaluated = _offering(db_session, _model(db_session, "Evaluated"), host, "evaluated", prices=(5.0, 5.0))
    _scored(db_session, evaluated, 0.8)
    ids = [r["offering_id"] for r in _recommend(client, policy="cost_first")["recommendations"]]
    assert ids == [str(o.id) for o in (evaluated, cheap, mid, pricey, unpriced)]


def test_quality_first_orders_unpriced_candidates_by_quality(client, db_session):
    host = "Host"
    low = _offering(db_session, _model(db_session, "Low"), host, "low", prices=None)
    none = _offering(db_session, _model(db_session, "None"), host, "none", prices=None)
    high = _offering(db_session, _model(db_session, "High"), host, "high", prices=None)
    _scored(db_session, low, 0.5)
    _scored(db_session, high, 0.9)
    ids = [r["offering_id"] for r in _recommend(client, policy="quality_first")["recommendations"]]
    assert ids == [str(o.id) for o in (high, low, none)]


# --- 5. quality in alternatives ---------------------------------------------------------------------


def _tiers(db):
    base, mini = _model(db, "Acme Model", developer="Acme"), _model(db, "Acme Model Mini", developer="Acme")
    off_base = _offering(db, base, "Host", "acme/model")
    off_mini = _offering(db, mini, "Host", "acme/model-mini")
    mini_elsewhere = _offering(db, mini, "OtherHost", "acme/model-mini-other")
    infer_naming_convention_tiers(db)
    db.commit()
    _scored(db, off_mini, 0.7)
    ensure_attribute_definitions(db)
    db.add(Measurement(subject_type=SubjectType.OFFERING.value, subject_id=mini_elsewhere.id, attribute_key="task_quality_score",
                       value={"raw": 0.6, "ci": [0.5, 0.7]}, status=MeasurementStatus.SUPPORTED.value,
                       context={"task_profile": "code-edit@1"}, sample_size=30, maturity="S3", observed_at=NOW))
    db.commit()
    return off_base, off_mini


def test_alternatives_show_quality_for_every_task_evaluated(db_session):
    off_base, _ = _tiers(db_session)
    (alt,) = find_alternatives(db_session, off_base)
    target = alt["target"]
    assert target["quality_score"] is None and target["quality_task_profile"] is None  # no task asked for
    assert set(target["quality_by_task"]) == {"structured-extraction@1", "code-edit@1"}
    assert target["quality_by_task"]["structured-extraction@1"]["scope"] == "this_offering"
    assert target["quality_by_task"]["code-edit@1"] == {
        "score": 0.6, "ci": [0.5, 0.7], "sample_size": 30, "maturity": "S3", "scope": "same_model",
        "eval_stale": target["quality_by_task"]["code-edit@1"]["eval_stale"],
    }
    (alt,) = find_alternatives(db_session, off_base, "structured-extraction@1")
    assert alt["target"]["quality_score"] == 0.7 and alt["target"]["quality"]["sample_size"] == 40


def test_rest_and_mcp_alternatives_take_a_task_profile(client, db_session, monkeypatch):
    from mcp_server import server

    off_base, _ = _tiers(db_session)
    out = client.get(f"/v1/alternatives/{off_base.id}", params={"task_profile": PROFILE}).json()
    assert out["task_profile"] == PROFILE and out["alternatives"][0]["target"]["quality_score"] == 0.7
    assert client.get(f"/v1/alternatives/{off_base.id}", params={"task_profile": "nope@1"}).status_code == 422

    monkeypatch.setattr(server, "SessionLocal", sessionmaker(bind=db_session.get_bind(), autoflush=False, autocommit=False))
    mcp = server.get_alternatives(str(off_base.id))
    assert mcp["alternatives"][0]["quality_score"] is None
    assert set(mcp["alternatives"][0]["quality_by_task"]) == {"structured-extraction@1", "code-edit@1"}
    assert mcp["alternatives"][0]["est_cost_per_1k_tasks_usd"] is not None
    assert server.get_alternatives(str(off_base.id), PROFILE)["alternatives"][0]["quality_score"] == 0.7
    assert list(server.get_alternatives(str(off_base.id), "nope@1")) == ["error"]
