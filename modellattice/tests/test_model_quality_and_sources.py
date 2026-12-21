"""Quality belongs to the model, prices and limits to the offering
(docs/specs/agent-selection-contract-v1.md), and every fact the API returns
names its source (GET /v1/models/{id}, /v1/offerings/{id}, /v1/evidence/{id}).
"""
import datetime as dt
import importlib.util
import pathlib
import uuid

import pytest
from sqlalchemy import select, text

from app.connectors.base import RawOffering, ingest
from app.evals.stats import wilson_interval
from app.models.catalog import Model, Offering, Provider
from app.models.measurement import AttributeDefinition, EvidenceSource, Measurement
from app.models.pricing import PricePoint
from app.models.types import EvidenceType, MeasurementStatus, PriceType, ProviderType, SubjectType

NOW = dt.datetime.now(dt.timezone.utc)
PROFILE = "structured-extraction@1"


def _evidence(db, type_=EvidenceType.OFFICIAL_DOC.value, uri="https://openrouter.ai/api/v1/models"):
    e = EvidenceSource(type=type_, uri=uri, collected_at=NOW, method="test")
    db.add(e)
    db.flush()
    return e


def _raw(slug, family="One", iq=None, coding=None):
    return RawOffering(
        developer_name="Acme", model_family=family, model_version=None, provider_model_name=slug, modalities=["text"],
        context_length=100_000, supports_tool_calling=True, supports_json_schema_output=None, supports_vision_input=None,
        price_input_per_token_usd=1e-6, price_output_per_token_usd=2e-6, intelligence_index=iq, coding_index=coding,
    )


def _model_rows(db, key):
    return db.execute(
        select(Measurement).where(Measurement.attribute_key == key).order_by(Measurement.observed_at)
    ).scalars().all()


def _offering(db, slug, provider="Host", model=None, price=(1.0, 2.0)):
    host = db.query(Provider).filter_by(name=provider).first()
    if host is None:
        host = Provider(name=provider, type="both")
        db.add(host)
        db.flush()
    if model is None:
        model = Model(family=slug, developer_id=host.id, modalities=["text"])
        db.add(model)
        db.flush()
    o = Offering(model_id=model.id, provider_id=host.id, provider_model_name=slug, api_features={})
    db.add(o)
    db.flush()
    doc = _evidence(db, uri=f"https://example.invalid/{slug}/pricing")
    for price_type, amount in zip((PriceType.INPUT_TOKEN, PriceType.OUTPUT_TOKEN), price):
        db.add(PricePoint(offering_id=o.id, price_type=price_type.value, unit="per_1m_tokens", amount=amount,
                          effective_from=NOW, last_verified_at=NOW, source_evidence_id=doc.id))
    db.commit()
    return o


def _score(db, offering, mean, n, profile=PROFILE):
    if db.get(AttributeDefinition, "task_quality_score") is None:
        db.add(AttributeDefinition(key="task_quality_score", dimension="D07", label="q", value_type="number"))
    lo, hi = wilson_interval(mean, n)
    run = _evidence(db, EvidenceType.PLATFORM_EVAL.value, f"eval_run:{offering.provider_model_name}")
    m = Measurement(
        subject_type=SubjectType.OFFERING.value, subject_id=offering.id, attribute_key="task_quality_score",
        value={"raw": mean, "ci": [lo, hi]}, status=MeasurementStatus.SUPPORTED.value, observed_at=NOW,
        context={"task_profile": profile}, sample_size=n, maturity="S3", evidence_id=run.id,
    )
    db.add(m)
    db.commit()
    return m


def _iq(db, model_id, value):
    if db.get(AttributeDefinition, "intelligence_index") is None:
        db.add(AttributeDefinition(key="intelligence_index", dimension="D03", label="iq", value_type="number"))
    aa = _evidence(db, EvidenceType.THIRD_PARTY.value)
    db.add(Measurement(
        subject_type=SubjectType.MODEL.value, subject_id=model_id, attribute_key="intelligence_index",
        value={"raw": value}, status=MeasurementStatus.SUPPORTED.value, observed_at=NOW, context={}, evidence_id=aa.id,
    ))
    db.commit()
    return aa


# --- third-party scores live on the model ---------------------------------------------------


def test_ingest_writes_a_third_party_score_once_on_the_model(db_session):
    ingest(db_session, "OpenRouter", ProviderType.HOST.value, [_raw("acme/one", iq=55), _raw("acme/one:free")], _evidence(db_session))
    rows = _model_rows(db_session, "intelligence_index")
    model = db_session.execute(select(Model)).scalar_one()
    assert [(r.subject_type, r.subject_id, r.value["raw"]) for r in rows] == [("model", model.id, 55)]
    assert db_session.get(EvidenceSource, rows[0].evidence_id).type == EvidenceType.THIRD_PARTY.value

    # The :free copy lists no score; that must not withdraw the model's.
    summary = ingest(db_session, "OpenRouter", ProviderType.HOST.value, [_raw("acme/one", iq=55), _raw("acme/one:free")], _evidence(db_session))
    assert summary.measurements_withdrawn == 0 and len(_model_rows(db_session, "intelligence_index")) == 1


def test_a_score_no_listing_publishes_any_more_is_withdrawn_on_the_model(db_session):
    ingest(db_session, "OpenRouter", ProviderType.HOST.value, [_raw("acme/one", coding=40)], _evidence(db_session))
    summary = ingest(db_session, "OpenRouter", ProviderType.HOST.value, [_raw("acme/one")], _evidence(db_session))
    assert summary.measurements_withdrawn == 1
    first, withdrawn = _model_rows(db_session, "coding_index")
    assert withdrawn.subject_type == "model" and withdrawn.status == "unknown" and "no longer publishes" in withdrawn.missing_reason


def test_every_offering_of_a_model_shares_its_third_party_score(client, db_session):
    direct = _offering(db_session, "acme-one", provider="Acme")
    resold = _offering(db_session, "acme/one", provider="OpenRouter", model=direct.model)
    _iq(db_session, direct.model_id, 61)
    body = client.post("/v1/recommend", json={
        "task_profile": PROFILE, "policy": "capability_weighted", "constraints": {},
        "dimensions": [{"attribute_key": "intelligence_index"}],
    }).json()
    scores = {r["offering_id"]: r["capability_scores"][0] for r in body["recommendations"]}
    for o in (direct, resold):
        assert scores[str(o.id)]["raw_value"] == 61 and scores[str(o.id)]["scope"] == "model"
        assert scores[str(o.id)]["source"]["origin"] == "third_party_measured"


def test_the_migration_moves_existing_scores_to_the_model(db_session):
    """Runs the data step of migration b5d2f8a3c917 against rows stored the
    old way (the schema steps need Postgres; SQLite runs the UPDATE)."""
    path = next(pathlib.Path("migrations/versions").glob("b5d2f8a3c917_*.py"))
    spec = importlib.util.spec_from_file_location("migration_b5d2", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)

    o = _offering(db_session, "acme/one", provider="OpenRouter")
    db_session.add(AttributeDefinition(key="coding_index", dimension="D04", label="c", value_type="number"))
    db_session.add(AttributeDefinition(key="p95_latency_ms", dimension="D08", label="p", value_type="number"))
    for key in ("coding_index", "p95_latency_ms"):
        db_session.add(Measurement(
            subject_type=SubjectType.OFFERING.value, subject_id=o.id, attribute_key=key, value={"raw": 1},
            status=MeasurementStatus.SUPPORTED.value, observed_at=NOW, context={},
        ))
    db_session.commit()

    class _Op:  # only the SQL is run; column and index changes are no-ops here
        def execute(self, sql):
            db_session.execute(text(sql))

        def __getattr__(self, name):
            return lambda *a, **k: None

    migration.op = _Op()
    migration.upgrade()
    db_session.commit()
    moved = {m.attribute_key: (m.subject_type, m.subject_id) for m in db_session.execute(select(Measurement)).scalars()}
    assert moved["coding_index"] == ("model", o.model_id)
    assert moved["p95_latency_ms"] == ("offering", o.id)  # a fact about the offering stays there


# --- ModelLattice evaluations follow the model -----------------------------------------------


def test_capability_ranking_uses_the_same_model_evaluation(client, db_session):
    direct = _offering(db_session, "acme-one", provider="Acme")
    resold = _offering(db_session, "acme/one", provider="OpenRouter", model=direct.model)
    _score(db_session, resold, 0.9, 50)
    body = client.post("/v1/recommend", json={
        "task_profile": PROFILE, "policy": "capability_weighted", "constraints": {},
        "dimensions": [{"attribute_key": "task_quality_score"}],
    }).json()
    scores = {r["offering_id"]: r["capability_scores"][0] for r in body["recommendations"]}
    assert scores[str(direct.id)]["raw_value"] == 0.9 and scores[str(direct.id)]["scope"] == "same_model"
    assert scores[str(resold.id)]["scope"] == "this_offering"


def test_an_offering_evaluated_itself_keeps_its_own_score(client, db_session):
    direct = _offering(db_session, "acme-one", provider="Acme")
    resold = _offering(db_session, "acme/one", provider="OpenRouter", model=direct.model)
    _score(db_session, resold, 0.9, 50)
    _score(db_session, direct, 0.7, 50)
    recs = {r["offering_id"]: r for r in client.post("/v1/recommend", json={"task_profile": PROFILE, "constraints": {}}).json()["recommendations"]}
    assert recs[str(direct.id)]["quality"]["score"] == 0.7 and recs[str(direct.id)]["quality"]["scope"] == "this_offering"


def test_compare_says_where_quality_was_measured(client, db_session):
    direct = _offering(db_session, "acme-one", provider="Acme")
    resold = _offering(db_session, "acme/one", provider="OpenRouter", model=direct.model)
    run = _score(db_session, resold, 0.9, 50)
    rows = client.get(f"/v1/compare?offering={direct.id}&offering={resold.id}&task_profile={PROFILE}").json()
    q = {r["offering_id"]: r["quality"] for r in rows}
    assert q[str(direct.id)]["score"] == 0.9 and q[str(direct.id)]["scope"] == "same_model"
    assert q[str(direct.id)]["source"]["id"] == str(run.evidence_id) and q[str(direct.id)]["source"]["origin"] == "modellattice_measured"


# --- sources in every answer -------------------------------------------------------------------


def test_recommend_names_its_sources(client, db_session):
    o = _offering(db_session, "acme-one")
    run = _score(db_session, o, 0.8, 40)
    rec = client.post("/v1/recommend", json={"task_profile": PROFILE, "constraints": {}}).json()["recommendations"][0]
    assert rec["quality"]["source"]["id"] == str(run.evidence_id) and rec["quality"]["source"]["type"] == "platform_eval"
    assert rec["pricing_source"]["uri"] == "https://example.invalid/acme-one/pricing"
    assert rec["pricing_source"]["origin"] == "provider_declared"


def test_prices_carry_their_source_and_last_check(client, db_session):
    o = _offering(db_session, "acme-one")
    prices = client.get(f"/v1/offerings/{o.id}/prices").json()
    assert {p["source"]["uri"] for p in prices} == {"https://example.invalid/acme-one/pricing"}
    assert all(p["last_verified_at"] for p in prices)


def test_model_detail(client, db_session):
    direct = _offering(db_session, "acme-one", provider="Acme")
    resold = _offering(db_session, "acme/one", provider="OpenRouter", model=direct.model)
    aa = _iq(db_session, direct.model_id, 61)
    _score(db_session, resold, 0.9, 50)
    _score(db_session, direct, 0.95, 3)  # fewer tasks: not the model's headline evaluation
    detail = client.get(f"/v1/models/{direct.model_id}").json()
    (fact,) = detail["facts"]
    assert (fact["attribute_key"], fact["value"], fact["source"]["id"]) == ("intelligence_index", 61, str(aa.id))
    (evaluation,) = detail["evaluations"]
    assert evaluation["task_profile"] == PROFILE and evaluation["value"] == 0.9 and evaluation["sample_size"] == 50
    assert evaluation["measured_on"]["id"] == str(resold.id) and evaluation["measured_on"]["provider_name"] == "OpenRouter"
    assert {o["provider_name"] for o in detail["offerings"]} == {"Acme", "OpenRouter"}


def test_offering_detail_and_evidence(client, db_session):
    o = _offering(db_session, "acme-one")
    run = _score(db_session, o, 0.8, 40)
    detail = client.get(f"/v1/offerings/{o.id}").json()
    (fact,) = detail["facts"]
    assert fact["attribute_key"] == "task_quality_score" and fact["task_profile"] == PROFILE and fact["ci"]
    evidence = client.get(f"/v1/evidence/{fact['source']['id']}").json()
    assert evidence["id"] == str(run.evidence_id) and evidence["origin"] == "modellattice_measured"


@pytest.mark.parametrize("path", ["/v1/models/{id}", "/v1/offerings/{id}", "/v1/evidence/{id}"])
def test_lookups_say_not_found(client, path):
    assert client.get(path.format(id=uuid.uuid4())).status_code == 404
    assert client.get(path.format(id="not-an-id")).status_code == 422


def test_mcp_lookups_match_rest(client, db_session, monkeypatch):
    from sqlalchemy.orm import sessionmaker

    from mcp_server import server

    monkeypatch.setattr(server, "SessionLocal", sessionmaker(bind=db_session.get_bind(), autoflush=False, autocommit=False))
    o = _offering(db_session, "acme-one")
    run = _score(db_session, o, 0.8, 40)
    assert server.get_offering(str(o.id)) == client.get(f"/v1/offerings/{o.id}").json()
    assert server.get_model(str(o.model_id)) == client.get(f"/v1/models/{o.model_id}").json()
    assert server.get_evidence(str(run.evidence_id))["origin"] == "modellattice_measured"
    assert server.get_offering(str(uuid.uuid4())) == {"error": "offering not found"}
    assert "not a valid id" in server.get_model("nope")["error"]
