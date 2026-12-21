"""Knowledge domains: graded capabilities backed by published scores
(app/capabilities.py DOMAINS), from Artificial Analysis's domain indexes in
OpenRouter's catalog and from Epoch AI's own benchmark runs
(app/connectors/epoch_benchmarks.py).
"""
import csv
import datetime as dt
import io
import json
import zipfile

import pytest
from sqlalchemy import select

import app.connectors.openrouter as openrouter
from app.attribute_registry import ensure_attribute_definitions
from app.capabilities import DOMAINS
from app.connectors import epoch_benchmarks as eb
from app.connectors.base import RawOffering, ingest
from app.models.catalog import Model, Offering, Provider
from app.models.measurement import EvidenceSource, Measurement
from app.models.pricing import PricePoint
from app.models.types import EvidenceType, MeasurementStatus, PriceType, ProviderType, SubjectType

NOW = dt.datetime.now(dt.timezone.utc)
AA_URI = openrouter.MODELS_URL


def _provider(db, name):
    p = db.query(Provider).filter_by(name=name).first()
    if p is None:
        p = Provider(name=name, type="both")
        db.add(p)
        db.flush()
    return p


def _offering(db, listing, developer="Acme", host="OpenRouter", family=None, model=None):
    dev, h = _provider(db, developer), _provider(db, host)
    if model is None:
        model = Model(family=family or listing, developer_id=dev.id, modalities=["text"])
        db.add(model)
        db.flush()
    o = Offering(model_id=model.id, provider_id=h.id, provider_model_name=listing, api_features={})
    db.add(o)
    db.flush()
    for t, amount in ((PriceType.INPUT_TOKEN, 1.0), (PriceType.OUTPUT_TOKEN, 2.0)):
        db.add(PricePoint(offering_id=o.id, price_type=t.value, unit="per_1m_tokens", amount=amount, effective_from=NOW))
    db.commit()
    return o


def _score(db, offering, key, value, uri=AA_URI):
    ensure_attribute_definitions(db)
    e = EvidenceSource(type=EvidenceType.THIRD_PARTY.value, uri=uri, method="test", collected_at=NOW)
    db.add(e)
    db.flush()
    db.add(Measurement(subject_type=SubjectType.MODEL.value, subject_id=offering.model_id, attribute_key=key,
                       value={"raw": value}, status=MeasurementStatus.SUPPORTED.value, observed_at=NOW, context={},
                       evidence_id=e.id))
    db.commit()


def _select(client, **body):
    resp = client.post("/v1/select", json=body)
    assert resp.status_code == 200, resp.text
    out = resp.json()
    return out, {c["offering"]["id"]: c for c in out["candidates"]}


# --- the list --------------------------------------------------------------------------------------


def test_the_capability_list_names_each_domain_and_its_source(client):
    out = client.get("/v1/capabilities").json()
    assert out["capability_list_version"] == "2"
    domains = {d["id"]: d for d in out["domains"]}
    assert list(domains) == ["mathematics", "science", "engineering", "medicine", "law", "finance", "economics", "business_operations"]
    assert all(d["kind"] == "graded" and d["origin"] == "third_party_measured" for d in domains.values())
    assert all("best result across the settings" in d["evidence"] for d in domains.values())
    assert "Epoch AI" in domains["science"]["evidence"] and "physics, chemistry and biology" in domains["science"]["label"]
    assert "Source: Artificial Analysis (artificialanalysis.ai) via OpenRouter" in domains["law"]["evidence"]
    assert "Not evidence that a model is fit for clinical decisions" in domains["medicine"]["evidence"]
    assert not set(domains) & {c["id"] for c in out["capabilities"]}


def test_every_domain_score_is_a_rankable_model_score():
    from app.attribute_registry import ATTRIBUTE_DEFINITIONS, RANKABLE_DIMENSIONS

    registered = {a["key"] for a in ATTRIBUTE_DEFINITIONS}
    for d in DOMAINS:
        assert d.attribute_key in registered and RANKABLE_DIMENSIONS[d.attribute_key].subject_type == SubjectType.MODEL.value


# --- selection --------------------------------------------------------------------------------------


def test_a_domain_is_ranked_on_its_score(client, db_session):
    weak, strong, unscored = (_offering(db_session, n) for n in ("acme/weak", "acme/strong", "acme/unscored"))
    _score(db_session, weak, "legal_index", 40)
    _score(db_session, strong, "legal_index", 60)
    out, cands = _select(client, requirements={"domains": ["law"]}, preferences={"quality": 1, "cost": 0})
    assert [c["offering"]["id"] for c in out["candidates"]] == [str(strong.id), str(weak.id), str(unscored.id)]
    law = next(e for e in cands[str(strong.id)]["capabilities"] if e["capability"] == "law")
    assert (law["status"], law["value"], law["scope"], law["origin"]) == ("supported", 60.0, "model", "third_party_measured")
    assert law["evidence"] == "legal_index" and law["source"]["uri"] == AA_URI
    assert next(e for e in cands[str(unscored.id)]["capabilities"])["status"] == "not_evaluated"


def test_domains_combine_with_capabilities_and_can_be_required(client, db_session):
    a, b = _offering(db_session, "acme/a"), _offering(db_session, "acme/b")
    _score(db_session, a, "healthcare_and_medical_index", 50)
    out, cands = _select(client, requirements={"capabilities": ["general_reasoning"], "domains": ["medicine"]},
                         constraints={"require_capability_evidence": False})
    assert [e["capability"] for e in cands[str(a.id)]["capabilities"]] == ["general_reasoning", "medicine"]
    out, _ = _select(client, requirements={"domains": ["medicine"]}, constraints={"require_capability_evidence": True})
    assert [c["offering"]["id"] for c in out["candidates"]] == [str(a.id)]
    assert "no usable evidence for: medicine" in next(e["reason"] for e in out["excluded"] if e["offering_id"] == str(b.id))


def test_an_unknown_domain_is_refused_with_the_valid_ones(client):
    resp = client.post("/v1/select", json={"requirements": {"domains": ["astrology"]}})
    assert resp.status_code == 422
    assert "unknown domain astrology; valid: mathematics, science, engineering" in resp.text


def test_recommend_can_rank_on_a_domain_score(client, db_session):
    weak, strong = _offering(db_session, "acme/weak"), _offering(db_session, "acme/strong")
    _score(db_session, weak, "economics_index", 30)
    _score(db_session, strong, "economics_index", 70)
    resp = client.post("/v1/recommend", json={
        "task_profile": "structured-extraction@1", "policy": "capability_weighted",
        "dimensions": [{"attribute_key": "economics_index", "weight": 1}],
    })
    assert resp.status_code == 200, resp.text
    assert [r["offering_id"] for r in resp.json()["recommendations"]][:2] == [str(strong.id), str(weak.id)]


def test_mcp_select_models_takes_domains(mcp_session, db_session):
    from mcp_server.server import list_capabilities, select_models

    _offering(db_session, "acme/a")
    b = _offering(db_session, "acme/b")
    _score(db_session, b, "finance_and_accounting_index", 66)
    out = select_models(domains=["finance"], quality_weight=1, cost_weight=0)
    assert out["candidates"][0]["offering"]["id"] == str(b.id)
    assert "finance" in [d["id"] for d in list_capabilities()["domains"]]
    assert list(select_models(domains=["astrology"])) == ["error"]


@pytest.fixture
def mcp_session(db_session, monkeypatch):
    from sqlalchemy.orm import sessionmaker

    monkeypatch.setattr("mcp_server.server.SessionLocal", sessionmaker(bind=db_session.get_bind(), autoflush=False, autocommit=False))
    return db_session


# --- Artificial Analysis domain indexes, via OpenRouter ------------------------------------------------


def test_openrouter_domain_indexes_are_read(monkeypatch):
    listing = {"id": "acme/one", "name": "Acme: One", "pricing": {"prompt": "0.000001", "completion": "0.000002"},
               "benchmarks": {"artificial_analysis": {"intelligence_index": 50, "legal_index": 61, "engineering_index": None,
                                                      "cyber_index": 40, "healthcare_and_medical_index": 55.5}}}

    class Resp:
        text = json.dumps({"data": [listing]})

        def raise_for_status(self):
            pass

    monkeypatch.setattr(openrouter.httpx, "get", lambda url, **kw: Resp())
    item = openrouter.fetch_raw(with_endpoints=False)[0][0]
    # Only the documented domain indexes; a null is not a score.
    assert item.domain_indexes == {"legal_index": 61.0, "healthcare_and_medical_index": 55.5}


def _listing(**domain_indexes):
    return RawOffering(
        developer_name="Acme", model_family="One", model_version=None, provider_model_name="acme/one", modalities=["text"],
        context_length=100_000, supports_tool_calling=None, supports_json_schema_output=None, supports_vision_input=False,
        price_input_per_token_usd=1e-6, price_output_per_token_usd=2e-6, domain_indexes=domain_indexes,
    )


def _ingest(db, *items):
    ensure_attribute_definitions(db)
    e = EvidenceSource(type=EvidenceType.OFFICIAL_DOC.value, uri=AA_URI, collected_at=NOW)
    db.add(e)
    db.flush()
    return ingest(db, "OpenRouter", ProviderType.HOST.value, list(items), e)


def _latest(db, key):
    rows = db.execute(select(Measurement).where(Measurement.attribute_key == key).order_by(Measurement.observed_at.desc(), Measurement.id)).scalars().all()
    return rows


def test_domain_indexes_are_stored_on_the_model_with_credit_and_withdrawn_when_gone(db_session):
    _ingest(db_session, _listing(legal_index=61.0))
    (row,) = _latest(db_session, "legal_index")
    model = db_session.execute(select(Model)).scalar_one()
    assert (row.subject_type, row.subject_id, row.value) == (SubjectType.MODEL.value, model.id, {"raw": 61.0})
    assert "Source: Artificial Analysis (artificialanalysis.ai) via OpenRouter" in db_session.get(EvidenceSource, row.evidence_id).method
    assert _ingest(db_session, _listing(legal_index=61.0)).measurements_withdrawn == 0
    assert _ingest(db_session, _listing()).measurements_withdrawn == 1
    statuses = {r.status for r in _latest(db_session, "legal_index")}
    assert statuses == {MeasurementStatus.SUPPORTED.value, MeasurementStatus.UNKNOWN.value}


# --- Epoch AI benchmark runs ------------------------------------------------------------------------


COLUMNS = ["Model version", "mean_score", "Best score (across scorers)", "Release date", "Organization", "stderr", "Started at", "id"]


def _archive(gpqa=(), aime=(), drop=None, columns=COLUMNS):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, rows in (("gpqa_diamond.csv", gpqa), ("otis_mock_aime_2024_2025.csv", aime)):
            if name == drop:
                continue
            text = io.StringIO()
            w = csv.DictWriter(text, fieldnames=columns)
            w.writeheader()
            for version, org, score in rows:
                w.writerow({c: v for c, v in {"Model version": version, "Organization": org, "Best score (across scorers)": score,
                                              "mean_score": score, "stderr": "0.02", "id": f"run-{version}",
                                              "Started at": "2026-12-01T00:00:00Z"}.items() if c in columns})
            z.writestr(name, text.getvalue())
    return buf.getvalue()


def test_the_archive_is_read_and_a_changed_one_refused():
    runs = eb.parse_archive(_archive(gpqa=[("claude-fable-5-2_xhigh", "Anthropic", "0.85"), ("broken", "X", "")],
                                     aime=[("gpt-5-2025-08-07_high", "OpenAI", "0.9")]))
    assert [(r.attribute_key, r.model_version, r.score, r.stderr) for r in runs] == [
        ("gpqa_diamond_score", "claude-fable-5-2_xhigh", 0.85, 0.02), ("otis_mock_aime_score", "gpt-5-2025-08-07_high", 0.9, 0.02),
    ]
    with pytest.raises(ValueError, match="otis_mock_aime_2024_2025.csv is missing"):
        eb.parse_archive(_archive(drop="otis_mock_aime_2024_2025.csv"))
    with pytest.raises(ValueError, match="no column Best score"):
        eb.parse_archive(_archive(columns=["Model version", "Organization", "mean_score"]))


def _epoch(db, content):
    ensure_attribute_definitions(db)
    e = EvidenceSource(type=EvidenceType.THIRD_PARTY.value, uri=eb.DATASET_URL, method="test", collected_at=NOW)
    db.add(e)
    db.flush()
    return eb.ingest_epoch_benchmarks(db, eb.parse_archive(content), e)


def _catalog(db):
    fable = _offering(db, "anthropic/claude-fable-5.2", developer="Anthropic")
    gpt5 = _offering(db, "gpt-5", developer="OpenAI", host="OpenAI")  # a provider's own API id
    gpt4o = _offering(db, "openai/gpt-4o", developer="OpenAI")
    _offering(db, "acme/twin", developer="Acme")
    _offering(db, "other/twin", developer="Other")  # same id, another model
    return fable, gpt5, gpt4o


GPQA = [
    ("claude-fable-5-2_high", "Anthropic", "0.80"),
    ("claude-fable-5-2_xhigh", "Anthropic", "0.85"),  # its best setting
    ("claude-fable-5-2-fallback_max", "Anthropic", "0.95"),  # another configuration: not this model
    ("gpt-5-2025-08-07_high", "OpenAI", "0.82"),  # a dated snapshot of the undated gpt-5
    ("gpt-4o-2024-05-13", "OpenAI", "0.50"),
    ("gpt-4o-2024-08-06", "OpenAI", "0.52"),  # two snapshots: which one openai/gpt-4o serves isn't known
    ("twin", "Acme", "0.4"),  # the id belongs to two models
    ("claude-fable-5-2_low", "Google DeepMind", "0.99"),  # the developers don't match
]


def test_epoch_runs_attach_only_by_exact_rules_and_keep_the_best_setting(db_session):
    fable, gpt5, gpt4o = _catalog(db_session)
    summary = _epoch(db_session, _archive(gpqa=GPQA))
    assert summary == {
        "runs_read": 8, "runs_matched": 3, "models_scored": 2, "not_in_catalog": 1, "ambiguous_snapshot": 2,
        "several_models": 1, "developer_differs": 1, "measurements_written": 2, "measurements_withdrawn": 0,
    }
    rows = {r.subject_id: r for r in _latest(db_session, "gpqa_diamond_score")}
    assert rows[fable.model_id].value == {"raw": 0.85}
    assert rows[fable.model_id].context == {
        "benchmark": "GPQA Diamond", "epoch_model_version": "claude-fable-5-2_xhigh", "setting": "xhigh", "stderr": 0.02,
        "epoch_run_id": "run-claude-fable-5-2_xhigh", "started_at": "2026-12-01T00:00:00Z",
    }
    assert rows[gpt5.model_id].value == {"raw": 0.82} and gpt4o.model_id not in rows


def test_a_plain_listing_wins_over_a_variant_listed_as_its_own_model(db_session):
    plain = _offering(db_session, "acme/kimi-k3", developer="Acme", family="Kimi K3")
    tee = _offering(db_session, "acme/kimi-k3:tee", developer="Acme", family="Kimi K3 (TEE)")
    only_variant = _offering(db_session, "acme/solo:free", developer="Acme", family="Solo")
    summary = _epoch(db_session, _archive(gpqa=[("kimi-k3_low", "Acme", "0.7"), ("solo", "Acme", "0.6")]))
    assert summary["several_models"] == 0 and summary["models_scored"] == 2
    scored = {r.subject_id for r in _latest(db_session, "gpqa_diamond_score")}
    assert scored == {plain.model_id, only_variant.model_id} and tee.model_id not in scored


def test_epoch_reruns_write_nothing_new_and_withdraw_what_is_gone(db_session):
    fable, gpt5, _ = _catalog(db_session)
    _epoch(db_session, _archive(gpqa=GPQA))
    assert _epoch(db_session, _archive(gpqa=GPQA))["measurements_written"] == 0
    gone = _epoch(db_session, _archive(gpqa=[r for r in GPQA if not r[0].startswith("gpt-5")]))
    assert gone["measurements_withdrawn"] == 1
    newest = _latest(db_session, "gpqa_diamond_score")[0]
    assert (newest.subject_id, newest.status) == (gpt5.model_id, MeasurementStatus.UNKNOWN.value)


def test_selection_and_model_detail_name_the_benchmark_run(client, db_session):
    fable, _, _ = _catalog(db_session)
    _epoch(db_session, _archive(gpqa=GPQA))
    _, cands = _select(client, requirements={"domains": ["science"]})
    ev = next(e for e in cands[str(fable.id)]["capabilities"] if e["capability"] == "science")
    assert ev["value"] == 0.85 and ev["source"]["uri"] == eb.DATASET_URL and ev["origin"] == "third_party_measured"
    assert ev["evidence"] == "GPQA Diamond, best of the settings tested: run claude-fable-5-2_xhigh"
    facts = client.get(f"/v1/models/{fable.model_id}").json()["facts"]
    fact = next(f for f in facts if f["attribute_key"] == "gpqa_diamond_score")
    assert fact["value"] == 0.85 and fact["benchmark_run"]["setting"] == "xhigh"
