"""A recommendation must never read as meeting a limit that was not applied:
unknown fields are refused, known failures are excluded with a reason, and a
limit with no evidence behind it is named on the candidate. Also covers what
`/v1/recommend` says about regional addresses, batch-only listings, task
size, and an evaluation of the same model on another host.
"""
import datetime as dt

import pytest

from app.models.catalog import Deployment, Model, Offering, Provider
from app.models.measurement import AttributeDefinition, Measurement
from app.models.pricing import PricePoint
from app.models.types import MeasurementStatus, PriceType, SubjectType
from app.schemas.recommend import Workload

NOW = dt.datetime.now(dt.timezone.utc)


def _provider(db, name):
    provider = db.query(Provider).filter_by(name=name).first()
    if provider is None:
        provider = Provider(name=name, type="both")
        db.add(provider)
        db.flush()
    return provider


def _measure(db, offering, key, value, status=MeasurementStatus.SUPPORTED.value, at=NOW, **kw):
    if db.get(AttributeDefinition, key) is None:
        db.add(AttributeDefinition(key=key, dimension="D00", label=key, value_type="number"))
    on_model = key in ("intelligence_index", "coding_index", "agentic_index")  # third-party scores belong to the model
    db.add(Measurement(
        subject_type=(SubjectType.MODEL if on_model else SubjectType.OFFERING).value,
        subject_id=offering.model_id if on_model else offering.id, attribute_key=key,
        value=value if isinstance(value, dict) else {"raw": value}, status=status, observed_at=at, **kw,
    ))
    db.commit()


def _offering(db, slug, provider="Host", model=None, modalities=("text",), features=None, context=None,
              prices=(1.0, 2.0), regions=()):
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
    if context is not None:
        _measure(db, o, "max_context_tokens", context)
    return o


def _post(client, constraints=None, **body):
    return client.post("/v1/recommend", json={"task_profile": "structured-extraction@1", "constraints": constraints or {}, **body})


def _ask(client, constraints=None, **body):
    resp = _post(client, constraints, **body)
    assert resp.status_code == 200, resp.text
    out = resp.json()
    return (
        {r["offering_id"]: r for r in out["recommendations"]},
        {e["offering_id"]: e["reason"] for e in out["excluded"]},
        out,
    )


# --- anything not understood is refused, by name ---------------------------------


@pytest.mark.parametrize("body, named", [
    ({"required_capabilities": ["vision"]}, "required_capabilities"),
    ({"constraints": {"latency": {"maximum_seconds": 1}}}, "latency"),
    ({"constraints": {"requires": ["vision_input"]}}, "tool_calling"),  # the error lists what IS supported
    ({"constraints": {"input_modalities": ["pdf"]}}, "file"),
    ({"policy": "best_one"}, "quality_first"),
    ({"dimensions": [{"attribute_key": "intelligence_index", "wieght": 2}]}, "wieght"),
    ({"workload": {"input_tokens": 5}}, "input_tokens"),
])
def test_unknown_requirements_are_refused_not_ignored(client, db_session, body, named):
    _offering(db_session, "any")
    resp = client.post("/v1/recommend", json={"task_profile": "structured-extraction@1", **body})
    assert resp.status_code == 422
    assert named in resp.text


# --- requirements that can be checked ----------------------------------------------


def test_known_shortfalls_are_excluded_with_the_reason(client, db_session):
    good = _offering(db_session, "good", modalities=("text", "image", "file"), context=200_000)
    text_only = _offering(db_session, "text-only", modalities=("text",), context=200_000)
    small = _offering(db_session, "small", modalities=("text", "image", "file"), context=8_000)

    recs, excluded, _ = _ask(client, {"input_modalities": ["image", "file"], "min_context_tokens": 100_000})

    assert list(recs) == [str(good.id)]
    assert recs[str(good.id)]["unverified_constraints"] == []
    assert recs[str(good.id)]["why"][0] == "meets all hard constraints in this request"
    assert "no file, image" in excluded[str(text_only.id)]
    assert "8,000" in excluded[str(small.id)] and "100,000" in excluded[str(small.id)]


def test_output_modalities_are_checked(client, db_session):
    draws = _offering(db_session, "draws", features={"output_modalities": ["image", "text"]})
    writes = _offering(db_session, "writes", features={"output_modalities": ["text"]})
    recs, excluded, _ = _ask(client, {"output_modalities": ["image"]})
    assert list(recs) == [str(draws.id)] and "no image" in excluded[str(writes.id)]


def test_a_limit_without_evidence_is_named_and_ranks_below_checked_candidates(client, db_session):
    unknown = _offering(db_session, "unknown", prices=(0.1, 0.1))  # cheapest, but nobody measured its latency
    checked = _offering(db_session, "checked", prices=(5.0, 5.0))
    slow = _offering(db_session, "slow")
    for offering, latency in ((checked, 800), (slow, 9000)):
        _measure(db_session, offering, "p95_latency_ms", latency)
    for offering in (unknown, checked, slow):
        _measure(db_session, offering, "task_quality_score", 0.9, context={"task_profile": "structured-extraction@1"})

    recs, excluded, out = _ask(client, {"max_p95_latency_ms": 1000}, policy="cost_first")

    assert [r["offering_id"] for r in out["recommendations"]] == [str(checked.id), str(unknown.id)]
    assert recs[str(checked.id)]["unverified_constraints"] == []
    assert recs[str(unknown.id)]["unverified_constraints"] == ["max_p95_latency_ms"]
    assert "NOT checked" in recs[str(unknown.id)]["why"][0] and "max_p95_latency_ms" in recs[str(unknown.id)]["why"][0]
    assert not any("meets all hard constraints" in w for w in recs[str(unknown.id)]["why"])
    assert "9000 ms" in excluded[str(slow.id)]


def test_every_kind_of_missing_evidence_is_reported(client, db_session):
    o = _offering(db_session, "blank", modalities=(), prices=None)
    recs, _, _ = _ask(client, {
        "max_cost_per_1k_tasks_usd": 5, "max_p95_latency_ms": 1000, "min_context_tokens": 10,
        "input_modalities": ["text"], "output_modalities": ["text"],
    })
    assert sorted(recs[str(o.id)]["unverified_constraints"]) == [
        "input_modalities", "max_cost_per_1k_tasks_usd", "max_p95_latency_ms", "min_context_tokens", "output_modalities",
    ]


def test_context_size_recorded_only_in_limits_still_counts(client, db_session):
    o = _offering(db_session, "seeded")
    o.limits = {"max_context_tokens": 64_000}
    db_session.commit()
    _, excluded, _ = _ask(client, {"min_context_tokens": 100_000})
    assert "64,000" in excluded[str(o.id)]
    recs, _, _ = _ask(client, {"min_context_tokens": 32_000})
    assert recs[str(o.id)]["unverified_constraints"] == []


def test_required_feature_reason_separates_absent_from_unknown(client, db_session):
    no = _offering(db_session, "no", features={"tool_calling": False})
    unknown = _offering(db_session, "unknown")
    _, excluded, _ = _ask(client, {"requires": ["tool_calling"]})
    assert excluded[str(no.id)] == "missing required feature: tool_calling"
    assert "not confirmed" in excluded[str(unknown.id)]


# --- connections that match the request ----------------------------------------------


def test_eu_request_gets_an_eu_address_for_google(client, db_session):
    o = _offering(db_session, "gemini-x", provider="Google", regions=[
        ("us-central1", "US"), ("europe-west1", "EU"), ("eu", "EU"), ("global", None),
    ])

    recs, _, _ = _ask(client, {"data_residency": ["EU"]})
    connection = recs[str(o.id)]["connection"]
    assert set(connection["region_base_urls"]) == {"eu", "europe-west1"}
    assert connection["region_base_urls"]["europe-west1"].startswith("https://europe-west1-aiplatform.googleapis.com/")
    assert connection["region_base_urls"]["eu"].startswith("https://aiplatform.eu.rep.googleapis.com/")
    assert connection["api_base_url"] in connection["region_base_urls"].values()
    assert any("not a contractual guarantee" in w and "Vertex AI" in w for w in recs[str(o.id)]["why"])

    # Without a residency limit nothing changes: the general address.
    recs, _, _ = _ask(client)
    assert recs[str(o.id)]["connection"]["api_base_url"] == "https://generativelanguage.googleapis.com/v1beta"
    assert recs[str(o.id)]["connection"]["region_base_urls"] is None


def test_residency_without_a_regional_address_gives_no_address(client, db_session):
    o = _offering(db_session, "gpt-x", provider="OpenAI", regions=[("eu", "EU")])
    recs, _, _ = _ask(client, {"data_residency": ["EU"]})
    assert recs[str(o.id)]["connection"] is None
    assert any("No regional address on file" in w for w in recs[str(o.id)]["why"])


def test_no_training_evidence_does_not_carry_over_to_the_regional_service(client, db_session):
    """Google's no-training statement on file is the Gemini API's."""
    o = _offering(db_session, "gemini-x", provider="Google", features={"no_training_on_inputs": True}, regions=[("eu", "EU")])
    recs, _, _ = _ask(client, {"no_training_on_inputs": True})
    assert str(o.id) in recs
    _, excluded, _ = _ask(client, {"no_training_on_inputs": True, "data_residency": ["EU"]})
    assert "Vertex AI" in excluded[str(o.id)]


def test_batch_only_listing_is_never_recommended(client, db_session):
    base = _offering(db_session, "acme/one", provider="OpenRouter", prices=(1.0, 2.0))
    batch = _offering(db_session, "acme/one:batch", provider="OpenRouter", model=base.model, prices=(0.5, 1.0))
    recs, excluded, _ = _ask(client, policy="cost_first")
    assert list(recs) == [str(base.id)]
    assert "batch" in excluded[str(batch.id)]

    listed = {o["id"]: o for o in client.get("/v1/offerings").json()}
    assert listed[str(base.id)]["connection"]["model_id"] == "acme/one"
    assert listed[str(batch.id)]["connection"] is None  # an address that answers 404 is worse than none


# --- cost follows the size of the task --------------------------------------------------


def test_cost_and_its_ceiling_use_the_stated_task_size(client, db_session):
    cheap_input = _offering(db_session, "cheap-input", prices=(1.0, 20.0))
    cheap_output = _offering(db_session, "cheap-output", prices=(5.0, 1.0))

    recs, _, out = _ask(client)
    assert out["cost_assumptions"] == Workload().model_dump()
    assert (out["cost_assumptions"]["avg_input_tokens"], out["cost_assumptions"]["avg_output_tokens"]) == (500, 300)
    assert recs[str(cheap_input.id)]["est_cost_per_1k_tasks_usd"] == 6.5
    assert recs[str(cheap_output.id)]["est_cost_per_1k_tasks_usd"] == 2.8

    # A 100,000-token document: which one is cheaper flips, and so does the ceiling's answer.
    document = {"avg_input_tokens": 100_000, "avg_output_tokens": 500}
    recs, excluded, out = _ask(client, {"max_cost_per_1k_tasks_usd": 200}, workload=document)
    assert out["cost_assumptions"] == {**Workload().model_dump(), **document}
    assert recs[str(cheap_input.id)]["est_cost_per_1k_tasks_usd"] == 110.0
    assert "$500.50" in excluded[str(cheap_output.id)]


@pytest.mark.parametrize("mode", ["relative", "absolute"])
def test_cost_dimension_uses_the_stated_task_size(client, db_session, mode):
    cheap_input = _offering(db_session, "cheap-input", prices=(1.0, 20.0))
    cheap_output = _offering(db_session, "cheap-output", prices=(5.0, 1.0))
    body = {"policy": "capability_weighted", "mode": mode, "dimensions": [{"attribute_key": "cost_per_1k_tasks_usd"}]}
    _, _, out = _ask(client, **body)
    assert out["recommendations"][0]["offering_id"] == str(cheap_output.id)
    _, _, out = _ask(client, workload={"avg_input_tokens": 100_000, "avg_output_tokens": 500}, **body)
    assert out["recommendations"][0]["offering_id"] == str(cheap_input.id)


def test_a_task_larger_than_the_context_window_is_excluded(client, db_session):
    o = _offering(db_session, "small", context=8_000)
    _, excluded, _ = _ask(client, workload={"avg_input_tokens": 100_000, "avg_output_tokens": 500})
    assert "100,500" in excluded[str(o.id)]


# --- the same model on another host --------------------------------------------------------


def test_evaluation_on_another_host_follows_the_model_and_says_so(client, db_session):
    direct = _offering(db_session, "acme-one", provider="Acme")
    resold = _offering(db_session, "acme/one", provider="OpenRouter", model=direct.model)
    other = _offering(db_session, "other/two", provider="OpenRouter")
    profile = {"task_profile": "structured-extraction@1"}
    _measure(db_session, resold, "task_quality_score", {"raw": 0.91, "ci": [0.85, 0.95]}, context=profile, sample_size=50, maturity="S3")

    recs, _, out = _ask(client, policy="quality_first")

    quality = recs[str(direct.id)]["quality"]
    assert quality["status"] == "evaluated" and quality["score"] == 0.91 and quality["scope"] == "same_model"
    same = quality["same_model_evaluation"]
    assert same["offering_id"] == str(resold.id) and same["provider_name"] == "OpenRouter"
    assert (same["score"], same["ci_low"], same["ci_high"], same["sample_size"], same["maturity"]) == (0.91, 0.85, 0.95, 50, "S3")
    assert any("measured on the same model through OpenRouter" in w and "quantized" in w for w in recs[str(direct.id)]["why"])
    assert recs[str(resold.id)]["quality"]["scope"] == "this_offering"
    assert recs[str(resold.id)]["quality"]["same_model_evaluation"] is None
    assert recs[str(other.id)]["quality"]["same_model_evaluation"] is None and recs[str(other.id)]["quality"]["scope"] is None
    assert [r["offering_id"] for r in out["recommendations"]][-1] == str(other.id)  # the unevaluated model ranks last


def test_same_model_evaluation_comes_from_the_best_evidence_for_this_profile(client, db_session):
    direct = _offering(db_session, "acme-one", provider="Acme")
    profile = {"task_profile": "structured-extraction@1"}
    few = _offering(db_session, "acme/one:a", provider="HostA", model=direct.model)
    many = _offering(db_session, "acme/one:b", provider="HostB", model=direct.model)
    wrong_task = _offering(db_session, "acme/one:c", provider="HostC", model=direct.model)
    _measure(db_session, few, "task_quality_score", 1.0, context=profile, sample_size=3, maturity="S1")
    _measure(db_session, many, "task_quality_score", 0.8, context=profile, sample_size=50, maturity="S3")
    _measure(db_session, wrong_task, "task_quality_score", 0.99, context={"task_profile": "translation-en-bn@1"}, sample_size=500, maturity="S3")
    recs, _, _ = _ask(client)
    assert recs[str(direct.id)]["quality"]["same_model_evaluation"]["offering_id"] == str(many.id)


# --- how current and how agreed each score is --------------------------------------------------


def test_each_capability_score_carries_its_status_and_date(client, db_session):
    fresh = _offering(db_session, "fresh")
    disputed = _offering(db_session, "disputed")
    blank = _offering(db_session, "blank")
    observed, verified = NOW - dt.timedelta(days=200), NOW - dt.timedelta(hours=1)
    _measure(db_session, fresh, "intelligence_index", 40, at=observed, last_verified_at=verified)
    _measure(db_session, disputed, "intelligence_index", 99, status=MeasurementStatus.CONFLICTING.value, at=observed)

    recs, _, out = _ask(client, policy="capability_weighted", dimensions=[{"attribute_key": "intelligence_index"}])
    score = {oid: r["capability_scores"][0] for oid, r in recs.items()}
    assert out["recommendations"][0]["offering_id"] == str(fresh.id)  # a disputed 99 doesn't win
    assert score[str(fresh.id)]["status"] == "supported"
    assert score[str(fresh.id)]["last_verified_at"][:13] == verified.isoformat()[:13]
    assert score[str(disputed.id)]["status"] == "conflicting" and score[str(disputed.id)]["raw_value"] is None
    assert score[str(disputed.id)]["last_verified_at"][:10] == observed.isoformat()[:10]  # never a check that wasn't recorded
    assert score[str(blank.id)]["status"] == "unknown" and score[str(blank.id)]["last_verified_at"] is None
