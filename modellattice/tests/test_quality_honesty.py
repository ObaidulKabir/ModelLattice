"""Phase 1 of docs/reviews/2026-12-16-quality-measurement-review.md:
published quality scores must be only as certain as their evidence.

Covers fixes 1-6: Wilson intervals, maturity thresholds, no cross-profile
fallback and refusal of unknown profiles, free-variant exclusion, stale
flags, and failed provider calls recorded as failures - never zeros. Plus
the one-off correction script for scores published before the fix.
"""
import datetime as dt
import json

import pytest
from sqlalchemy import select

from app.evals import runner as runner_module
from app.evals.batch import coverage_count, select_targets
from app.evals.model_client import CompletionResult
from app.evals.stats import confidence_interval, maturity_for, wilson_interval
from app.evals.tasks import rag_qa_v1, structured_extraction_v1
from app.models.catalog import Model, Offering, Provider
from app.models.evaluation import EvalResult, EvalRun
from app.models.measurement import EvidenceSource, Measurement
from app.models.pricing import PricePoint
from app.models.relationship import Relationship
from app.models.types import EvidenceType, MeasurementStatus, PriceType, RelationshipType, SubjectType
from app.services.ranking import latest_measurement

NOW = dt.datetime.now(dt.timezone.utc)



def _developer(db, slug):
    """The developer an OpenRouter-style slug names ("vendor/model" -> vendor),
    distinct from the host - so judge/candidate developer checks are realistic."""
    name = slug.split("/", 1)[0] if "/" in slug else slug
    dev = db.execute(select(Provider).where(Provider.name == f"dev:{name}")).scalar_one_or_none()
    if dev is None:
        dev = Provider(name=f"dev:{name}", type="developer")
        db.add(dev)
        db.flush()
    return dev

def _offering(db, name="test/model", provider_name="OpenRouter", price=1.0) -> Offering:
    provider = db.execute(select(Provider).where(Provider.name == provider_name)).scalar_one_or_none()
    if provider is None:
        provider = Provider(name=provider_name, type="host")
        db.add(provider)
        db.flush()
    model = Model(family=f"family {name}", developer_id=_developer(db, name).id, modalities=["text"])
    db.add(model)
    db.flush()
    o = Offering(model_id=model.id, provider_id=provider.id, provider_model_name=name)
    db.add(o)
    db.flush()
    for pt, amount in ((PriceType.INPUT_TOKEN, price), (PriceType.OUTPUT_TOKEN, price * 2)):
        db.add(PricePoint(offering_id=o.id, price_type=pt.value, unit="per_1m_tokens", amount=amount, effective_from=NOW))
    db.commit()
    return o


def _quality(db, offering, profile, score, observed_at=None, n=5, maturity="S2"):
    m = Measurement(
        subject_type=SubjectType.OFFERING.value, subject_id=offering.id, attribute_key="task_quality_score",
        value={"raw": score, "ci": [0.5, 1.0]}, status=MeasurementStatus.SUPPORTED.value,
        context={"task_profile": profile} if profile else {}, sample_size=n, maturity=maturity,
        observed_at=observed_at or NOW,
    )
    db.add(m)
    db.commit()
    return m


# --- fix 1: Wilson intervals --------------------------------------------------


@pytest.mark.parametrize("n, expected_lo", [(3, 0.4385), (5, 0.5655), (30, 0.8865), (50, 0.9287)])
def test_wilson_lower_bound_for_a_perfect_result_matches_the_review_table(n, expected_lo):
    lo, hi = wilson_interval(1.0, n)
    assert lo == pytest.approx(expected_lo, abs=1e-3)
    assert hi == pytest.approx(1.0)


def test_a_perfect_small_sample_never_gets_a_zero_width_interval():
    interval = confidence_interval([1.0, 1.0, 1.0])
    assert interval.hi - interval.lo > 0.5
    assert confidence_interval([0.0, 0.0, 0.0]).hi > 0.5  # nor does a perfect failure


def test_more_tasks_narrow_the_interval():
    small = confidence_interval([1.0] * 3)
    large = confidence_interval([1.0] * 50)
    assert large.lo > small.lo


# --- fix 2: maturity thresholds -----------------------------------------------


def test_maturity_needs_thirty_scored_tasks_for_s3():
    assert maturity_for(0) is None
    assert maturity_for(3) == "S2"
    assert maturity_for(29) == "S2"
    assert maturity_for(30) == "S3"


# --- fix 6: failed provider calls are failures, not zeros ---------------------


class _ScriptedClient:
    """Answers structured-extraction tasks correctly, except for the task
    indexes listed in `fail`, which come back as a provider error."""

    def __init__(self, fail=(), error="http 429: rate limited"):
        self.fail, self.error, self.i = set(fail), error, 0

    def complete(self, system, user, max_tokens=1024):
        i, self.i = self.i, self.i + 1
        if i in self.fail or "all" in self.fail:
            return CompletionResult(text="", prompt_tokens=None, completion_tokens=None, latency_ms=3, error=self.error)
        for task in structured_extraction_v1.TASKS:
            if task["text"] == user:
                return CompletionResult(text=json.dumps(task["gold"]), prompt_tokens=100, completion_tokens=20, latency_ms=5)
        for task in rag_qa_v1.TASKS:
            if task["question"] in user:
                return CompletionResult(text=task.get("gold_answer") or "answer", prompt_tokens=100, completion_tokens=20, latency_ms=5)
        raise AssertionError("unrecognized prompt")


def test_every_call_failing_publishes_no_score(db_session):
    o = _offering(db_session)
    report = runner_module.run_evaluation(db_session, o, "structured-extraction", 1, _ScriptedClient(fail={"all"}))

    assert report.measurement_id is None and report.n_tasks == 0
    assert report.failed_tasks == len(structured_extraction_v1.TASKS)
    assert db_session.execute(select(Measurement)).scalars().all() == []
    results = db_session.execute(select(EvalResult)).scalars().all()
    assert len(results) == len(structured_extraction_v1.TASKS)  # the failures are still on record
    assert all(r.score is None and r.passed is None and r.raw["infrastructure_failure"] for r in results)


def test_a_failed_call_shrinks_the_sample_instead_of_adding_a_zero(db_session):
    o = _offering(db_session)
    report = runner_module.run_evaluation(db_session, o, "structured-extraction", 1, _ScriptedClient(fail={0}))

    m = db_session.get(Measurement, report.measurement_id)
    assert m.value["raw"] == pytest.approx(1.0)  # not 0.8: the failed call is not a wrong answer
    assert m.sample_size == len(structured_extraction_v1.TASKS) - 1
    assert m.value["failed_calls"] == 1


class _ErroringJudge:
    def complete(self, system, user, max_tokens=1024):
        return CompletionResult(text="", prompt_tokens=None, completion_tokens=None, latency_ms=3, error="http 402: no credits")


def test_a_judge_failure_is_not_scored_against_the_candidate(db_session):
    candidate, judge = _offering(db_session, "cand/model"), _offering(db_session, "judge/model")
    report = runner_module.run_evaluation(
        db_session, candidate, "rag-qa", 1, _ScriptedClient(), judge_client=_ErroringJudge(), judge_offering=judge,
    )
    assert report.measurement_id is None
    assert report.failed_tasks == len(rag_qa_v1.TASKS)
    results = db_session.execute(select(EvalResult)).scalars().all()
    assert all(r.score is None and r.raw["judge_failure"] for r in results)


# --- fix 3: no cross-profile fallback; unknown profiles refused ----------------


def test_latest_measurement_never_borrows_another_profiles_score(db_session):
    o = _offering(db_session)
    other = _quality(db_session, o, "code-edit@1", 0.9)
    ms = [other]
    assert latest_measurement(ms, "task_quality_score", "structured-extraction@1") is None
    assert latest_measurement(ms, "task_quality_score", None) is None
    assert latest_measurement(ms, "task_quality_score", "code-edit@1") is other


def test_latest_measurement_still_uses_a_profile_less_row(db_session):
    o = _offering(db_session)
    generic = _quality(db_session, o, None, 0.7)
    assert latest_measurement([generic], "task_quality_score", "structured-extraction@1") is generic


def test_recommend_returns_not_evaluated_rather_than_another_profiles_score(client, db_session):
    o = _offering(db_session)
    _quality(db_session, o, "code-edit@1", 0.95)
    body = client.post("/v1/recommend", json={"task_profile": "structured-extraction@1", "policy": "quality_first"}).json()
    rec = next(r for r in body["recommendations"] if r["offering_id"] == str(o.id))
    assert rec["quality"]["score"] is None and rec["quality"]["status"] == "not_evaluated"


def test_unknown_task_profile_is_refused_everywhere(client, db_session):
    o = _offering(db_session)
    _quality(db_session, o, "structured-extraction@1", 1.0)
    resp = client.post("/v1/recommend", json={"task_profile": "no-such-profile@1"})
    assert resp.status_code == 422 and "unknown task_profile" in resp.json()["detail"]
    resp = client.get("/v1/compare", params={"offering": str(o.id), "task_profile": "no-such-profile@1"})
    assert resp.status_code == 422


def test_mcp_refuses_an_unknown_task_profile():
    from mcp_server.server import compare_models, recommend_model

    assert "unknown task_profile" in recommend_model("no-such-profile@1")["error"]
    assert "unknown task_profile" in compare_models([], task_profile="no-such-profile@1")[0]["error"]


def test_known_profiles_match_the_task_banks():
    from app.task_profiles import KNOWN_TASK_PROFILES

    assert set(KNOWN_TASK_PROFILES) == {f"{k}@{v}" for k in runner_module._PROFILES for v in (1, 2)}


# --- fix 4: free variants ------------------------------------------------------


def test_free_variants_are_excluded_by_default_and_flagged_when_included(client, db_session):
    paid = _offering(db_session, "vendor/model", price=1.0)
    free = _offering(db_session, "vendor/model:free", price=0.0)

    body = client.post("/v1/recommend", json={"task_profile": "structured-extraction@1", "policy": "cost_first"}).json()
    assert [r["offering_id"] for r in body["recommendations"]] == [str(paid.id)]
    reason = next(e["reason"] for e in body["excluded"] if e["offering_id"] == str(free.id))
    assert "free variant" in reason

    body = client.post(
        "/v1/recommend",
        json={"task_profile": "structured-extraction@1", "policy": "cost_first", "include_free_variants": True},
    ).json()
    flags = {r["offering_id"]: r["is_free_variant"] for r in body["recommendations"]}
    assert flags == {str(paid.id): False, str(free.id): True}


def test_a_known_zero_price_counts_as_free_even_without_the_suffix(client, db_session):
    """OpenRouter's "Free Models Router" has no ':free' suffix but costs $0."""
    paid = _offering(db_session, "vendor/model", price=1.0)
    router = _offering(db_session, "openrouter/free", price=0.0)
    body = client.post("/v1/recommend", json={"task_profile": "rag-qa@1", "policy": "cost_first"}).json()
    assert [r["offering_id"] for r in body["recommendations"]] == [str(paid.id)]
    assert any(e["offering_id"] == str(router.id) and "free variant" in e["reason"] for e in body["excluded"])


def test_an_unknown_price_is_never_treated_as_free(db_session):
    from app.services.variants import is_free_offering

    o = _offering(db_session, "vendor/variable")
    assert is_free_offering(o, None) is False
    assert is_free_offering(o, 0.0) is True


# --- fix 5: stale results -------------------------------------------------------


def test_an_evaluation_older_than_fourteen_days_is_flagged_stale(client, db_session):
    old, fresh = _offering(db_session, "old/model"), _offering(db_session, "fresh/model")
    _quality(db_session, old, "structured-extraction@1", 0.9, observed_at=NOW - dt.timedelta(days=20))
    _quality(db_session, fresh, "structured-extraction@1", 0.9, observed_at=NOW - dt.timedelta(days=1))

    recs = client.post("/v1/recommend", json={"task_profile": "structured-extraction@1"}).json()["recommendations"]
    by_id = {r["offering_id"]: r for r in recs}
    assert by_id[str(old.id)]["freshness"]["eval_stale"] is True
    assert any("stale" in w for w in by_id[str(old.id)]["why"])
    assert by_id[str(fresh.id)]["freshness"]["eval_stale"] is False

    rows = client.get(
        "/v1/compare", params={"offering": [str(old.id)], "task_profile": "structured-extraction@1"}
    ).json()
    assert rows[0]["quality"]["eval_stale"] is True and rows[0]["quality"]["eval_age_days"] >= 20


# --- batch selection ------------------------------------------------------------


def test_batch_selection_skips_free_and_batch_variants(db_session):
    _offering(db_session, "a/model")
    _offering(db_session, "a/model:free", price=0.0)
    _offering(db_session, "a/model:batch", price=0.5)
    names = [t.offering.provider_model_name for t in select_targets(db_session, "structured-extraction", 1, limit=10)]
    assert names == ["a/model"]


def test_a_withdrawn_score_does_not_count_as_coverage(db_session):
    o = _offering(db_session)
    m = _quality(db_session, o, "structured-extraction@1", None)
    m.status = MeasurementStatus.NOT_EVALUATED.value
    db_session.commit()
    assert coverage_count(db_session, "structured-extraction", 1) == 0
    assert [t.offering.id for t in select_targets(db_session, "structured-extraction", 1, limit=5)] == [o.id]


# --- one-off correction of scores published before the fix ----------------------


def test_classify_separates_provider_failures_from_model_failures():
    from scripts.recompute_eval_scores import classify

    assert classify({"error": "http 429: rate limited"}) == "infrastructure"
    assert classify({"error": "The read operation timed out"}) == "infrastructure"
    assert classify({"error": "judge_error: http 402"}) == "judge"
    assert classify({"error": "invalid_judge_response", "raw": "x"}) == "judge"
    assert classify({"error": "invalid_json", "raw": "nope"}) == "scored"  # the model answered badly
    assert classify({"error": "no_tool_call_emitted"}) == "scored"
    assert classify({"error": "timeout", "timeout_s": 10}) == "scored"  # candidate code hung under pytest
    assert classify({"f1": 1.0}) == "scored"


def _legacy_run(db, offering, profile_key, task_results):
    """A run as the pre-fix runner wrote it: failed calls stored as 0.0
    with raw={"error": ...}, and an S3 measurement averaging them in."""
    run = EvalRun(task_profile_key=profile_key, task_profile_version=1, offering_id=offering.id, started_at=NOW)
    db.add(run)
    db.flush()
    for i, (score, passed, raw) in enumerate(task_results):
        db.add(EvalResult(eval_run_id=run.id, task_id=f"t{i}", score=score, passed=passed, raw=raw))
    ev = EvidenceSource(type=EvidenceType.PLATFORM_EVAL.value, uri=f"eval_run:{run.id}", method="legacy", collected_at=NOW)
    db.add(ev)
    db.flush()
    mean = sum(s for s, _, _ in task_results) / len(task_results)
    m = Measurement(
        subject_type=SubjectType.OFFERING.value, subject_id=offering.id, attribute_key="task_quality_score",
        value={"raw": mean, "ci": [mean, mean]}, status=MeasurementStatus.SUPPORTED.value,
        context={"task_profile": f"{profile_key}@1"}, evidence_id=ev.id, sample_size=len(task_results),
        maturity="S3", observed_at=NOW,
    )
    db.add(m)
    db.commit()
    return m


class _NoCloseSession:
    def __init__(self, s):
        self._s = s

    def __getattr__(self, name):
        return getattr(self._s, name)

    def close(self):
        pass


def test_recompute_withdraws_all_failed_and_corrects_partial_runs(db_session, monkeypatch):
    import scripts.recompute_eval_scores as script

    a, b, c = _offering(db_session, "a/m"), _offering(db_session, "b/m"), _offering(db_session, "c/m")
    fail = (0.0, False, {"error": "http 402: no credits"})
    ok = (1.0, True, {"f1": 1.0})
    bad_answer = (0.0, False, {"error": "invalid_json", "raw": "x"})
    all_failed = _legacy_run(db_session, a, "structured-extraction", [fail, fail, fail])
    partial = _legacy_run(db_session, b, "structured-extraction", [fail, ok, bad_answer])
    also_failed = _legacy_run(db_session, c, "structured-extraction", [fail, fail, fail])
    # A substitution edge inferred from two 0.0 scores that were really 402s.
    db_session.add(Relationship(
        type=RelationshipType.SUBSTITUTION.value, source_type="offering", source_id=a.id, target_type="offering",
        target_id=c.id, evidence_ids=[f"measurement:{all_failed.id}", f"measurement:{also_failed.id}"],
    ))
    db_session.commit()

    monkeypatch.setattr(script, "SessionLocal", lambda: _NoCloseSession(db_session))
    assert script.main([]) == 0  # dry run writes nothing
    db_session.refresh(all_failed)
    assert all_failed.status == MeasurementStatus.SUPPORTED.value

    assert script.main(["--apply"]) == 0
    db_session.expire_all()

    w = db_session.get(Measurement, all_failed.id)
    assert w.status == MeasurementStatus.NOT_EVALUATED.value and w.value["raw"] is None
    assert w.value["previous"]["raw"] == 0.0 and w.maturity is None

    p = db_session.get(Measurement, partial.id)
    assert p.status == MeasurementStatus.SUPPORTED.value
    assert p.value["raw"] == pytest.approx(0.5)  # the bad answer still counts; the 402 does not
    assert p.sample_size == 2 and p.maturity == "S2" and p.value["failed_calls"] == 1
    assert p.value["ci"][0] < p.value["ci"][1]

    assert db_session.execute(select(Relationship)).scalars().all() == []
    failed_rows = db_session.execute(select(EvalResult).where(EvalResult.score.is_(None))).scalars().all()
    assert len(failed_rows) == 7 and all(r.raw["infrastructure_failure"] for r in failed_rows)

    assert script.main(["--apply"]) == 0  # idempotent: a second pass changes nothing further
    db_session.expire_all()
    assert db_session.get(Measurement, partial.id).value["raw"] == pytest.approx(0.5)
