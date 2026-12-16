"""Phase 2 of docs/reviews/2026-12-16-quality-measurement-review.md:
private v2 banks loaded from the DB, repeats with honest n, truncation,
no-tool tasks, capability filters and priority selection."""
import datetime as dt
import json

import pytest
from sqlalchemy import select

from app.evals import runner as runner_module
from app.evals.banks import UnknownTaskBankError, load_bank
from app.evals.batch import incapable_reason, select_priority_targets
from app.evals.model_client import CompletionResult
from app.evals.scorers import score_tool_use
from app.evals.tasks import structured_extraction_v1
from app.models.catalog import Model, Offering, Provider
from app.models.decision import TaskProfile
from app.models.measurement import EvidenceSource, Measurement
from app.models.pricing import PricePoint
from app.models.types import MeasurementStatus, PriceType, SubjectType

NOW = dt.datetime.now(dt.timezone.utc)


def _offering(db, name="test/model", features=None) -> Offering:
    provider = db.execute(select(Provider).where(Provider.name == "OpenRouter")).scalar_one_or_none()
    if provider is None:
        provider = Provider(name="OpenRouter", type="host")
        db.add(provider)
        db.flush()
    model = Model(family=f"family {name}", developer_id=provider.id, modalities=["text"])
    db.add(model)
    db.flush()
    o = Offering(model_id=model.id, provider_id=provider.id, provider_model_name=name,
                 api_features=features if features is not None else {"tool_calling": True, "output_modalities": ["text"]})
    db.add(o)
    db.flush()
    for pt, amount in ((PriceType.INPUT_TOKEN, 1.0), (PriceType.OUTPUT_TOKEN, 2.0)):
        db.add(PricePoint(offering_id=o.id, price_type=pt.value, unit="per_1m_tokens", amount=amount, effective_from=NOW))
    db.commit()
    return o


def _upload_structured_v2(db, n_tasks=3):
    tasks = [dict(t, id=f"v2_{i}") for i, t in enumerate(structured_extraction_v1.TASKS[:n_tasks])]
    db.add(TaskProfile(
        key="structured-extraction", version=2, label="test bank",
        definition={"system_prompt": "extract", "max_tokens": 4096, "schema": structured_extraction_v1.SCHEMA, "tasks": tasks},
    ))
    db.commit()
    return tasks


class _Client:
    """Answers extraction tasks correctly; `flaky` gets every other call wrong;
    `truncate` returns an empty completion cut off at max_tokens."""

    def __init__(self, flaky=False, truncate=False):
        self.flaky, self.truncate, self.calls, self.max_tokens_seen = flaky, truncate, 0, set()

    def complete(self, system, user, max_tokens=1024):
        self.calls += 1
        self.max_tokens_seen.add(max_tokens)
        if self.truncate:
            return CompletionResult(text="", prompt_tokens=100, completion_tokens=max_tokens, latency_ms=5, finish_reason="length")
        if self.flaky and self.calls % 2 == 0:
            return CompletionResult(text="not json", prompt_tokens=100, completion_tokens=5, latency_ms=5, finish_reason="stop")
        for t in structured_extraction_v1.TASKS:
            if t["text"] == user:
                return CompletionResult(text=json.dumps(t["gold"]), prompt_tokens=100, completion_tokens=20, latency_ms=5, finish_reason="stop")
        raise AssertionError("unrecognized prompt")


# --- loading -----------------------------------------------------------------


def test_v1_banks_come_from_code_and_v2_from_the_database(db_session):
    assert len(load_bank(db_session, "structured-extraction", 1).TASKS) == len(structured_extraction_v1.TASKS)
    with pytest.raises(UnknownTaskBankError, match="has not been uploaded"):
        load_bank(db_session, "structured-extraction", 2)
    _upload_structured_v2(db_session)
    bank = load_bank(db_session, "structured-extraction", 2)
    assert [t["id"] for t in bank.TASKS] == ["v2_0", "v2_1", "v2_2"] and bank.max_tokens == 4096
    assert len(bank.content_hash) == 16


def test_code_edit_reference_fix_never_reaches_the_runner():
    from app.evals.banks import bank_from_definition

    bank = bank_from_definition("code-edit", 2, {"system_prompt": "fix", "tasks": [{
        "id": "c1", "description": "Return a+b.", "starter_code": "def f(a, b):\n    return a - b\n",
        "test_code": "from solution import f\ndef test_f():\n    assert f(1, 2) == 3\n",
        "reference_fix": "def f(a, b):\n    return a + b\n",
    }]})
    task = bank.TASKS[0]
    assert "reference_fix" not in task and "return a - b" in task["prompt"]


# --- upload validation -------------------------------------------------------


def _code_bank(starter, fix):
    return {"key": "code-edit", "version": 2, "system_prompt": "fix", "tasks": [{
        "id": "c1", "description": "Return a+b.", "starter_code": starter, "reference_fix": fix,
        "test_code": "from solution import f\ndef test_f():\n    assert f(1, 2) == 3\n",
    }]}


def test_validator_proves_every_code_task_is_a_real_bug_with_a_real_fix():
    from scripts.upload_task_bank import validate

    bug, fix = "def f(a, b):\n    return a - b\n", "def f(a, b):\n    return a + b\n"
    assert validate(_code_bank(bug, fix), min_tasks=1) == []
    assert any("already passes" in p for p in validate(_code_bank(fix, fix), min_tasks=1))
    assert any("reference fix fails" in p for p in validate(_code_bank(bug, bug), min_tasks=1))


def test_validator_rejects_small_duplicate_or_incomplete_banks():
    from scripts.upload_task_bank import validate

    bank = {"key": "tool-use-agent", "version": 1, "system_prompt": "x",
            "tools": [{"type": "function", "function": {"name": "calculate"}}],
            "tasks": [{"id": "t", "prompt": "p", "expected_tool": "nope", "expected_args": {}}, {"id": "t", "prompt": "p"}]}
    problems = validate(bank, min_tasks=40)
    joined = " | ".join(problems)
    for needle in ("version must be", "at least 40", "duplicate task id", "missing expected_tool", "doesn't offer"):
        assert needle in joined


def test_upload_writes_the_task_profile_row(db_session, monkeypatch, tmp_path):
    import app.db
    from scripts import upload_task_bank

    tasks = [dict(t, id=f"u{i}") for i, t in enumerate(structured_extraction_v1.TASKS)]
    path = tmp_path / "bank.json"
    path.write_text(json.dumps({"key": "structured-extraction", "version": 2, "label": "L", "system_prompt": "s",
                                "schema": structured_extraction_v1.SCHEMA, "tasks": tasks}), encoding="utf-8")

    class _NoClose:
        def __getattr__(self, n):
            return getattr(db_session, n)

        def close(self):
            pass

    monkeypatch.setattr(app.db, "SessionLocal", lambda: _NoClose())
    assert upload_task_bank.main([str(path), "--min-tasks", "1"]) == 0
    assert db_session.get(TaskProfile, ("structured-extraction", 2)) is None  # dry run
    assert upload_task_bank.main([str(path), "--min-tasks", "1", "--apply"]) == 0
    row = db_session.get(TaskProfile, ("structured-extraction", 2))
    assert row.metrics["n_tasks"] == len(tasks) and len(load_bank(db_session, "structured-extraction", 2).TASKS) == len(tasks)


# --- repeats, truncation -----------------------------------------------------


def test_repeats_never_inflate_n_and_report_consistency(db_session):
    tasks = _upload_structured_v2(db_session, n_tasks=3)
    o = _offering(db_session)
    client = _Client()
    report = runner_module.run_evaluation(db_session, o, "structured-extraction", 2, client, repeats=3)

    assert client.calls == 9 and client.max_tokens_seen == {4096}
    m = db_session.get(Measurement, report.measurement_id)
    assert m.sample_size == len(tasks) == m.value["n"]  # 3 tasks, not 9 attempts
    assert m.value["repeats"] == 3 and m.value["consistency"] == pytest.approx(1.0)
    evidence = db_session.get(EvidenceSource, m.evidence_id)
    assert load_bank(db_session, "structured-extraction", 2).content_hash in evidence.method


def test_inconsistent_attempts_lower_consistency_and_use_majority_pass(db_session):
    _upload_structured_v2(db_session, n_tasks=3)
    o = _offering(db_session)
    report = runner_module.run_evaluation(db_session, o, "structured-extraction", 2, _Client(flaky=True), repeats=2)
    m = db_session.get(Measurement, report.measurement_id)
    assert m.value["consistency"] == pytest.approx(0.0)  # every task: one right, one wrong
    assert m.value["raw"] == pytest.approx(0.5) and m.value["pass_rate"] == pytest.approx(0.0)  # 1 of 2 is no majority


def test_a_truncated_empty_completion_is_a_failure_not_a_zero(db_session):
    o = _offering(db_session)
    report = runner_module.run_evaluation(db_session, o, "structured-extraction", 1, _Client(truncate=True))
    assert report.measurement_id is None
    assert report.failed_tasks == len(structured_extraction_v1.TASKS)
    assert report.spent_usd > 0  # truncated calls are still billed, and counted against the budget


# --- no-tool tasks -----------------------------------------------------------


def test_a_no_tool_task_passes_only_when_no_tool_is_called():
    assert score_tool_use(None, None, {}).passed
    assert score_tool_use([], None, {}).passed
    result = score_tool_use([{"name": "calculate", "arguments": {}}], None, {})
    assert not result.passed and result.score == 0.0


# --- capability filters and priority selection --------------------------------


def test_capability_filter_needs_text_output_and_tool_calling(db_session):
    music = _offering(db_session, "google/lyria", features={"output_modalities": ["audio"]})
    no_tools = _offering(db_session, "x/no-tools", features={"tool_calling": False, "output_modalities": ["text"]})
    unknown = _offering(db_session, "x/unknown", features={})
    assert "not text" in incapable_reason(music, "structured-extraction")
    assert incapable_reason(no_tools, "structured-extraction") is None
    assert "tool-calling" in incapable_reason(no_tools, "tool-use-agent")
    assert incapable_reason(unknown, "code-edit") is None  # no signal: not excluded


def test_priority_selection_skips_missing_and_fresh_s3_targets(db_session, monkeypatch):
    import app.evals.batch as batch

    monkeypatch.setattr(batch, "PRIORITY_SETS", {"t": ["a/one", "a/two", "a/missing", "a/music"]})
    one, two = _offering(db_session, "a/one"), _offering(db_session, "a/two")
    _offering(db_session, "a/music", features={"output_modalities": ["audio"]})
    db_session.add(Measurement(
        subject_type=SubjectType.OFFERING.value, subject_id=two.id, attribute_key="task_quality_score",
        value={"raw": 0.9}, status=MeasurementStatus.SUPPORTED.value, context={"task_profile": "code-edit@2"},
        sample_size=50, maturity="S3", observed_at=NOW - dt.timedelta(days=2),
    ))
    db_session.commit()

    sel = select_priority_targets(db_session, "t", "code-edit", 2)
    assert [t.offering.id for t in sel.targets] == [one.id]
    reasons = dict(sel.skipped)
    assert "fresh S3" in reasons["a/two"] and "not in the catalog" in reasons["a/missing"] and "not text" in reasons["a/music"]

    # A stale S3 score, or one at another version, does not block re-evaluation.
    assert [t.offering.id for t in select_priority_targets(db_session, "t", "code-edit", 3).targets] == [one.id, two.id]


def test_unknown_priority_set_is_refused(db_session):
    with pytest.raises(KeyError):
        select_priority_targets(db_session, "no-such-set", "code-edit", 2)


def test_a_trailing_full_stop_does_not_change_a_text_value():
    from app.evals.scorers import _values_match

    assert _values_match("Quillfeather Stationery Ltd.", "Quillfeather Stationery Ltd")
    assert not _values_match("Quillfeather Stationery", "Quillfeather Stationery Ltd")


def test_scores_are_broken_down_by_difficulty_tier(db_session):
    tasks = [dict(t, id=f"d{i}", difficulty="hard" if i % 2 else "standard") for i, t in enumerate(structured_extraction_v1.TASKS)]
    db_session.add(TaskProfile(key="structured-extraction", version=2, label="tiers", definition={
        "system_prompt": "x", "schema": structured_extraction_v1.SCHEMA, "tasks": tasks}))
    db_session.commit()
    o = _offering(db_session)
    report = runner_module.run_evaluation(db_session, o, "structured-extraction", 2, _Client())
    tiers = db_session.get(Measurement, report.measurement_id).value["by_difficulty"]
    assert set(tiers) == {"hard", "standard"}
    assert tiers["hard"]["n"] + tiers["standard"]["n"] == len(tasks)
    assert tiers["hard"]["pass_rate"] == pytest.approx(1.0) and tiers["hard"]["pass_ci"][0] < 1.0
