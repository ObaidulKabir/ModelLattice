"""The translation-en-bn profile: its registration, the judge's extra room and
time, its model list and the admin page. Fixture clients only - no live call."""
import hashlib
import json

import pytest
from sqlalchemy import select

import app.evals.jobs as jobs
from app.evals import runner, scorers
from app.evals.banks import content_hash, load_bank
from app.evals.model_client import CompletionResult
from app.evals.priority import PRIORITY_SETS, SET_PARAMS
from app.evals.tasks import translation_en_bn_v1 as translation
from app.models.decision import TaskProfile
from app.models.evaluation import EvalResult
from app.models.measurement import Measurement
from scripts.upload_task_bank import validate
from tests.test_eval_jobs_admin import _login, admin_on  # noqa: F401 (fixture)
from tests.test_eval_runner_judge_and_tools import CandidateClient, JudgeClient, _make_offering

KEY = "translation-en-bn"


class Recorder:
    """Answers like a model and keeps what it was asked."""

    def __init__(self, text, finish_reason="stop"):
        self.text, self.finish_reason, self.calls = text, finish_reason, []

    def complete(self, system, user, max_tokens=1024, timeout=60.0):
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens, "timeout": timeout})
        return CompletionResult(text=self.text, prompt_tokens=700, completion_tokens=300, latency_ms=9, finish_reason=self.finish_reason)


def _judge(score=0.9):
    return Recorder(json.dumps({"score": score, "reasoning": "fixture"}))


def _bank(n=30):
    tasks = [{**translation.TASKS[i % len(translation.TASKS)], "id": f"t{i}", "difficulty": "hard" if i % 2 else "standard"} for i in range(n)]
    return {"key": KEY, "version": 2, "label": "t", "system_prompt": translation.SYSTEM_PROMPT, "max_tokens": 4096, "tasks": tasks}


def _upload(db):
    bank = _bank()
    db.add(TaskProfile(key=KEY, version=2, label="t", definition={k: bank[k] for k in ("system_prompt", "max_tokens", "tasks")},
                       metrics={"content_hash": "bn", "n_tasks": 30}))
    db.commit()


def test_the_instructions_are_the_ones_the_judge_was_checked_with():
    """A failure means the judge is no longer proven: check it again
    (research-engine/second_check.py) before you change these values. The
    judge reads both texts; the general one is shared with other profiles."""
    def digest(text):
        return hashlib.sha256(json.dumps(text, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]

    assert digest(translation.build_judge_prompt(translation.TASKS[0], "")) == "f0954b2d659d"
    assert digest(scorers.JUDGE_SYSTEM_PROMPT) == "107f1d38983d"


def test_candidate_and_judge_get_the_right_text_room_and_time(db_session):
    candidate, judge = Recorder("অনুবাদ"), _judge()
    report = runner.run_evaluation(
        db_session, _make_offering(db_session, "a/cand"), KEY, 1, candidate,
        judge_client=judge, judge_offering=_make_offering(db_session, translation.JUDGE),
    )
    assert report.n_tasks == len(translation.TASKS) and report.mean_score == pytest.approx(0.9)
    for call, task in zip(candidate.calls, translation.TASKS, strict=True):
        assert call == {"system": translation.SYSTEM_PROMPT, "user": task["source"], "max_tokens": 4096, "timeout": 180.0}
    for call, task in zip(judge.calls, translation.TASKS, strict=True):
        assert (call["max_tokens"], call["timeout"]) == (12000, 600.0)
        assert call["user"] == translation.build_judge_prompt(task, "অনুবাদ")


def test_other_profiles_keep_the_default_judge_limits(db_session):
    judge = _judge()
    runner.run_evaluation(db_session, _make_offering(db_session, "a/cand"), "rag-qa", 1, CandidateClient(),
                          judge_client=judge, judge_offering=_make_offering(db_session, "b/judge"))
    assert {(c["max_tokens"], c["timeout"]) for c in judge.calls} == {(1024, 60.0)}


def test_only_the_checked_judge_may_score_translation(db_session):
    with pytest.raises(runner.JudgeRequiredError, match="checked against a person"):
        runner.run_evaluation(db_session, _make_offering(db_session, "a/cand"), KEY, 1, Recorder("x"),
                              judge_client=JudgeClient(), judge_offering=_make_offering(db_session, "b/judge"))
    good = {**jobs.DEFAULT_PARAMS, "priority_set": "translation", "profiles": [KEY]}
    assert jobs.normalize_params(good)["judge"] == translation.JUDGE
    with pytest.raises(jobs.JobParamsError, match="may only be judged by"):
        jobs.normalize_params({**good, "judge": "openai/gpt-6-luna"})


def test_a_judge_cut_off_before_its_score_is_not_counted_against_the_model(db_session):
    report = runner.run_evaluation(
        db_session, _make_offering(db_session, "a/cand"), KEY, 1, Recorder("অনুবাদ"),
        judge_client=Recorder("", finish_reason="length"), judge_offering=_make_offering(db_session, translation.JUDGE),
    )
    assert report.n_tasks == 0 and report.measurement_id is None
    rows = db_session.execute(select(EvalResult)).scalars().all()
    assert rows and all(r.score is None and r.raw["error"].startswith("judge_truncated") for r in rows)


def test_the_uploaded_bank_is_validated_and_hashed():
    assert validate(_bank(), min_tasks=30) == []
    assert any("at least 40" in p for p in validate(_bank()))
    broken = _bank()
    broken["tasks"][0] = {**broken["tasks"][0], "must_convey": []}
    del broken["tasks"][1]["source"]
    problems = validate(broken, min_tasks=30)
    assert any("must_convey" in p for p in problems) and any("missing source" in p for p in problems)
    assert len(content_hash({"tasks": _bank()["tasks"]})) == 16


def test_default_and_all_profile_runs_leave_translation_out():
    assert KEY not in jobs.DEFAULT_PARAMS["profiles"] and KEY not in jobs.GENERAL_PROFILES
    assert KEY in jobs.ALL_PROFILES and KEY in jobs.JUDGE_PROFILES


def test_the_whole_list_runs_to_published_s3_scores(db_session):
    _upload(db_session)
    for name in [*PRIORITY_SETS["translation"], translation.JUDGE]:
        _make_offering(db_session, name)
    params = jobs.normalize_params({**jobs.DEFAULT_PARAMS, "priority_set": "translation", **SET_PARAMS["translation"]})

    [preview] = jobs.preview_job(db_session, params)
    assert preview.targets == PRIORITY_SETS["translation"] and preview.attempts == 120
    # 120 x (candidate + judge) at the fixture's $1 / $2 per million tokens: the judge's thinking is in the estimate.
    assert preview.est_cost_usd > 120 * (1400 * 2 + 1800 + 600 * 2) / 1e6

    judge, candidate = _judge(), Recorder("অনুবাদ")
    jobs.run_eval_job(db_session, params, lambda o: judge if o.provider_model_name == translation.JUDGE else candidate, log=lambda *_: None)
    scores = db_session.execute(select(Measurement).where(Measurement.attribute_key == "task_quality_score")).scalars().all()
    assert len(scores) == 4 and len(judge.calls) == 120
    assert all(m.maturity == "S3" and m.sample_size == 30 and m.context["task_profile"] == f"{KEY}@2" for m in scores)


def test_admin_page_fills_the_form_for_the_translation_list(client, admin_on, db_session):  # noqa: F811
    _upload(db_session)
    _login(client)
    page = client.get("/admin/evals?set=translation").text
    start = page[page.index('id="start"'):page.index("<h2>Jobs</h2>")]
    assert '<option value="translation" selected>' in start and f'value="{KEY}" checked' in start
    assert 'value="structured-extraction" checked' not in start
    assert 'name="max_total_budget_usd" value="3.0"' in start and f'value="{translation.JUDGE}"' in start
    assert all(f'value="{m}"' in start for m in PRIORITY_SETS["translation"])
    assert client.get("/admin/evals?set=nonsense").status_code == 200


def test_the_api_accepts_the_new_profile(client):
    body = {"task_profile": f"{KEY}@2"}
    assert client.post("/v1/recommend", json=body).status_code == 200
    assert client.post("/v1/recommend", json={"task_profile": "translation-en-xx@2"}).status_code == 422


def test_load_bank_reads_the_public_samples(db_session):
    bank = load_bank(db_session, KEY, 1)
    assert bank.max_tokens == 4096 and bank.kind == "judge" and len(bank.TASKS) == 3
