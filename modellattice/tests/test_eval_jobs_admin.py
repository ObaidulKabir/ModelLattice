"""Eval jobs (app/evals/jobs.py) and the admin page (app/api/admin.py):
login, CSRF, queueing, the worker, cancellation, credit check, schedule
and restart recovery."""
import datetime as dt
import json
import re

import pytest
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

import app.admin_auth as admin_auth
import app.evals.batch as batch_module
import app.evals.jobs as jobs
from app.config import Settings
from app.evals.model_client import CompletionResult
from app.evals.tasks import structured_extraction_v1
from app.models.catalog import Model, Offering, Provider
from app.models.decision import TaskProfile
from app.models.eval_job import EvalJob, EvalSchedule
from app.models.evaluation import EvalRun
from app.models.measurement import Measurement
from app.models.pricing import PricePoint
from app.models.types import PriceType

NOW = dt.datetime.now(dt.timezone.utc)
PARAMS = {"priority_set": "t", "profiles": ["structured-extraction"], "version": 2, "repeats": 1,
          "judge": "", "max_run_budget_usd": 1.0, "max_total_budget_usd": 2.0}


@pytest.fixture()
def setup(db_session, monkeypatch):
    monkeypatch.setattr(batch_module, "PRIORITY_SETS", {"t": ["test/model"]})
    monkeypatch.setattr(jobs, "PRIORITY_SETS", {"t": ["test/model"]})
    provider = Provider(name="OpenRouter", type="host")
    db_session.add(provider)
    db_session.flush()
    model = Model(family="Test", developer_id=provider.id, modalities=["text"])
    db_session.add(model)
    db_session.flush()
    o = Offering(model_id=model.id, provider_id=provider.id, provider_model_name="test/model",
                 api_features={"output_modalities": ["text"], "tool_calling": True})
    db_session.add(o)
    db_session.flush()
    for pt, amount in ((PriceType.INPUT_TOKEN, 1.0), (PriceType.OUTPUT_TOKEN, 2.0)):
        db_session.add(PricePoint(offering_id=o.id, price_type=pt.value, unit="per_1m_tokens", amount=amount, effective_from=NOW))
    tasks = [dict(t, id=f"j{i}") for i, t in enumerate(structured_extraction_v1.TASKS)]
    db_session.add(TaskProfile(key="structured-extraction", version=2, label="t", metrics={"content_hash": "abc", "n_tasks": len(tasks)},
                               definition={"system_prompt": "x", "schema": structured_extraction_v1.SCHEMA, "tasks": tasks}))
    db_session.commit()
    return o


class _Client:
    def __init__(self, on_call=None):
        self.calls, self.on_call = 0, on_call

    def complete(self, system, user, max_tokens=1024):
        self.calls += 1
        if self.on_call:
            self.on_call(self.calls)
        gold = next(t["gold"] for t in structured_extraction_v1.TASKS if t["text"] == user)
        return CompletionResult(text=json.dumps(gold), prompt_tokens=100, completion_tokens=20, latency_ms=5, finish_reason="stop")


def _factory(db_session):
    return sessionmaker(bind=db_session.get_bind(), autoflush=False)


# --- worker ------------------------------------------------------------------------


def test_worker_runs_a_queued_job_and_records_results(db_session, setup):
    job = jobs.enqueue_job(db_session, PARAMS, requested_by="admin@test")
    ran = jobs.poll_once(session_factory=_factory(db_session), client_factory=lambda o: _Client(),
                         credit_fn=lambda: {"limit_remaining": 100.0}, progress_every_s=0)
    assert ran == job.id
    db_session.expire_all()
    job = db_session.get(EvalJob, job.id)
    assert job.status == "done" and job.attempts_done == len(structured_extraction_v1.TASKS)
    assert job.attempts_estimate == len(structured_extraction_v1.TASKS)
    ev = job.summary["profiles"]["structured-extraction"]["evaluated"][0]
    assert ev["offering"] == "test/model" and ev["n"] == len(structured_extraction_v1.TASKS)
    assert db_session.execute(select(Measurement)).scalars().first() is not None


def test_low_credit_fails_the_job_before_any_call(db_session, setup):
    job = jobs.enqueue_job(db_session, PARAMS)
    client = _Client()
    jobs.poll_once(session_factory=_factory(db_session), client_factory=lambda o: client, credit_fn=lambda: {"limit_remaining": 0.5})
    db_session.expire_all()
    job = db_session.get(EvalJob, job.id)
    assert job.status == "failed" and "insufficient OpenRouter credit" in job.error
    assert client.calls == 0 and db_session.execute(select(EvalRun)).scalars().all() == []


def test_cancel_stops_between_attempts_and_publishes_no_partial_score(db_session, setup):
    job = jobs.enqueue_job(db_session, PARAMS)
    factory = _factory(db_session)

    def request_cancel(call_no):
        if call_no == 2:
            s = factory()
            s.get(EvalJob, job.id).cancel_requested = True
            s.commit()
            s.close()

    client = _Client(on_call=request_cancel)
    jobs.poll_once(session_factory=factory, client_factory=lambda o: client, credit_fn=lambda: None, progress_every_s=0)
    db_session.expire_all()
    job = db_session.get(EvalJob, job.id)
    assert job.status == "cancelled" and client.calls == 2
    assert db_session.execute(select(Measurement)).scalars().all() == []  # a partial run never becomes the latest score
    assert len(db_session.execute(select(EvalRun)).scalars().all()) == 1  # but the run itself is on record


def test_a_job_that_crashes_still_shows_what_it_spent(db_session, setup):
    def die(call_no):
        if call_no == 3:
            raise RuntimeError("boom")

    job = jobs.enqueue_job(db_session, PARAMS)
    jobs.poll_once(session_factory=_factory(db_session), client_factory=lambda o: _Client(on_call=die), credit_fn=lambda: None)
    db_session.expire_all()
    job = db_session.get(EvalJob, job.id)
    assert job.status == "failed" and "boom" in job.error
    assert job.spent_usd == pytest.approx(2 * (100 * 1.0 + 20 * 2.0) / 1e6)  # the two calls that finished


def test_an_interrupted_job_shows_only_its_own_spending(db_session, setup):
    started = NOW - dt.timedelta(hours=1)
    job = EvalJob(trigger="manual", params=jobs.normalize_params(PARAMS), status="running", started_at=started)
    db_session.add(job)
    for minutes, profile, version, spent in (
        (5, "structured-extraction", 2, 0.25), (10, "structured-extraction", 2, None),  # its own; the second was cut off early
        (-5, "structured-extraction", 2, 1.0), (5, "code-edit", 2, 1.0), (5, "structured-extraction", 1, 1.0),  # not its own
    ):
        db_session.add(EvalRun(task_profile_key=profile, task_profile_version=version, offering_id=setup.id,
                               started_at=started + dt.timedelta(minutes=minutes), spent_usd=spent))
    db_session.commit()
    jobs.mark_interrupted(db_session)
    assert job.status == "interrupted" and job.spent_usd == pytest.approx(0.25)


def test_only_one_job_runs_at_a_time(db_session, setup):
    running = EvalJob(trigger="manual", params=jobs.normalize_params(PARAMS), status="running")
    db_session.add(running)
    jobs.enqueue_job(db_session, PARAMS)
    assert jobs.poll_once(session_factory=_factory(db_session), client_factory=lambda o: _Client(), credit_fn=lambda: None) is None


def test_restart_marks_running_jobs_interrupted(db_session, setup):
    db_session.add(EvalJob(trigger="manual", params=jobs.normalize_params(PARAMS), status="running"))
    db_session.commit()
    assert jobs.mark_interrupted(db_session) == 1
    assert db_session.execute(select(EvalJob)).scalar_one().status == "interrupted"


def test_schedule_enqueues_once_when_due_and_never_when_off(db_session, setup):
    sched = jobs.get_schedule(db_session)
    assert sched.enabled is False
    assert jobs.enqueue_due_schedule(db_session) is None  # off by default
    sched.enabled, sched.params, sched.every_days = True, jobs.normalize_params(PARAMS), 14
    db_session.commit()
    first = jobs.enqueue_due_schedule(db_session)
    assert first is not None and first.trigger == "scheduled"
    assert jobs.enqueue_due_schedule(db_session) is None  # a job is already queued
    first.status = "done"
    db_session.commit()
    assert jobs.enqueue_due_schedule(db_session) is None  # not due for another 14 days
    assert jobs.enqueue_due_schedule(db_session, now=NOW + dt.timedelta(days=15)) is not None


def test_params_are_validated():
    with pytest.raises(jobs.JobParamsError, match="weekly cap"):
        jobs.normalize_params({**PARAMS, "priority_set": "agent-os", "max_total_budget_usd": 10_000})
    with pytest.raises(jobs.JobParamsError, match="at least one task profile"):
        jobs.normalize_params({**PARAMS, "priority_set": "agent-os", "profiles": ["no-such-profile"]})
    assert jobs.normalize_params({**PARAMS, "priority_set": "agent-os", "profiles": ["rag-qa"], "judge": ""})["judge"] == jobs.DEFAULT_JUDGE
    with pytest.raises(jobs.JobParamsError, match="repeats"):
        jobs.normalize_params({**PARAMS, "priority_set": "agent-os", "repeats": 9})


def test_preview_estimates_cost_without_spending(db_session, setup):
    params = jobs.normalize_params(PARAMS)
    (p,) = jobs.preview_job(db_session, params)
    assert p.targets == ["test/model"] and p.attempts == len(structured_extraction_v1.TASKS)
    assert p.est_cost_usd is not None and p.est_cost_usd > 0
    assert db_session.execute(select(EvalRun)).scalars().all() == []


# --- admin page --------------------------------------------------------------------


@pytest.fixture()
def admin_on(monkeypatch):
    monkeypatch.setattr(admin_auth, "get_settings", lambda: Settings(admin_password="correct horse", environment="development"))
    monkeypatch.setattr(admin_auth, "FAILED_LOGIN_DELAY_S", 0)
    import app.api.admin as admin_api
    monkeypatch.setattr(admin_api, "openrouter_credit", lambda: {"limit_remaining": 12.5})


def _login(client):
    resp = client.post("/admin/login", data={"password": "correct horse"}, follow_redirects=False)
    assert resp.status_code == 303
    page = client.get("/admin/evals")
    return re.search(r'name="csrf" value="([0-9a-f]+)"', page.text).group(1)


def test_admin_does_not_exist_without_a_password(client, monkeypatch):
    monkeypatch.setattr(admin_auth, "get_settings", lambda: Settings(admin_password=None))
    assert client.get("/admin/evals", follow_redirects=False).status_code == 404
    assert client.get("/admin/login").status_code == 404


def test_admin_requires_login(client, admin_on):
    resp = client.get("/admin/evals", follow_redirects=False)
    assert resp.status_code == 303 and resp.headers["location"] == "/admin/login"
    assert client.post("/admin/login", data={"password": "wrong"}).status_code == 401


def test_admin_page_shows_credit_banks_and_coverage(client, admin_on, setup):
    _login(client)
    page = client.get("/admin/evals").text
    assert "$12.50" in page  # OpenRouter credit card
    assert "abc" in page  # the loaded bank's content hash
    assert "structured-extraction" in page and "Queue job" in page


def test_queueing_needs_a_valid_csrf_token_and_an_explicit_confirmation(client, admin_on, setup, db_session):
    token = _login(client)
    form = {"priority_set": "t", "profiles": ["structured-extraction"], "version": "2", "repeats": "1",
            "judge": "", "max_run_budget_usd": "1", "max_total_budget_usd": "2"}
    assert client.post("/admin/evals/run", data=form, follow_redirects=False).status_code == 403
    assert client.post("/admin/evals/run", data={**form, "csrf": "0" * 32}, follow_redirects=False).status_code == 403

    # Step 1: "Queue job" shows a confirmation panel with the values kept - nothing is queued yet.
    resp = client.post("/admin/evals/run", data={**form, "csrf": token}, follow_redirects=False)
    assert resp.status_code == 200 and "Confirm and queue (up to $2.00)" in resp.text
    assert 'name="confirmed" value="yes"' in resp.text and 'name="max_total_budget_usd" value="2.0"' in resp.text
    assert db_session.execute(select(EvalJob)).scalars().all() == []

    # Step 2: confirming queues exactly those params.
    resp = client.post("/admin/evals/run", data={**form, "csrf": token, "confirmed": "yes"}, follow_redirects=False)
    assert resp.status_code == 303 and "queued" in resp.headers["location"]
    job = db_session.execute(select(EvalJob)).scalar_one()
    assert job.status == "queued" and job.requested_by.startswith("admin@") and job.params["max_total_budget_usd"] == 2.0


def test_a_cap_above_remaining_credit_is_refused_at_queue_time_with_values_kept(client, admin_on, setup, db_session):
    token = _login(client)  # admin_on reports $12.50 of credit
    form = {"priority_set": "t", "profiles": ["structured-extraction"], "version": "2", "repeats": "1",
            "judge": "", "max_run_budget_usd": "1", "max_total_budget_usd": "15", "csrf": token, "confirmed": "yes"}
    resp = client.post("/admin/evals/run", data=form, follow_redirects=False)
    assert resp.status_code == 200 and "more than the $12.50 OpenRouter credit left" in resp.text
    assert "Confirm and queue" not in resp.text  # no way to confirm an over-credit job
    assert 'value="15.0"' in resp.text  # the admin's own value is kept, not reset to the default
    assert db_session.execute(select(EvalJob)).scalars().all() == []


def test_invalid_params_rerender_with_the_entered_values(client, admin_on, setup):
    token = _login(client)
    form = {"priority_set": "t", "profiles": ["structured-extraction"], "version": "2", "repeats": "9",
            "judge": "", "max_run_budget_usd": "1", "max_total_budget_usd": "3", "csrf": token}
    resp = client.post("/admin/evals/run", data=form, follow_redirects=False)
    assert resp.status_code == 200 and "repeats must be between 1 and 5" in resp.text and 'value="9"' in resp.text


def test_cancelling_a_queued_job_and_saving_the_schedule(client, admin_on, setup, db_session):
    token = _login(client)
    job = jobs.enqueue_job(db_session, PARAMS)
    client.post(f"/admin/evals/jobs/{job.id}/cancel", data={"csrf": token})
    db_session.expire_all()
    assert db_session.get(EvalJob, job.id).status == "cancelled"

    form = {"csrf": token, "enabled": "on", "every_days": "7", "priority_set": "t", "profiles": ["code-edit"],
            "version": "2", "repeats": "3", "judge": "", "max_run_budget_usd": "5", "max_total_budget_usd": "20"}
    client.post("/admin/evals/schedule", data=form)
    db_session.expire_all()
    sched = db_session.get(EvalSchedule, 1)
    assert sched.enabled and sched.every_days == 7 and sched.params["profiles"] == ["code-edit"]


def test_a_job_can_be_limited_to_some_members_of_the_set(db_session, setup, monkeypatch):
    monkeypatch.setattr(batch_module, "PRIORITY_SETS", {"t": ["test/model", "other/model"]})
    monkeypatch.setattr(jobs, "PRIORITY_SETS", {"t": ["test/model", "other/model"]})
    params = jobs.normalize_params({**PARAMS, "offerings": ["other/model"]})
    assert params["offerings"] == ["other/model"]
    (p,) = jobs.preview_job(db_session, params)
    assert p.targets == []  # test/model is filtered out; other/model isn't in the catalog
    assert [name for name, _ in p.skipped] == ["other/model"]
    assert jobs.normalize_params({**PARAMS, "offerings": ["test/model", "other/model"]})["offerings"] == []  # all = no filter
    with pytest.raises(jobs.JobParamsError, match="not in priority set"):
        jobs.normalize_params({**PARAMS, "offerings": ["nope/model"]})


def test_a_candidate_from_the_judges_developer_is_skipped_with_a_reason(db_session, setup, monkeypatch):
    """Gemini as a candidate with a Google judge must be skipped, not judged."""
    google = Provider(name="Google", type="developer")
    db_session.add(google)
    db_session.flush()
    host = db_session.execute(select(Provider).where(Provider.name == "OpenRouter")).scalar_one()
    for slug in ("google/cand", "google/judge"):
        m = Model(family=slug, developer_id=google.id, modalities=["text"])
        db_session.add(m)
        db_session.flush()
        db_session.add(Offering(model_id=m.id, provider_id=host.id, provider_model_name=slug, api_features={"output_modalities": ["text"]}))
    db_session.add(TaskProfile(key="rag-qa", version=2, label="r", definition={"system_prompt": "x", "tasks": [
        {"id": "r1", "passage": "p", "question": "q", "gold_answer": "a"}]}))
    db_session.commit()
    monkeypatch.setattr(batch_module, "PRIORITY_SETS", {"t": ["google/cand", "test/model"]})
    monkeypatch.setattr(jobs, "PRIORITY_SETS", {"t": ["google/cand", "test/model"]})
    params = jobs.normalize_params({**PARAMS, "profiles": ["rag-qa"], "judge": "google/judge"})
    (p,) = jobs.preview_job(db_session, params)
    assert "google/cand" not in p.targets and "test/model" in p.targets
    assert any(name == "google/cand" and "same developer as the judge" in reason for name, reason in p.skipped)
