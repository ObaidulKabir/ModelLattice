"""Evaluation jobs: the one code path that runs a batch of evaluations,
whether from the command line (scripts/run_eval_batch.py), the admin page
(app/api/admin.py queues a row) or the schedule (the scheduler service).

- run_eval_job: given validated params, select targets per profile and run
  them, sharing one total budget. The CLI and the worker both call this, so
  they can't drift apart.
- preview_job: what a job would run and an ESTIMATED cost, spending $0.
- poll_once: the worker loop body, called every minute by the scheduler
  service. Enqueues a due scheduled job, then runs the oldest queued one -
  with a credit check first, progress reporting, and cancellation between
  attempts.
- mark_interrupted: on worker start-up, jobs a redeploy left "running".

The web app never calls run_eval_job or poll_once: a paid, hours-long run
must not live inside a web request.
"""
import dataclasses
import datetime as dt
import logging
import time
import typing
import uuid

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.evals.banks import PROFILE_KINDS, REQUIRED_JUDGES, UnknownTaskBankError, load_bank
from app.evals.batch import BatchTarget, run_batch, select_priority_targets, select_targets
from app.evals.runner import same_developer
from app.evals.priority import PRIORITY_SETS
from app.models.catalog import Offering
from app.models.eval_job import (
    ACTIVE_STATUSES, JOB_CANCELLED, JOB_DONE, JOB_FAILED, JOB_INTERRUPTED, JOB_QUEUED, JOB_RUNNING,
    EvalJob, EvalSchedule,
)
from app.models.evaluation import EvalRun
from app.models.measurement import Measurement
from app.services.cost import _is_known_price, get_current_prices

logger = logging.getLogger("modellattice.evals.jobs")

# What a job runs unless told otherwise. A profile for one language or domain
# is not in here: it has its own model list (app/evals/priority.py).
GENERAL_PROFILES = ["structured-extraction", "code-edit", "tool-use-agent", "rag-qa", "summarization"]
ALL_PROFILES = [*GENERAL_PROFILES, "translation-en-bn"]
JUDGE_PROFILES = {p for p, kind in PROFILE_KINDS.items() if kind == "judge"}
# From a developer none of the Agent OS candidates come from (OpenAI, Google,
# Anthropic) - chosen 2026-12-17. The runner refuses a same-developer judge.
DEFAULT_JUDGE = "qwen/qwen4-max"
DEFAULT_PARAMS = {
    "priority_set": "agent-os", "profiles": GENERAL_PROFILES, "version": 2, "repeats": 3,
    "judge": DEFAULT_JUDGE, "max_run_budget_usd": 10.0, "max_total_budget_usd": 20.0, "limit": 50,
}

ClientFactory = typing.Callable[[Offering], typing.Any]


class JobParamsError(ValueError):
    pass


def normalize_params(raw: dict) -> dict:
    """Validate and fill defaults. Raises JobParamsError with a message fit
    to show an admin."""
    p = {**DEFAULT_PARAMS, **{k: v for k, v in raw.items() if v not in (None, "")}}
    priority = p.get("priority_set")
    if priority in ("", "none", None):
        p["priority_set"] = None
    elif priority not in PRIORITY_SETS:
        raise JobParamsError(f"unknown priority set {priority!r}")
    profiles = p.get("profiles") or []
    if isinstance(profiles, str):
        profiles = [profiles]
    profiles = [x for x in ALL_PROFILES if x in profiles]  # canonical order, unknowns dropped
    if not profiles:
        raise JobParamsError("choose at least one task profile")
    p["profiles"] = profiles
    # Optional: only these members of the priority set (e.g. re-run one model).
    only = p.get("offerings") or []
    if isinstance(only, str):
        only = [only]
    if p["priority_set"]:
        members = PRIORITY_SETS[p["priority_set"]]
        unknown = [o for o in only if o not in members]
        if unknown:
            raise JobParamsError(f"not in priority set {p['priority_set']!r}: {', '.join(unknown)}")
        only = [m for m in members if m in only]
    p["offerings"] = only if len(only) < len(PRIORITY_SETS.get(p["priority_set"] or "", [])) else []
    try:
        p["version"] = int(p["version"])
        p["repeats"] = int(p["repeats"])
        p["limit"] = int(p["limit"])
        p["max_run_budget_usd"] = float(p["max_run_budget_usd"])
        p["max_total_budget_usd"] = float(p["max_total_budget_usd"])
    except (TypeError, ValueError) as e:
        raise JobParamsError(f"invalid number: {e}") from e
    if p["version"] < 1:
        raise JobParamsError("version must be 1 or more")
    if not 1 <= p["repeats"] <= 5:
        raise JobParamsError("repeats must be between 1 and 5")
    if p["max_run_budget_usd"] <= 0 or p["max_total_budget_usd"] <= 0:
        raise JobParamsError("budgets must be positive")
    weekly = get_settings().eval_weekly_budget_usd
    if p["max_total_budget_usd"] > weekly:
        raise JobParamsError(f"total budget can't exceed the weekly cap (${weekly:.2f})")
    if any(x in JUDGE_PROFILES for x in profiles) and not p.get("judge"):
        raise JobParamsError(f"{', '.join(x for x in profiles if x in JUDGE_PROFILES)} need a judge model")
    for x in profiles:
        if x in REQUIRED_JUDGES and p["judge"] != REQUIRED_JUDGES[x]:
            raise JobParamsError(f"{x} may only be judged by {REQUIRED_JUDGES[x]}, the judge that was checked against a person")
    return p


def _offering_by_name(db: Session, name: str) -> Offering | None:
    return db.execute(select(Offering).where(Offering.provider_model_name == name)).scalars().first()


def _targets_for(db: Session, params: dict, profile: str, judge: Offering | None) -> tuple[list[BatchTarget], list[tuple[str, str]]]:
    uses_judge = judge is not None and profile in JUDGE_PROFILES
    exclude = judge.id if uses_judge else None
    if params.get("priority_set"):
        sel = select_priority_targets(db, params["priority_set"], profile, params["version"], exclude_offering_id=exclude)
        targets, skipped = sel.targets, sel.skipped
        only = set(params.get("offerings") or [])
        if only:
            targets = [t for t in targets if t.offering.provider_model_name in only]
            skipped = [s for s in skipped if s[0] in only]
    else:
        targets, skipped = select_targets(db, profile, params["version"], params["limit"], exclude_offering_id=exclude), []
    if uses_judge:
        # A candidate from the judge's own developer is skipped, not judged:
        # runner.run_evaluation would refuse it anyway.
        kept = []
        for t in targets:
            if same_developer(judge, t.offering):
                skipped.append((t.offering.provider_model_name, f"same developer as the judge ({judge.provider_model_name}) - choose a judge from another developer"))
            else:
                kept.append(t)
        targets = kept
    return targets, skipped


# --- preview and cost estimate -------------------------------------------------

_OUTPUT_TOKENS = {"text": 150, "tools": 80, "code": 350, "judge": 150}  # rough completion sizes per call
_JUDGE_OUTPUT_TOKENS = 60
# Bangla takes more tokens than English, and this judge thinks before it
# answers. Rounded up from the pilot's real costs, thinking included:
# (candidate output, judge prompt, judge output) tokens per call.
_PROFILE_TOKENS = {"translation-en-bn": (1400, 1800, 600)}


def _task_chars(task: dict) -> int:
    return sum(len(str(task.get(k, ""))) for k in ("text", "prompt", "passage", "question", "document", "source"))


def _price_pair(db: Session, offering: Offering) -> tuple[float, float] | None:
    prices = get_current_prices(db, offering.id)
    inp, out = prices.get("input_token"), prices.get("output_token")
    if inp is None or out is None or not _is_known_price(inp) or not _is_known_price(out):
        return None
    return inp.amount, out.amount


@dataclasses.dataclass
class ProfilePreview:
    profile: str
    bank_tasks: int | None  # None = bank not loaded
    bank_error: str | None
    targets: list[str]
    skipped: list[tuple[str, str]]
    est_cost_usd: float | None  # None = a target has unknown pricing
    attempts: int


def preview_job(db: Session, params: dict) -> list[ProfilePreview]:
    """What the job would run, per profile, and an ESTIMATED cost. Spends
    nothing. The estimate uses prompt sizes and assumed completion lengths;
    reasoning tokens are not included, so real cost can be higher."""
    judge = _offering_by_name(db, params["judge"]) if params.get("judge") else None
    judge_prices = _price_pair(db, judge) if judge else None
    out = []
    for profile in params["profiles"]:
        try:
            bank = load_bank(db, profile, params["version"])
        except UnknownTaskBankError as e:
            out.append(ProfilePreview(profile, None, str(e), [], [], 0.0, 0))
            continue
        targets, skipped = _targets_for(db, params, profile, judge)
        n_calls = len(bank.TASKS) * params["repeats"]
        prompt_tokens = (len(bank.SYSTEM_PROMPT) + sum(_task_chars(t) for t in bank.TASKS) / len(bank.TASKS)) / 4
        output_tokens, judge_prompt, judge_output = _PROFILE_TOKENS.get(
            profile, (_OUTPUT_TOKENS[bank.kind], prompt_tokens + _OUTPUT_TOKENS["judge"] + 150, _JUDGE_OUTPUT_TOKENS))
        cost: float | None = 0.0
        for t in targets:
            prices = _price_pair(db, t.offering)
            if prices is None:
                cost = None
                break
            per_call = (prompt_tokens * prices[0] + output_tokens * prices[1]) / 1e6
            if bank.kind == "judge":
                if judge_prices is None:
                    cost = None
                    break
                per_call += (judge_prompt * judge_prices[0] + judge_output * judge_prices[1]) / 1e6
            cost += per_call * n_calls
        out.append(ProfilePreview(
            profile, len(bank.TASKS), None, [t.offering.provider_model_name for t in targets], skipped,
            round(cost, 4) if cost is not None else None, n_calls * len(targets),
        ))
    return out


# --- running ---------------------------------------------------------------------


def run_eval_job(
    db: Session, params: dict, client_factory: ClientFactory,
    checkpoint: typing.Callable[[], bool] | None = None, log: typing.Callable[[str], None] = logger.info,
) -> dict:
    """Run every profile in turn with one shared total budget. Returns a
    JSON-able summary. Stops early on cancellation (checkpoint -> False)."""
    judge = None
    if any(p in JUDGE_PROFILES for p in params["profiles"]):
        judge = _offering_by_name(db, params["judge"])
        if judge is None:
            raise JobParamsError(f"judge offering {params['judge']!r} not found")
    judge_client = None
    total_spent = 0.0
    summary: dict = {"profiles": {}, "cancelled": False}

    for profile in params["profiles"]:
        entry = summary["profiles"][profile] = {"evaluated": [], "skipped": [], "skipped_budget": []}
        if total_spent >= params["max_total_budget_usd"]:
            entry["skipped_budget"] = ["(total budget reached before this profile)"]
            continue
        try:
            load_bank(db, profile, params["version"])
        except UnknownTaskBankError as e:
            entry["error"] = str(e)
            log(f"{profile}@{params['version']}: {e}")
            continue
        targets, skipped = _targets_for(db, params, profile, judge)
        entry["skipped"] = [{"offering": n, "reason": r} for n, r in skipped]
        if not targets:
            continue
        uses_judge = profile in JUDGE_PROFILES
        if uses_judge and judge_client is None:
            judge_client = client_factory(judge)
        log(f"{profile}@{params['version']}: running {', '.join(t.offering.provider_model_name for t in targets)}")
        report = run_batch(
            db, targets, profile, params["version"], params["max_total_budget_usd"] - total_spent, client_factory,
            judge_client=judge_client if uses_judge else None, judge_offering=judge if uses_judge else None,
            repeats=params["repeats"], max_run_budget_usd=params["max_run_budget_usd"], checkpoint=checkpoint,
        )
        total_spent += report.total_spent_usd
        for name, r in report.evaluated:
            m = db.get(Measurement, r.measurement_id) if r.measurement_id else None
            entry["evaluated"].append({
                "offering": name, "n": r.n_tasks, "mean": round(r.mean_score, 4),
                "ci": [round(r.ci_low, 4), round(r.ci_high, 4)], "maturity": m.maturity if m else None,
                "by_difficulty": (m.value or {}).get("by_difficulty") if m else None,
                "failed_tasks": r.failed_tasks, "spent_usd": r.spent_usd, "cancelled": r.cancelled,
            })
            log(f"  {name}: n={r.n_tasks} mean={r.mean_score:.3f} spent=${r.spent_usd:.4f}")
        entry["skipped_budget"] = report.skipped_budget
        if report.cancelled:
            summary["cancelled"] = True
            break

    summary["total_spent_usd"] = round(total_spent, 6)
    return summary


def default_client_factory(offering: Offering):
    from app.evals.model_client import build_client_for_offering

    return build_client_for_offering(offering.provider.name, offering.provider_model_name)


# --- credit ----------------------------------------------------------------------


def openrouter_credit() -> dict | None:
    """OpenRouter's own key info (free to call): {"limit_remaining": float|None,
    "usage": float, ...}. None when it can't be read - the caller decides."""
    key = get_settings().openrouter_api_key
    if not key:
        return None
    try:
        resp = httpx.get("https://openrouter.ai/api/v1/auth/key", headers={"Authorization": f"Bearer {key}"}, timeout=15)
        resp.raise_for_status()
        return resp.json().get("data") or {}
    except (httpx.HTTPError, ValueError):
        return None


# --- queue -----------------------------------------------------------------------


def enqueue_job(db: Session, params: dict, trigger: str = "manual", requested_by: str | None = None) -> EvalJob:
    job = EvalJob(trigger=trigger, requested_by=requested_by, params=normalize_params(params), status=JOB_QUEUED)
    db.add(job)
    db.commit()
    return job


def get_schedule(db: Session) -> EvalSchedule:
    sched = db.get(EvalSchedule, 1)
    if sched is None:
        sched = EvalSchedule(id=1, enabled=False, every_days=14.0, params=dict(DEFAULT_PARAMS))
        db.add(sched)
        db.commit()
    return sched


def _aware(t: dt.datetime | None) -> dt.datetime | None:
    return t.replace(tzinfo=dt.timezone.utc) if t is not None and t.tzinfo is None else t


def next_scheduled_run(sched: EvalSchedule, now: dt.datetime | None = None) -> dt.datetime | None:
    """When the schedule next enqueues a job: `now` if it never has."""
    if not sched.enabled:
        return None
    last = _aware(sched.last_enqueued_at)
    return (now or dt.datetime.now(dt.timezone.utc)) if last is None else last + dt.timedelta(days=sched.every_days)


def enqueue_due_schedule(db: Session, now: dt.datetime | None = None) -> EvalJob | None:
    now = now or dt.datetime.now(dt.timezone.utc)
    sched = get_schedule(db)
    if not sched.enabled:
        return None
    due = next_scheduled_run(sched, now)
    if due is not None and due > now:
        return None
    if db.execute(select(EvalJob).where(EvalJob.status.in_(ACTIVE_STATUSES))).scalars().first():
        return None  # never stack a scheduled run on top of an active job
    job = EvalJob(trigger="scheduled", requested_by="schedule", params=normalize_params(sched.params or {}), status=JOB_QUEUED)
    db.add(job)
    sched.last_enqueued_at = now
    db.commit()
    return job


def _spent_by(db: Session, job: EvalJob) -> float:
    """What a job that ended without a summary had spent. A run doesn't
    name its job, so this adds up the runs of the job's own profiles since
    it started. Only one job runs at a time, so it can only be too high,
    if someone ran the same profiles from the command line meanwhile."""
    if job.started_at is None:
        return 0.0
    spent = db.execute(
        select(EvalRun.spent_usd).where(
            EvalRun.started_at >= job.started_at, EvalRun.task_profile_key.in_(job.params["profiles"]),
            EvalRun.task_profile_version == job.params["version"],
        )
    ).scalars()
    return round(sum(s or 0.0 for s in spent), 6)


def mark_interrupted(db: Session) -> int:
    """Jobs left 'running' when the worker restarted. Completed
    offering/profile runs inside them are already committed; re-running
    skips targets that already have a fresh S3 score."""
    rows = db.execute(select(EvalJob).where(EvalJob.status == JOB_RUNNING)).scalars().all()
    for job in rows:
        job.status = JOB_INTERRUPTED
        job.spent_usd = _spent_by(db, job)
        job.finished_at = dt.datetime.now(dt.timezone.utc)
        job.error = "the worker restarted while this job was running (e.g. a redeploy)"
    db.commit()
    return len(rows)


class _Progress:
    """The checkpoint passed to the runner: counts attempts, and every few
    seconds writes progress and reads cancel_requested - in its OWN session,
    so the evaluation's transaction is never touched."""

    def __init__(self, session_factory, job_id, every_s: float = 5.0):
        self.session_factory, self.job_id, self.every_s = session_factory, job_id, every_s
        self.attempts, self.cancelled, self._last = 0, False, 0.0

    def flush(self) -> None:
        s = self.session_factory()
        try:
            job = s.get(EvalJob, self.job_id)
            job.attempts_done = self.attempts
            self.cancelled = bool(job.cancel_requested)
            s.commit()
        finally:
            s.close()
        self._last = time.monotonic()

    def __call__(self) -> bool:
        self.attempts += 1
        if time.monotonic() - self._last >= self.every_s:
            self.flush()
        return not self.cancelled


def _finish(session_factory, job_id, **fields) -> None:
    s = session_factory()
    try:
        job = s.get(EvalJob, job_id)
        for k, v in fields.items():
            setattr(job, k, v)
        job.finished_at = dt.datetime.now(dt.timezone.utc)
        s.commit()
    finally:
        s.close()


def poll_once(
    session_factory=None, client_factory: ClientFactory = default_client_factory,
    credit_fn: typing.Callable[[], dict | None] = openrouter_credit, progress_every_s: float = 5.0,
) -> "uuid.UUID | None":
    """One worker tick. Returns the id of the job it ran, if any."""
    if session_factory is None:
        from app.db import SessionLocal as session_factory
    db = session_factory()
    try:
        enqueue_due_schedule(db)
        if db.execute(select(EvalJob).where(EvalJob.status == JOB_RUNNING)).scalars().first():
            return None  # one job at a time
        job = db.execute(
            select(EvalJob).where(EvalJob.status == JOB_QUEUED).order_by(EvalJob.requested_at)
        ).scalars().first()
        if job is None:
            return None
        job.status, job.started_at = JOB_RUNNING, dt.datetime.now(dt.timezone.utc)
        db.commit()
        job_id, params = job.id, dict(job.params)

        credit = credit_fn()
        remaining = (credit or {}).get("limit_remaining")
        if remaining is not None and remaining < params["max_total_budget_usd"]:
            _finish(session_factory, job_id, status=JOB_FAILED,
                    error=f"insufficient OpenRouter credit: ${remaining:.2f} left, job cap ${params['max_total_budget_usd']:.2f} - nothing was spent")
            return job_id

        try:
            estimate = sum(p.attempts for p in preview_job(db, params))
        except Exception:  # an estimate must never block the run itself
            estimate = None
        _finish_estimate = session_factory()
        try:
            _finish_estimate.get(EvalJob, job_id).attempts_estimate = estimate
            _finish_estimate.commit()
        finally:
            _finish_estimate.close()

        progress = _Progress(session_factory, job_id, every_s=progress_every_s)
        try:
            summary = run_eval_job(db, params, client_factory, checkpoint=progress)
        except Exception as e:  # recorded on the job, never swallowed silently
            logger.exception("eval job %s failed", job_id)
            db.rollback()
            _finish(session_factory, job_id, status=JOB_FAILED, error=f"{type(e).__name__}: {e}", attempts_done=progress.attempts,
                    spent_usd=_spent_by(db, db.get(EvalJob, job_id)))
            return job_id
        _finish(
            session_factory, job_id, status=JOB_CANCELLED if summary.get("cancelled") else JOB_DONE,
            summary=summary, spent_usd=summary.get("total_spent_usd", 0.0), attempts_done=progress.attempts,
        )
        return job_id
    finally:
        db.close()
