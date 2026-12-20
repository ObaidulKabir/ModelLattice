"""The evaluation runner itself (v0.2 Section 12, weeks 5-6). Ties
together a task bank, a scorer, one or two real model clients, and the
database: writes EvalRun/EvalResult rows for every task actually
executed, then a single aggregate `task_quality_score` Measurement with
a confidence interval - never a fabricated score for a model that was
never actually called.

Six task profiles, four scoring kinds:
- "text": structured-extraction - deterministic JSON/F1 scoring.
- "code": code-edit - a real pytest subprocess run.
- "tools": tool-use-agent - deterministic check of the actual function
  call emitted, no judge needed.
- "judge": rag-qa, summarization, translation-en-bn - a SEPARATE judge model (never the
  candidate itself) rates the candidate's completion against a rubric
  (v0.2 Section 9: "judge models come from a different provider than
  the candidate where possible").
"""
import dataclasses
import datetime as dt
import typing
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.evals import scorers
from app.evals.model_client import CompletionResult
from app.evals.banks import PROFILE_KINDS, REQUIRED_JUDGES, Bank, UnknownTaskBankError, load_bank
from app.evals.stats import MIN_SAMPLES_FOR_S3, confidence_interval, maturity_for, wilson_interval
from app.models.catalog import Offering
from app.models.evaluation import EvalResult, EvalRun
from app.models.measurement import EvidenceSource, Measurement
from app.models.types import EvidenceType, MeasurementStatus, SubjectType
from app.services.cost import _is_known_price, get_current_prices

# Where a provider call fails (HTTP 402/404/429, timeout, transport error)
# the task is recorded but NOT scored: a call that never reached the model
# says nothing about the model's quality, and v0.1 Section 5.1 / v0.2
# Section 7 forbid turning missing evidence into a zero. A model that was
# reached and answered badly (invalid JSON, failing tests, wrong tool)
# still scores 0 - that IS evidence about the model.
_ = MIN_SAMPLES_FOR_S3  # re-exported for callers that imported it from here


class BudgetExceededError(RuntimeError):
    pass


# Same exception, kept under its original name for existing callers
# (scripts/run_eval.py).
UnknownTaskProfileError = UnknownTaskBankError


class JudgeRequiredError(RuntimeError):
    pass


class ModelClientProtocol(typing.Protocol):
    def complete(self, system: str, user: str, max_tokens: int = 1024) -> CompletionResult: ...
    def complete_with_tools(self, system: str, user: str, tools: list[dict], max_tokens: int = 512) -> CompletionResult: ...


_PROFILES = PROFILE_KINDS  # profile key -> scoring kind (see app/evals/banks.py)


def get_weekly_spent(db: Session) -> float:
    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=7)
    runs = db.execute(select(EvalRun).where(EvalRun.started_at >= since)).scalars().all()
    return sum(r.spent_usd or 0.0 for r in runs)


def check_budget(db: Session, planned_max_usd: float) -> None:
    settings = get_settings()
    spent = get_weekly_spent(db)
    if spent + planned_max_usd > settings.eval_weekly_budget_usd:
        raise BudgetExceededError(
            f"weekly eval budget would be exceeded: already spent ${spent:.2f} of "
            f"${settings.eval_weekly_budget_usd:.2f}, this run could cost up to ${planned_max_usd:.2f}"
        )


def _estimate_call_cost(offering: Offering, db: Session, prompt_tokens: int | None, completion_tokens: int | None) -> float | None:
    prices = get_current_prices(db, offering.id)
    inp = prices.get("input_token")
    out = prices.get("output_token")
    if inp is None or out is None or prompt_tokens is None or completion_tokens is None:
        return None
    # A variable-priced offering (e.g. an auto-router) has no real amount to
    # cost a call against - this feeds the real-money budget cap below, so
    # never silently treat a missing/sentinel price as $0 or crash on it.
    if not _is_known_price(inp) or not _is_known_price(out):
        return None
    return (prompt_tokens / 1_000_000) * inp.amount + (completion_tokens / 1_000_000) * out.amount


@dataclasses.dataclass
class RunReport:
    eval_run_id: uuid.UUID
    task_profile: str
    offering_id: uuid.UUID
    n_tasks: int
    mean_score: float
    ci_low: float
    ci_high: float
    pass_rate: float
    spent_usd: float
    measurement_id: uuid.UUID | None
    # Tasks that produced no score because a provider call failed (HTTP
    # error, timeout, out of credits) or the judge failed - recorded as
    # EvalResult rows with score=None, never averaged in as zeros.
    failed_tasks: int = 0
    # Stopped by a checkpoint (e.g. an admin cancelled the job). A cancelled
    # run publishes no measurement - see run_evaluation.
    cancelled: bool = False


def _score_one_task(
    task_profile_key: str, bank, task: dict, completion: CompletionResult,
) -> scorers.ScoreResult:
    if task_profile_key == "structured-extraction":
        return scorers.score_structured_extraction(completion.text, bank.SCHEMA, task["gold"])
    if task_profile_key == "code-edit":
        return scorers.score_code_edit(completion.text, task["test_code"])
    if task_profile_key == "tool-use-agent":
        return scorers.score_tool_use(completion.tool_calls, task["expected_tool"], task["expected_args"])
    raise UnknownTaskProfileError(f"{task_profile_key!r} has no non-judge scorer")


def same_developer(a: Offering, b: Offering) -> bool:
    """True when two offerings' models come from the same developer (e.g.
    two Google models), whoever hosts them. Unknown developer -> False."""
    da = a.model.developer_id if a.model is not None else None
    db_ = b.model.developer_id if b.model is not None else None
    return da is not None and da == db_


def _is_truncated(completion: CompletionResult, kind: str) -> bool:
    """A completion cut off at max_tokens with nothing usable in it - the
    usual sign of a reasoning model spending its whole budget thinking.
    Not evidence the model can't do the task, so not scored."""
    if completion.finish_reason != "length":
        return False
    if kind == "tools":
        return not completion.tool_calls
    return not (completion.text or "").strip()


@dataclasses.dataclass
class _Attempt:
    """One call for one task: either a score, or a failure that is
    recorded but never scored (infrastructure, judge or truncation)."""

    result: scorers.ScoreResult | None
    failure: str | None  # "infrastructure" | "judge" | "truncated"
    raw: dict
    cost: float
    latency_ms: int | None


def _attempt(
    bank: Bank, task: dict, client, judge_client, judge_offering, offering, db: Session,
) -> _Attempt:
    kind = bank.kind
    if kind == "tools":
        completion = client.complete_with_tools(
            system=bank.SYSTEM_PROMPT, user=task["prompt"], tools=bank.TOOLS, max_tokens=bank.max_tokens,
        )
    else:
        user_text = task.get("prompt") or task.get("text")
        if bank.key == "rag-qa":
            user_text = f"Passage:\n{task['passage']}\n\nQuestion: {task['question']}"
        elif bank.key == "summarization":
            user_text = f"Document:\n{task['document']}\n\n(Limit: {task['max_words']} words.)"
        elif bank.key == "translation-en-bn":
            user_text = task["source"]
        completion = client.complete(system=bank.SYSTEM_PROMPT, user=user_text, max_tokens=bank.max_tokens, **bank.call_options)

    # Costed before the error check: a failed call that reports its tokens was billed.
    cost = _estimate_call_cost(offering, db, completion.prompt_tokens, completion.completion_tokens) or 0.0
    if completion.error:
        return _Attempt(None, "infrastructure", {"error": completion.error, "infrastructure_failure": True}, cost, completion.latency_ms)

    if _is_truncated(completion, kind):
        return _Attempt(
            None, "truncated",
            {"error": f"truncated at max_tokens={bank.max_tokens} with no usable output", "truncated": True,
             "completion_tokens": completion.completion_tokens},
            cost, completion.latency_ms,
        )

    if kind != "judge":
        return _Attempt(_score_one_task(bank.key, bank, task, completion), None, {}, cost, completion.latency_ms)

    judge_completion = judge_client.complete(
        system=scorers.JUDGE_SYSTEM_PROMPT, user=bank.build_judge_prompt(task, completion.text), **bank.judge_options,
    )
    cost += _estimate_call_cost(judge_offering, db, judge_completion.prompt_tokens, judge_completion.completion_tokens) or 0.0
    if judge_completion.error:
        failure_msg = f"judge_error: {judge_completion.error}"
    else:
        result = scorers.score_via_judge(judge_completion.text)
        if result.detail.get("error") != "invalid_judge_response":
            result.detail["candidate_answer"] = completion.text[:500]
            result.detail["same_developer_as_candidate"] = same_developer(judge_offering, offering)
            return _Attempt(result, None, {}, cost, completion.latency_ms)
        failure_msg = "invalid_judge_response"
        if judge_completion.finish_reason == "length":
            failure_msg = "judge_truncated: the judge reached its token limit before giving a score"
    # The judge failed, not the candidate - the answer was never graded.
    return _Attempt(
        None, "judge", {"error": failure_msg, "judge_failure": True, "candidate_answer": completion.text[:500]},
        cost, completion.latency_ms,
    )


def run_evaluation(
    db: Session,
    offering: Offering,
    task_profile_key: str,
    task_profile_version: int,
    client: ModelClientProtocol,
    judge_client: ModelClientProtocol | None = None,
    judge_offering: Offering | None = None,
    max_run_budget_usd: float | None = None,
    repeats: int = 1,
    checkpoint: typing.Callable[[], bool] | None = None,
) -> RunReport:
    """Runs every task in the bank `repeats` times. A task's score is the
    mean of its scored attempts and it passes on a majority of them; the
    published interval's n is the number of TASKS scored, never attempts -
    repeats measure stability, they are not independent samples.

    `checkpoint`, if given, is called after every attempt (progress
    reporting, cancellation); returning False stops the run. A stopped run
    keeps its EvalRun/EvalResult rows but publishes NO measurement: a
    partial result would otherwise become the offering's "latest" score
    and could replace a complete, larger-sample one.

    Each attempt and the run's spend so far are committed as soon as the
    attempt ends. If the process dies or an attempt raises, the money
    already spent stays on record and counts against the weekly cap; only
    the call in progress is lost. Such a run has no `finished_at` and, like
    a stopped one, no measurement."""
    bank = load_bank(db, task_profile_key, task_profile_version)
    kind = bank.kind
    repeats = max(1, int(repeats))

    if kind == "judge" and (judge_client is None or judge_offering is None):
        raise JudgeRequiredError(
            f"{task_profile_key!r} is judge-scored and requires a separate judge_client + judge_offering "
            "(never the candidate itself - v0.2 Section 9)"
        )
    if judge_offering is not None and judge_offering.id == offering.id:
        raise JudgeRequiredError("a model cannot judge itself - judge_offering must differ from the candidate offering")
    if judge_offering is not None and same_developer(judge_offering, offering):
        # v0.2 Section 9 and the 2026-12-16 review: a judge from the candidate's
        # own developer may favour its house style. Comparing the HOST
        # (OpenRouter for both) caught nothing - compare the developer.
        raise JudgeRequiredError(
            f"judge {judge_offering.provider_model_name!r} comes from the same developer as the candidate "
            f"{offering.provider_model_name!r} - use a judge from a different developer"
        )

    required_judge = REQUIRED_JUDGES.get(task_profile_key)
    if required_judge and judge_offering.provider_model_name != required_judge:
        raise JudgeRequiredError(
            f"{task_profile_key!r} may only be judged by {required_judge!r}, the judge that was checked against a person"
        )

    settings = get_settings()
    max_run_budget_usd = max_run_budget_usd if max_run_budget_usd is not None else settings.eval_max_run_budget_usd
    check_budget(db, max_run_budget_usd)

    now = dt.datetime.now(dt.timezone.utc)
    run = EvalRun(
        task_profile_key=task_profile_key, task_profile_version=task_profile_version, offering_id=offering.id,
        judge=judge_offering.provider_model_name if judge_offering else None,
        budget_usd=max_run_budget_usd, started_at=now,
    )
    db.add(run)
    db.flush()

    scores: list[float] = []  # one per task with at least one scored attempt
    passes = 0
    consistent = 0
    by_difficulty: dict[str, list[tuple[float, bool]]] = {}  # tier -> (task score, task passed)
    failed_tasks = 0  # tasks with no scored attempt at all
    failed_calls = 0  # unscored attempts (infrastructure / judge / truncated)
    total_spent = 0.0
    over_budget = False
    cancelled = False

    for task in bank.TASKS:
        attempt_scores: list[float] = []
        attempt_passes: list[bool] = []
        for rep in range(repeats):
            a = _attempt(bank, task, client, judge_client, judge_offering, offering, db)
            total_spent += a.cost
            if a.failure:
                failed_calls += 1
                db.add(EvalResult(
                    eval_run_id=run.id, task_id=task["id"], score=None, passed=None, cost_usd=round(a.cost, 6),
                    latency_ms=a.latency_ms, raw={**a.raw, "repeat": rep},
                ))
            else:
                attempt_scores.append(a.result.score)
                attempt_passes.append(bool(a.result.passed))
                db.add(EvalResult(
                    eval_run_id=run.id, task_id=task["id"], score=a.result.score, passed=a.result.passed,
                    cost_usd=round(a.cost, 6), latency_ms=a.latency_ms, raw={**a.result.detail, "repeat": rep},
                ))
            run.spent_usd = round(total_spent, 6)
            db.commit()
            if checkpoint is not None and checkpoint() is False:
                cancelled = True
                break
            if total_spent > max_run_budget_usd:
                over_budget = True  # stop early rather than overspend; partial results are still real evidence
                break

        if attempt_scores:
            task_score = sum(attempt_scores) / len(attempt_scores)
            task_passed = sum(attempt_passes) > len(attempt_passes) / 2
            scores.append(task_score)
            passes += int(task_passed)
            consistent += int(len(set(attempt_passes)) == 1)
            if task.get("difficulty"):
                by_difficulty.setdefault(task["difficulty"], []).append((task_score, task_passed))
        else:
            failed_tasks += 1
        if over_budget or cancelled:
            break

    run.finished_at = dt.datetime.now(dt.timezone.utc)
    run.spent_usd = round(total_spent, 6)
    db.flush()

    interval = confidence_interval(scores)
    measurement_id = None
    # n == 0 (every call failed) publishes NO measurement: the offering stays
    # "not evaluated", exactly as if the run had never happened, and the
    # EvalResult rows above remain the record of what failed and why.
    if interval.n > 0 and not cancelled:
        evidence = EvidenceSource(
            type=EvidenceType.PLATFORM_EVAL.value,
            uri=f"eval_run:{run.id}",
            method=f"ModelLattice evaluation runner: {task_profile_key}@{task_profile_version}"
            f" (bank {bank.content_hash}, repeats {repeats})"
            + (f" (judge: {judge_offering.provider_model_name})" if judge_offering else ""),
            collected_at=now,
        )
        db.add(evidence)
        db.flush()

        measurement = Measurement(
            subject_type=SubjectType.OFFERING.value, subject_id=offering.id, attribute_key="task_quality_score",
            value=_quality_value(
                interval, passes, failed_calls, repeats=repeats,
                consistency=(consistent / interval.n) if repeats > 1 else None,
                by_difficulty=by_difficulty,
            ),
            status=MeasurementStatus.SUPPORTED.value,
            context={"task_profile": f"{task_profile_key}@{task_profile_version}"},
            evidence_id=evidence.id, confidence=min(1.0, interval.n / MIN_SAMPLES_FOR_S3), sample_size=interval.n,
            maturity=maturity_for(interval.n), observed_at=now,
        )
        db.add(measurement)
        db.flush()
        measurement_id = measurement.id

    db.commit()

    return RunReport(
        eval_run_id=run.id, task_profile=f"{task_profile_key}@{task_profile_version}", offering_id=offering.id,
        n_tasks=interval.n, mean_score=interval.mean, ci_low=interval.lo, ci_high=interval.hi,
        pass_rate=(passes / interval.n) if interval.n else 0.0, spent_usd=run.spent_usd, measurement_id=measurement_id,
        failed_tasks=failed_tasks, cancelled=cancelled,
    )


def _quality_value(
    interval, passes: int, failed_calls: int, repeats: int = 1, consistency: float | None = None,
    by_difficulty: dict[str, list[tuple[float, bool]]] | None = None,
) -> dict:
    """The published task_quality_score value. `raw`/`ci` keep their
    existing meaning (mean score, interval on it) so every reader stays
    compatible; `n` (distinct tasks scored), the pass rate with its own
    Wilson interval, unscored attempts, repeats and - with repeats - the
    share of tasks whose attempts agreed are added so a consumer can see
    how much evidence stands behind the number."""
    pass_lo, pass_hi = wilson_interval(passes / interval.n, interval.n)
    value = {
        "raw": round(interval.mean, 4),
        "ci": [round(interval.lo, 4), round(interval.hi, 4)],
        "ci_method": "wilson",
        "n": interval.n,
        "pass_rate": round(passes / interval.n, 4),
        "pass_ci": [round(pass_lo, 4), round(pass_hi, 4)],
        "failed_calls": failed_calls,
    }
    if repeats > 1:
        value["repeats"] = repeats
        value["consistency"] = round(consistency, 4) if consistency is not None else None
    if by_difficulty:
        # Per tier, so a reader can see WHERE a model loses points: two
        # models can tie on the headline score and differ on hard tasks.
        value["by_difficulty"] = {
            tier: {
                "n": len(rows),
                "mean": round(sum(sc for sc, _ in rows) / len(rows), 4),
                "pass_rate": round(sum(1 for _, ok in rows if ok) / len(rows), 4),
                "pass_ci": [round(x, 4) for x in wilson_interval(sum(1 for _, ok in rows if ok) / len(rows), len(rows))],
            }
            for tier, rows in sorted(by_difficulty.items())
        }
    return value
