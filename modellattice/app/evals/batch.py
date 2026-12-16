"""Target selection for scripts/run_eval_batch.py: which offerings a
single batch invocation should spend its approved budget on.

The eval runner itself (app/evals/runner.py::run_evaluation) already
does the real work and is already budget-safe per call. The actual gap
is operational - scripts/run_eval.py evaluates exactly one offering at
a time, by hand, so closing real coverage (546 offerings x 5 task
profiles, ~8 genuine data points today) would mean hundreds of manual
invocations. This module is pure selection logic (no model client, no
spending) so it's fully unit-testable: given a task profile, pick the
offerings worth spending the next dollar on.

Two deliberate defaults, not guesses:
- Breadth over depth: only offerings with ZERO task_quality_score
  evidence for the EXACT requested task_profile@version are selected -
  one real data point on a new offering moves the near-zero coverage
  number more than a second data point on an already-evaluated one.
- Cheapest-known-price first: among zero-coverage candidates, order by
  current input-token price ascending (via app/services/cost.py, the
  same price-validity rules as everywhere else in this project - a
  variable/unknown price sorts last, never guessed as $0 or skipped
  outright). This stretches a shared weekly budget across the most
  offerings before it runs out.
"""
import dataclasses
import datetime as dt
import typing
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.evals.priority import PRIORITY_SETS
from app.evals.runner import BudgetExceededError, ModelClientProtocol, RunReport, run_evaluation
from app.evals.stats import MIN_SAMPLES_FOR_S3
from app.models.catalog import Offering, Provider
from app.models.measurement import Measurement
from app.models.types import MeasurementStatus, OfferingLifecycle, SubjectType
from app.services.cost import _is_known_price, get_current_prices
from app.services.variants import is_batch_variant, is_free_variant

_RETIRED_LIFECYCLES = {OfferingLifecycle.DEPRECATED.value, OfferingLifecycle.RETIRED.value}
FRESH_DAYS = 14  # same horizon as the recommender's stale flag


def incapable_reason(offering: Offering, task_profile_key: str) -> str | None:
    """Why this offering can't meaningfully take this profile's tasks, or
    None. A capability gap must never be scored as a wrong answer:
    - every profile needs TEXT output (an audio/image-only model such as a
      music generator was being scored on text tasks);
    - tool-use-agent needs tool calling."""
    features = offering.api_features or {}
    outputs = features.get("output_modalities")
    if outputs and "text" not in outputs:
        return f"produces {'/'.join(outputs)}, not text"
    if task_profile_key == "tool-use-agent" and features.get("tool_calling") is not True:
        return "no tool-calling support"
    return None


@dataclasses.dataclass
class BatchTarget:
    offering: Offering
    known_input_price_per_1m_usd: float | None  # None sorts last - see module docstring


def _already_evaluated_offering_ids(db: Session, task_profile_key: str, task_profile_version: int) -> set[uuid.UUID]:
    profile = f"{task_profile_key}@{task_profile_version}"
    # Only SUPPORTED rows count as coverage: a score withdrawn because it was
    # built from failed provider calls (scripts/withdraw_failed_eval_scores.py)
    # leaves the offering genuinely unevaluated, so it is selected again.
    rows = db.execute(
        select(Measurement).where(
            Measurement.subject_type == SubjectType.OFFERING.value,
            Measurement.attribute_key == "task_quality_score",
            Measurement.status == MeasurementStatus.SUPPORTED.value,
        )
    ).scalars().all()
    return {m.subject_id for m in rows if (m.context or {}).get("task_profile") == profile}


def coverage_count(db: Session, task_profile_key: str, task_profile_version: int) -> int:
    """How many offerings already have real task_quality_score evidence
    for this exact profile@version - the before/after number a batch run
    reports."""
    return len(_already_evaluated_offering_ids(db, task_profile_key, task_profile_version))


def select_targets(
    db: Session, task_profile_key: str, task_profile_version: int, limit: int,
    exclude_offering_id: uuid.UUID | None = None,
) -> list[BatchTarget]:
    """OpenRouter-evaluable, non-deprecated/retired offerings with zero
    task_quality_score evidence for this exact profile@version, cheapest
    known price first. Deliberately excludes every other provider -
    app/evals/model_client.py::build_client_for_offering can't call them
    live yet, and this selector must never pick a target the runner will
    just refuse.

    `exclude_offering_id`: for a judge-scored profile, the batch's judge
    offering - a model can never judge itself (app/evals/runner.py
    enforces this too; excluding it here is defense in depth, so a batch
    slot is never wasted on a selection that would just fail)."""
    evaluated = _already_evaluated_offering_ids(db, task_profile_key, task_profile_version)

    offerings = db.execute(
        select(Offering)
        .join(Provider, Provider.id == Offering.provider_id)
        .where(Provider.name == "OpenRouter", Offering.lifecycle.not_in(_RETIRED_LIFECYCLES))
        .options(selectinload(Offering.provider), selectinload(Offering.model))
    ).scalars().all()

    # ':batch' variants 404 on chat completions (never evaluable); ':free'
    # variants are rate-limited (the free-models-per-day 429s) and are left
    # out of recommendations anyway (app/services/variants.py).
    candidates = [
        o for o in offerings
        if o.id not in evaluated and o.id != exclude_offering_id
        and not is_batch_variant(o) and not is_free_variant(o)
        and incapable_reason(o, task_profile_key) is None
    ]

    targets = []
    for o in candidates:
        prices = get_current_prices(db, o.id)
        input_pp = prices.get("input_token")
        price = input_pp.amount if input_pp is not None and _is_known_price(input_pp) else None
        targets.append(BatchTarget(offering=o, known_input_price_per_1m_usd=price))

    # None (unknown price) sorts last - stretches the shared budget across
    # offerings we can actually estimate cost for first.
    targets.sort(key=lambda t: (t.known_input_price_per_1m_usd is None, t.known_input_price_per_1m_usd or 0.0))
    return targets[:limit]


def _known_input_price(db: Session, o: Offering) -> float | None:
    input_pp = get_current_prices(db, o.id).get("input_token")
    return input_pp.amount if input_pp is not None and _is_known_price(input_pp) else None


def _has_fresh_s3(db: Session, offering_id: uuid.UUID, profile: str) -> bool:
    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=FRESH_DAYS)
    rows = db.execute(
        select(Measurement).where(
            Measurement.subject_id == offering_id,
            Measurement.attribute_key == "task_quality_score",
            Measurement.status == MeasurementStatus.SUPPORTED.value,
        )
    ).scalars().all()
    for m in rows:
        observed = m.observed_at
        if observed is not None and observed.tzinfo is None:
            observed = observed.replace(tzinfo=dt.timezone.utc)
        if (m.context or {}).get("task_profile") == profile and (m.sample_size or 0) >= MIN_SAMPLES_FOR_S3 \
                and observed is not None and observed >= since:
            return True
    return False


@dataclasses.dataclass
class PrioritySelection:
    targets: list[BatchTarget]
    skipped: list[tuple[str, str]]  # (provider_model_name, reason)


def select_priority_targets(
    db: Session, set_name: str, task_profile_key: str, task_profile_version: int,
    exclude_offering_id: uuid.UUID | None = None,
) -> PrioritySelection:
    """The named priority set (app/evals/priority.py), in listed order -
    evaluated even if the offering already has coverage at another
    version. Skipped only when it can't be found or evaluated, can't take
    this profile's tasks, is the judge, or already holds a FRESH S3 score
    at this exact profile@version (no point paying twice)."""
    if set_name not in PRIORITY_SETS:
        raise KeyError(f"unknown priority set {set_name!r}; known: {', '.join(PRIORITY_SETS)}")
    profile = f"{task_profile_key}@{task_profile_version}"
    targets: list[BatchTarget] = []
    skipped: list[tuple[str, str]] = []
    for name in PRIORITY_SETS[set_name]:
        o = db.execute(
            select(Offering).join(Provider, Provider.id == Offering.provider_id)
            .where(Provider.name == "OpenRouter", Offering.provider_model_name == name)
            .options(selectinload(Offering.provider), selectinload(Offering.model))
        ).scalar_one_or_none()
        if o is None:
            skipped.append((name, "not in the catalog as an OpenRouter offering"))
        elif o.lifecycle in _RETIRED_LIFECYCLES:
            skipped.append((name, f"lifecycle {o.lifecycle}"))
        elif o.id == exclude_offering_id:
            skipped.append((name, "is this batch's judge"))
        elif reason := incapable_reason(o, task_profile_key):
            skipped.append((name, reason))
        elif _has_fresh_s3(db, o.id, profile):
            skipped.append((name, f"already has a fresh S3 score on {profile}"))
        else:
            targets.append(BatchTarget(offering=o, known_input_price_per_1m_usd=_known_input_price(db, o)))
    return PrioritySelection(targets=targets, skipped=skipped)


@dataclasses.dataclass
class BatchReport:
    evaluated: list[tuple[str, RunReport]]  # (provider_model_name, RunReport)
    skipped_budget: list[str]  # provider_model_names not attempted - batch or weekly cap reached
    total_spent_usd: float
    coverage_before: int
    coverage_after: int
    cancelled: bool = False


def run_batch(
    db: Session,
    targets: list[BatchTarget],
    task_profile_key: str,
    task_profile_version: int,
    max_total_budget_usd: float,
    client_factory: typing.Callable[[Offering], ModelClientProtocol],
    judge_client: ModelClientProtocol | None = None,
    judge_offering: Offering | None = None,
    repeats: int = 1,
    max_run_budget_usd: float | None = None,
    checkpoint: typing.Callable[[], bool] | None = None,
) -> BatchReport:
    """Calls app/evals/runner.py::run_evaluation once per target, in the
    order already selected by select_targets(), stopping as soon as
    either this batch's own ceiling or the shared weekly budget
    (enforced inside run_evaluation itself) is reached. A
    BudgetExceededError on any one target stops the WHOLE batch (the
    weekly cap is exhausted, not just this offering's slice) rather than
    skipping ahead to a cheaper one - partial results are still real
    evidence, same stance as run_evaluation's own early-stop
    (runner.py: "stop early rather than overspend").

    `judge_client`/`judge_offering`: for a judge-scored profile
    (rag-qa/summarization), the SAME judge is reused for every target in
    the batch - built once by the caller, exactly how scripts/run_eval.py
    already does it for a single call. Judge cost is already folded into
    each RunReport.spent_usd by run_evaluation itself, so no separate
    accounting is needed here. A target equal to the judge offering is
    skipped defensively even if present (select_targets should already
    have excluded it)."""
    coverage_before = coverage_count(db, task_profile_key, task_profile_version)

    evaluated: list[tuple[str, RunReport]] = []
    skipped_budget: list[str] = []
    total_spent = 0.0
    cancelled = False

    for i, t in enumerate(targets):
        if judge_offering is not None and t.offering.id == judge_offering.id:
            continue  # a model can never judge itself - see module docstring
        if total_spent >= max_total_budget_usd:
            skipped_budget.extend(x.offering.provider_model_name for x in targets[i:])
            break

        client = client_factory(t.offering)
        remaining = max_total_budget_usd - total_spent
        run_cap = min(remaining, max_run_budget_usd) if max_run_budget_usd is not None else remaining
        try:
            report = run_evaluation(
                db, t.offering, task_profile_key, task_profile_version, client, max_run_budget_usd=run_cap,
                judge_client=judge_client, judge_offering=judge_offering, repeats=repeats,
                checkpoint=checkpoint,
            )
        except BudgetExceededError:
            skipped_budget.extend(x.offering.provider_model_name for x in targets[i:])
            break

        total_spent += report.spent_usd
        evaluated.append((t.offering.provider_model_name, report))
        if report.cancelled:
            cancelled = True
            break

    coverage_after = coverage_count(db, task_profile_key, task_profile_version)
    return BatchReport(
        evaluated=evaluated, skipped_budget=skipped_budget, total_spent_usd=round(total_spent, 6),
        coverage_before=coverage_before, coverage_after=coverage_after, cancelled=cancelled,
    )
