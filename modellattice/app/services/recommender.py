"""UMNE v0: hard-constraint filtering, Pareto ranking, policy ordering and
explanation (v0.1 Section 8.2; v0.2 Sections 5.2 and 8.2).

Decision logic, in order, matching v0.1 Section 8.2:
1. Hard eligibility filters first. A candidate failing one is excluded
   outright, never rescued by a high score elsewhere. A limit that can't be
   checked, because there is no evidence, is named on the candidate and
   ranks it below those whose limits were all checked.
2. Discover remaining candidates' quality and cost evidence.
3. Compute the Pareto-efficient frontier over (cost, quality) among
   candidates with both known; candidates with incomplete evidence are kept
   but ranked after the frontier, never silently dropped (v0.1 Section 5.1,
   "unknown is not unsupported").
4. Order the result by the requested policy.
5. Return an explainable recommendation: reasons, evidence, freshness.
"""
import dataclasses
import datetime as dt
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.connection_registry import REGIONAL_SERVICES, connection_for
from app.models.catalog import Offering
from app.models.measurement import Measurement
from app.models.types import MeasurementStatus, OfferingLifecycle, SubjectType
from app.schemas.recommend import Constraints, Workload
from app.services.cost import estimate_cost_per_1k_tasks
from app.services.ranking import (
    COST_KEY,
    DimensionScore,
    DimensionWeight,
    rank_offerings,
    rank_sort_key,
)
from app.services.ranking import latest_measurement as _latest_measurement
from app.services.ranking import numeric_value
from app.services.variants import is_batch_variant, is_free_offering

INELIGIBLE_LIFECYCLES = {OfferingLifecycle.DEPRECATED.value, OfferingLifecycle.RETIRED.value}

# A quality evaluation older than this is flagged stale: model weights,
# routing and prices can all change in that time (docs/reviews/2026-12-16-
# quality-measurement-review.md, fix 5).
STALE_EVAL_DAYS = 14


@dataclasses.dataclass
class QualityFields:
    score: float | None = None
    ci: tuple[float | None, float | None] = (None, None)
    maturity: str | None = None
    sample_size: int | None = None
    eval_age_days: float | None = None
    eval_stale: bool | None = None
    measurement_id: uuid.UUID | None = None


def quality_fields(quality_m: Measurement | None, now: dt.datetime | None = None) -> QualityFields:
    """Everything a response says about one offering's quality, from its
    task_quality_score measurement for the requested profile. Shared by
    recommend and compare so the two never disagree."""
    if quality_m is None or quality_m.status != MeasurementStatus.SUPPORTED.value:
        return QualityFields()
    value = quality_m.value or {}
    ci = value.get("ci") or [None, None]
    out = QualityFields(
        score=value.get("raw"),
        ci=(ci[0] if len(ci) > 0 else None, ci[1] if len(ci) > 1 else None),
        maturity=quality_m.maturity,
        sample_size=quality_m.sample_size,
        measurement_id=quality_m.id,
    )
    if quality_m.observed_at:
        observed = quality_m.observed_at
        if observed.tzinfo is None:
            observed = observed.replace(tzinfo=dt.timezone.utc)
        now = now or dt.datetime.now(dt.timezone.utc)
        out.eval_age_days = round((now - observed).total_seconds() / 86400, 1)
        out.eval_stale = out.eval_age_days > STALE_EVAL_DAYS
    return out


@dataclasses.dataclass
class SameModelEvaluation:
    """The best-evidenced score of the same model on another offering."""

    offering_id: uuid.UUID
    provider_name: str
    quality: QualityFields

    def as_dict(self) -> dict:
        q = self.quality
        return {
            "offering_id": self.offering_id, "provider_name": self.provider_name, "score": q.score,
            "ci_low": q.ci[0], "ci_high": q.ci[1], "maturity": q.maturity, "sample_size": q.sample_size,
            "eval_age_days": q.eval_age_days,
        }


def same_model_evaluations(db: Session, task_profile: str | None) -> dict[uuid.UUID, SameModelEvaluation]:
    """Per model id, its evaluation for this task profile from the offering
    with the most scored tasks. An offering without its own score can point
    to it, instead of looking as if nothing were known about the model."""
    if task_profile is None:
        return {}
    by_offering: dict[uuid.UUID, tuple[Offering, list[Measurement]]] = {}
    for m, offering in db.execute(
        select(Measurement, Offering)
        .join(Offering, Offering.id == Measurement.subject_id)
        .where(Measurement.subject_type == SubjectType.OFFERING.value, Measurement.attribute_key == "task_quality_score")
        .options(selectinload(Offering.provider))
    ):
        by_offering.setdefault(offering.id, (offering, []))[1].append(m)

    best: dict[uuid.UUID, SameModelEvaluation] = {}
    for offering, rows in by_offering.values():
        q = quality_fields(_latest_measurement(rows, "task_quality_score", task_profile))
        if q.score is None:
            continue
        current = best.get(offering.model_id)
        if current is None or (q.sample_size or 0) > (current.quality.sample_size or 0):
            best[offering.model_id] = SameModelEvaluation(offering.id, offering.provider.name, q)
    return best


@dataclasses.dataclass
class Candidate:
    offering: Offering
    provider_name: str
    model_name: str
    cost_per_1k_tasks_usd: float | None
    pricing_age_hours: float | None
    quality_score: float | None
    quality_ci: tuple[float | None, float | None]
    quality_maturity: str | None
    quality_sample_size: int | None
    eval_age_days: float | None
    evidence: list[str]
    why: list[str]
    capability_scores: list[DimensionScore] = dataclasses.field(default_factory=list)
    coverage: float | None = None
    eval_stale: bool | None = None
    is_free_variant: bool = False
    unverified: list[str] = dataclasses.field(default_factory=list)  # limits with no evidence to check them against
    same_model: SameModelEvaluation | None = None  # only when quality_score is None
    connection: dict | None = None


@dataclasses.dataclass
class Exclusion:
    offering: Offering
    provider_name: str
    model_name: str
    reason: str


@dataclasses.dataclass
class RecommendResult:
    candidates: list[Candidate]  # already ordered by policy
    excluded: list[Exclusion]
    fallback_chain: list[uuid.UUID]


def _check_hard_constraints(
    offering: Offering, constraints: Constraints, workload: Workload | None,
    cost_per_1k: float | None, p95_latency_ms: float | None, context_tokens: float | None,
) -> tuple[str | None, list[str]]:
    """Returns (exclusion reason or None, limits that could not be checked).

    Missing evidence is "unknown", not a failure (v0.1 Section 5.1), so it
    doesn't exclude - but the caller must be told, or a limit nothing was
    checked against reads as a limit that was met."""
    features = offering.api_features or {}
    unverified: list[str] = []

    if offering.lifecycle in INELIGIBLE_LIFECYCLES:
        return f"lifecycle: {offering.lifecycle}", []
    if is_batch_variant(offering):
        return "batch-only listing: it accepts batch jobs, not ordinary chat requests", []

    if offering.provider.name.casefold() in {name.casefold() for name in constraints.excluded_providers}:
        return "provider explicitly excluded by request", []

    if constraints.data_residency:
        allowed = set(constraints.data_residency)
        regions = {d.data_residency for d in offering.deployments if d.data_residency}
        if not regions:
            return "residency: no deployment residency information on file", []
        if not (regions & allowed):
            return f"residency: only {sorted(regions)} available, required one of {sorted(allowed)}", []

    if constraints.no_training_on_inputs:
        if features.get("no_training_on_inputs") is not True:
            return "no_training_on_inputs: not confirmed for this offering", []
        service = REGIONAL_SERVICES.get(offering.provider.name)
        if constraints.data_residency and service is not None:
            return (
                f"no_training_on_inputs: confirmed for the {service.general_service}, but not for {service.name}, "
                "which the residency requirement needs"
            ), []

    for feature in constraints.requires:
        if features.get(feature) is None:
            return f"required feature not confirmed for this offering: {feature}", []
        if not features[feature]:
            return f"missing required feature: {feature}", []

    for name, wanted, known in (
        ("input_modalities", constraints.input_modalities, offering.model.modalities),
        ("output_modalities", constraints.output_modalities, features.get("output_modalities")),
    ):
        if not wanted:
            continue
        if not known:
            unverified.append(name)
        elif missing := sorted(set(wanted) - set(known)):
            return f"{name}: no {', '.join(missing)} (has {', '.join(sorted(known))})", []

    task_tokens = workload.avg_input_tokens + workload.avg_output_tokens if workload else 0
    if context_tokens is None:
        if constraints.min_context_tokens is not None:
            unverified.append("min_context_tokens")
    elif constraints.min_context_tokens is not None and context_tokens < constraints.min_context_tokens:
        return f"context window {context_tokens:,.0f} tokens is below the required {constraints.min_context_tokens:,}", []
    elif context_tokens < task_tokens:
        return f"context window {context_tokens:,.0f} tokens can't hold the typical task of {task_tokens:,}", []

    if constraints.max_cost_per_1k_tasks_usd is not None:
        if cost_per_1k is None:
            unverified.append("max_cost_per_1k_tasks_usd")
        elif cost_per_1k > constraints.max_cost_per_1k_tasks_usd:
            return f"cost ${cost_per_1k:.2f} per 1k tasks exceeds ceiling ${constraints.max_cost_per_1k_tasks_usd:.2f}", []

    if constraints.max_p95_latency_ms is not None:
        if p95_latency_ms is None:
            unverified.append("max_p95_latency_ms")
        elif p95_latency_ms > constraints.max_p95_latency_ms:
            return f"p95 latency {p95_latency_ms:.0f} ms exceeds ceiling {constraints.max_p95_latency_ms} ms", []

    return None, unverified


def _residency_note(offering: Offering, regions: list[str]) -> str:
    """What a residency match does and doesn't establish."""
    note = f"residency: listed in {', '.join(regions) or 'a matching region'}; this shows where it can run, not a contractual guarantee"
    service = REGIONAL_SERVICES.get(offering.provider.name)
    if service is None:
        return note + ". No regional address on file, so no connection is given"
    return note + f". `connection` is {service.name}; the price is the {service.general_service}'s and may differ"


def _pareto_rank(known: list[Candidate]) -> list[Candidate]:
    """Among candidates with both cost and quality known, return those on
    the Pareto-efficient frontier first (lower cost is better, higher
    quality is better), followed by the dominated remainder. Order within
    each group is stable but arbitrary; the caller re-sorts by policy."""

    def dominates(a: Candidate, b: Candidate) -> bool:
        cost_ok = a.cost_per_1k_tasks_usd <= b.cost_per_1k_tasks_usd
        qual_ok = a.quality_score >= b.quality_score
        strictly_better = (
            a.cost_per_1k_tasks_usd < b.cost_per_1k_tasks_usd or a.quality_score > b.quality_score
        )
        return cost_ok and qual_ok and strictly_better

    frontier, dominated = [], []
    for cand in known:
        if any(dominates(other, cand) for other in known if other is not cand):
            dominated.append(cand)
        else:
            frontier.append(cand)
            cand.why.append("Pareto-optimal on cost and quality for this task profile")
    return frontier + dominated


def _checked_first(ordered: list[Candidate]) -> list[Candidate]:
    """Keeps the policy's order, but a candidate whose hard limits were all
    checked comes before one that only might meet them."""
    return sorted(ordered, key=lambda c: len(c.unverified))


def _policy_sort_key(policy: str):
    big = float("inf")

    if policy == "cost_first":
        return lambda c: (c.cost_per_1k_tasks_usd if c.cost_per_1k_tasks_usd is not None else big,)
    if policy == "quality_first":
        return lambda c: (-(c.quality_score if c.quality_score is not None else -1),)

    # balanced: normalized weighted score, computed by the caller and stored
    # temporarily on the candidate's `why`-adjacent sort key via closure.
    return None  # handled specially in build_recommendation


@dataclasses.dataclass
class Screened:
    """An offering that passed every hard constraint, with the facts the
    check used."""

    offering: Offering
    provider_name: str
    model_name: str
    cost_per_1k: float | None
    pricing_age_hours: float | None
    measurements: list[Measurement]  # every offering-level row on file, all attributes
    p95_latency_ms: float | None
    context_tokens: float | None
    unverified: list[str]
    free: bool


def screen_offerings(
    db: Session,
    constraints: Constraints,
    workload: Workload | None,
    include_free_variants: bool = False,
    exclude_offering_ids: set[uuid.UUID] | None = None,
    task_profile: str | None = None,
) -> tuple[list[Screened], list[Exclusion]]:
    """The hard-constraint step shared by /v1/recommend and /v1/select, so
    both refuse and flag exactly the same things."""
    exclude_offering_ids = exclude_offering_ids or set()
    assumed = workload or Workload()
    tokens = (assumed.avg_input_tokens, assumed.avg_output_tokens)

    offerings = (
        db.execute(
            select(Offering).options(
                selectinload(Offering.deployments),
                selectinload(Offering.model),
                selectinload(Offering.provider),
            )
        )
        .scalars()
        .all()
    )
    measurements_by_offering: dict[uuid.UUID, list[Measurement]] = {}
    for m in db.execute(select(Measurement).where(Measurement.subject_type == SubjectType.OFFERING.value)).scalars():
        measurements_by_offering.setdefault(m.subject_id, []).append(m)

    screened: list[Screened] = []
    excluded: list[Exclusion] = []
    for offering in offerings:
        if offering.id in exclude_offering_ids:
            continue
        provider_name = offering.provider.name
        model_name = offering.model.canonical_name
        cost_per_1k, pricing_age_hours = estimate_cost_per_1k_tasks(db, offering.id, *tokens)

        o_measurements = measurements_by_offering.get(offering.id, [])
        p95_latency_ms = numeric_value(_latest_measurement(o_measurements, "p95_latency_ms", task_profile))
        context_m = _latest_measurement(o_measurements, "max_context_tokens", None)
        context_tokens = numeric_value(context_m) if context_m else (offering.limits or {}).get("max_context_tokens")

        reason, unverified = _check_hard_constraints(
            offering, constraints, workload, cost_per_1k, p95_latency_ms, context_tokens
        )
        free = is_free_offering(offering, cost_per_1k)
        if reason is None and not include_free_variants and free:
            reason = "free variant: priced at $0 (usually rate-limited), which skews cost ranking (set include_free_variants=true to include)"
        if reason:
            excluded.append(Exclusion(offering=offering, provider_name=provider_name, model_name=model_name, reason=reason))
            continue
        screened.append(Screened(
            offering, provider_name, model_name, cost_per_1k, pricing_age_hours, o_measurements,
            p95_latency_ms, context_tokens, unverified, free,
        ))
    return screened, excluded


def build_recommendation(
    db: Session,
    task_profile: str,
    policy: str,
    constraints: Constraints,
    exclude_offering_ids: set[uuid.UUID] | None = None,
    dimensions: list[DimensionWeight] | None = None,
    mode: str = "relative",
    include_free_variants: bool = False,
    workload: Workload | None = None,
) -> RecommendResult:
    assumed = workload or Workload()
    tokens = (assumed.avg_input_tokens, assumed.avg_output_tokens)
    evaluated_models = same_model_evaluations(db, task_profile)
    screened, excluded = screen_offerings(
        db, constraints, workload, include_free_variants, exclude_offering_ids, task_profile,
    )
    candidates: list[Candidate] = []

    for s in screened:
        offering, provider_name, model_name = s.offering, s.provider_name, s.model_name
        cost_per_1k, pricing_age_hours, unverified, free = s.cost_per_1k, s.pricing_age_hours, s.unverified, s.free
        o_measurements = s.measurements

        q = quality_fields(_latest_measurement(o_measurements, "task_quality_score", task_profile))
        evidence: list[str] = []
        if unverified:
            why = [f"NOT checked, no evidence on file: {', '.join(unverified)}", "meets every other hard constraint in this request"]
        else:
            why = ["meets all hard constraints in this request"]

        regions = None
        if constraints.data_residency:
            regions = sorted({d.region for d in offering.deployments if d.region and d.data_residency in constraints.data_residency})
            why.append(_residency_note(offering, regions))

        same_model = evaluated_models.get(offering.model_id) if q.score is None else None
        if q.measurement_id is not None:
            evidence.append(f"measurement:{q.measurement_id}")
            if q.maturity != "S3":
                why.append(
                    f"quality from a small sample ({q.sample_size} tasks, maturity {q.maturity}); "
                    "read the interval, not the point score"
                )
            if q.eval_stale:
                why.append(f"quality evaluation is {q.eval_age_days} days old (stale: older than {STALE_EVAL_DAYS} days)")
        else:
            why.append("no platform evaluation on file yet for this task profile (quality: not evaluated)")
        if same_model is not None:
            why.append(
                f"the same model scored {same_model.quality.score:.2f} on {same_model.quality.sample_size} tasks "
                f"through {same_model.provider_name}; not used in this ranking"
            )

        if cost_per_1k is not None:
            evidence.append(f"pricing:{offering.id}")
        else:
            why.append("pricing data incomplete (cost: unknown)")

        candidates.append(
            Candidate(
                offering=offering,
                provider_name=provider_name,
                model_name=model_name,
                cost_per_1k_tasks_usd=cost_per_1k,
                pricing_age_hours=pricing_age_hours,
                quality_score=q.score,
                quality_ci=q.ci,
                quality_maturity=q.maturity,
                quality_sample_size=q.sample_size,
                eval_age_days=q.eval_age_days,
                eval_stale=q.eval_stale,
                is_free_variant=free,
                evidence=evidence,
                why=why,
                unverified=unverified,
                same_model=same_model,
                connection=connection_for(provider_name, offering.provider_model_name, regions),
            )
        )

    if policy == "capability_weighted":
        # Ranks EVERY post-constraint candidate over only the dimensions the
        # caller asked for. Deliberately not gated on cost+quality both being
        # known (the Pareto/balanced path below is): quality needs platform
        # evaluations that most of the catalog doesn't have, and this policy
        # exists to rank by the capability data that does exist.
        weights = list(dimensions or [])
        precomputed = {COST_KEY: {c.offering.id: c.cost_per_1k_tasks_usd for c in candidates}}
        ranked = rank_offerings(
            db, [c.offering for c in candidates], weights, mode, task_profile=task_profile,
            precomputed_values=precomputed, tokens=tokens,
        )
        ordered = _checked_first(sorted(candidates, key=lambda c: rank_sort_key(ranked[c.offering.id])))
        for c in ordered:
            r = ranked[c.offering.id]
            c.capability_scores = r.dimension_scores
            c.coverage = r.coverage
            if r.composite_score is None:
                c.why.append("capability score unknown: none of the requested dimensions have evidence on file")
            else:
                c.why.append(
                    f"capability_weighted ({mode}): composite {r.composite_score:.2f} over "
                    f"{len(weights)} requested dimension(s), {r.coverage:.0%} with evidence"
                )
            c.why.append(f"policy: {policy}")
        return RecommendResult(
            candidates=ordered, excluded=excluded, fallback_chain=[c.offering.id for c in ordered[1:3]]
        )

    known = [c for c in candidates if c.cost_per_1k_tasks_usd is not None and c.quality_score is not None]
    unknown = [c for c in candidates if c not in known]
    ranked_known = _pareto_rank(known)

    if policy == "balanced" and ranked_known:
        costs = [c.cost_per_1k_tasks_usd for c in ranked_known]
        quals = [c.quality_score for c in ranked_known]
        cmin, cmax = min(costs), max(costs)
        qmin, qmax = min(quals), max(quals)

        def balanced_score(c: Candidate) -> float:
            norm_cost = 0.0 if cmax == cmin else (c.cost_per_1k_tasks_usd - cmin) / (cmax - cmin)
            norm_qual = 1.0 if qmax == qmin else (c.quality_score - qmin) / (qmax - qmin)
            return 0.5 * (1 - norm_cost) + 0.5 * norm_qual

        ranked_known = sorted(ranked_known, key=balanced_score, reverse=True)
    elif policy == "cost_first":
        ranked_known = sorted(ranked_known, key=lambda c: c.cost_per_1k_tasks_usd)
    elif policy == "quality_first":
        ranked_known = sorted(ranked_known, key=lambda c: c.quality_score, reverse=True)

    ordered = _checked_first(ranked_known + unknown)

    for c in ordered:
        c.why.append(f"policy: {policy}")

    fallback_chain = [c.offering.id for c in ordered[1:3]]

    return RecommendResult(candidates=ordered, excluded=excluded, fallback_chain=fallback_chain)


def evaluate_offerings(
    db: Session, offering_ids: list[uuid.UUID], task_profile: str | None
) -> list[Candidate]:
    """Describe specific offerings (cost + quality evidence) with no hard
    constraint filtering. Used by GET /v1/compare and GET /v1/alternatives,
    where the caller already knows which offerings it wants described."""
    offerings = (
        db.execute(
            select(Offering)
            .where(Offering.id.in_(offering_ids))
            .options(selectinload(Offering.model), selectinload(Offering.provider))
        )
        .scalars()
        .all()
    )
    measurements = (
        db.execute(
            select(Measurement).where(
                Measurement.subject_type == SubjectType.OFFERING.value,
                Measurement.subject_id.in_(offering_ids),
            )
        )
        .scalars()
        .all()
    )
    by_offering: dict[uuid.UUID, list[Measurement]] = {}
    for m in measurements:
        by_offering.setdefault(m.subject_id, []).append(m)

    evaluated_models = same_model_evaluations(db, task_profile)
    out = []
    for offering in offerings:
        cost_per_1k, pricing_age_hours = estimate_cost_per_1k_tasks(db, offering.id)
        o_measurements = by_offering.get(offering.id, [])
        q = quality_fields(_latest_measurement(o_measurements, "task_quality_score", task_profile))
        evidence: list[str] = []
        if q.measurement_id is not None:
            evidence.append(f"measurement:{q.measurement_id}")
        if cost_per_1k is not None:
            evidence.append(f"pricing:{offering.id}")

        out.append(
            Candidate(
                offering=offering,
                provider_name=offering.provider.name,
                model_name=offering.model.canonical_name,
                cost_per_1k_tasks_usd=cost_per_1k,
                pricing_age_hours=pricing_age_hours,
                quality_score=q.score,
                quality_ci=q.ci,
                quality_maturity=q.maturity,
                quality_sample_size=q.sample_size,
                eval_age_days=q.eval_age_days,
                eval_stale=q.eval_stale,
                is_free_variant=is_free_offering(offering, cost_per_1k),
                evidence=evidence,
                why=[],
                same_model=evaluated_models.get(offering.model_id) if q.score is None else None,
                connection=connection_for(offering.provider.name, offering.provider_model_name),
            )
        )
    return out
