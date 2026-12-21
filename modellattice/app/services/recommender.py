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
import collections
import dataclasses
import datetime as dt
import math
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.connection_registry import (
    OWN_API_HOST_ON_OPENROUTER,
    REGIONAL_SERVICES,
    connection_for,
)
from app.models.catalog import Deployment, Offering
from app.models.measurement import Measurement
from app.models.types import (
    MeasurementStatus,
    OfferingLifecycle,
    PriceType,
    SubjectType,
)
from app.schemas.recommend import Constraints, Workload
from app.services.cost import (
    CostEstimate,
    PriceBook,
    cost_from_prices,
    endpoint_price_books,
    estimate_task_cost,
    get_current_prices,
    per_request_tokens,
    price_book,
    uncosted_modalities,
)
from app.services.ranking import (
    COST_KEY,
    DimensionScore,
    DimensionWeight,
    numeric_value,
    rank_offerings,
    rank_sort_key,
)
from app.services.ranking import latest_measurement as _latest_measurement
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
    evidence_id: uuid.UUID | None = None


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
        evidence_id=quality_m.evidence_id,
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
    """The best-evidenced score of the same model on another offering.
    Quality belongs to the model, so an offering that wasn't evaluated
    itself is ranked on this, and says where it was measured."""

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
    same_model: SameModelEvaluation | None = None  # set when the quality comes from another offering of the model
    connection: dict | None = None
    quality_scope: str | None = None  # "this_offering" | "same_model" | None (not evaluated)
    endpoints: list["EndpointOption"] = dataclasses.field(default_factory=list)
    pricing_evidence_id: uuid.UUID | None = None
    quality_evidence_id: uuid.UUID | None = None
    p95_latency_ms: float | None = None
    latency_evidence_id: uuid.UUID | None = None
    cost_breakdown: dict[str, float] | None = None
    long_context_tier: int | None = None


def resolve_quality(
    own_rows: list[Measurement], model_id: uuid.UUID, task_profile: str | None,
    evaluated_models: dict[uuid.UUID, SameModelEvaluation],
) -> tuple[QualityFields, str | None, SameModelEvaluation | None]:
    """(quality, scope, same-model evaluation used). The offering's own
    evaluation if it has one, else the same model's best one elsewhere."""
    own = quality_fields(_latest_measurement(own_rows, "task_quality_score", task_profile))
    if own.score is not None:
        return own, "this_offering", None
    same = evaluated_models.get(model_id)
    if same is not None:
        return same.quality, "same_model", same
    return own, None, None


def same_model_note(same: SameModelEvaluation) -> str:
    return (
        f"quality measured on the same model through {same.provider_name} ({same.quality.sample_size} tasks), "
        "not through this offering: a host can serve a model differently (e.g. quantized)"
    )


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


# Bits per weight for each quantization a host publishes. A name not listed
# here is treated as unpublished, never guessed.
QUANTIZATION_BITS = {
    "int4": 4, "fp4": 4, "mxfp4": 4, "nvfp4": 4, "fp6": 6, "int8": 8, "fp8": 8, "mxfp8": 8,
    "fp16": 16, "bf16": 16, "fp32": 32,
}


def _check_hard_constraints(
    offering: Offering, constraints: Constraints, workload: Workload | None,
    cost_per_1k: float | None, p95_latency_ms: float | None, context_tokens: float | None,
    features: dict | None = None, endpoint: Deployment | None = None,
) -> tuple[str | None, list[str]]:
    """Returns (exclusion reason or None, limits that could not be checked).
    `features` overrides the offering's own, and `endpoint` is the endpoint
    being checked, if any: uptime and quantization are known only per
    endpoint.

    Missing evidence is "unknown", not a failure (v0.1 Section 5.1), so it
    doesn't exclude - but the caller must be told, or a limit nothing was
    checked against reads as a limit that was met."""
    features = offering.api_features or {} if features is None else features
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

    task_tokens = math.ceil(sum(per_request_tokens(workload))) if workload else 0  # one request must fit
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
        elif uncosted_modalities(constraints.input_modalities, constraints.output_modalities, workload):
            # The cost leaves part of the task out, so under the ceiling
            # isn't proven (over it would have been).
            unverified.append("max_cost_per_1k_tasks_usd")

    if constraints.min_quantization_bits is not None:
        quantization = endpoint.quantization if endpoint is not None else None
        bits = QUANTIZATION_BITS.get((quantization or "").casefold())
        if bits is None:
            unverified.append("min_quantization_bits")
        elif bits < constraints.min_quantization_bits:
            return f"quantization {quantization} ({bits}-bit) is below the required {constraints.min_quantization_bits}-bit", []

    if constraints.min_uptime_percent is not None:
        uptime = endpoint.uptime_1d if endpoint is not None else None
        if uptime is None:
            unverified.append("min_uptime_percent")
        elif uptime < constraints.min_uptime_percent:
            return f"uptime {uptime:g}% over the last day is below the required {constraints.min_uptime_percent:g}%", []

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
class EndpointOption:
    """One endpoint of an offering that meets every hard constraint."""

    deployment: Deployment
    cost_per_1k: float | None
    pricing_age_hours: float | None
    context_tokens: float | None
    unverified: list[str]
    pricing_evidence_id: uuid.UUID | None = None
    estimate: CostEstimate | None = None

    def as_dict(self) -> dict:
        d = self.deployment
        return {
            "route": d.route, "host": d.host_name, "quantization": d.quantization, "service_tier": d.service_tier,
            "context_tokens": self.context_tokens, "max_output_tokens": d.max_output_tokens,
            "per_1k_tasks_usd": self.cost_per_1k, "pricing_age_hours": self.pricing_age_hours,
            "uptime_1d_percent": d.uptime_1d, "uptime_checked_at": d.last_verified_at,
            "unverified_constraints": self.unverified,
        }


@dataclasses.dataclass
class Screened:
    """An offering that passed every hard constraint, with the facts the
    check used. With endpoint data, cost, context and unverified limits are
    those of the best endpoint (`endpoints[0]`)."""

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
    model_measurements: list[Measurement] = dataclasses.field(default_factory=list)  # rows about the model itself
    endpoints: list[EndpointOption] = dataclasses.field(default_factory=list)  # best first; empty = no endpoint data
    pricing_evidence_id: uuid.UUID | None = None
    latency_measurement: Measurement | None = None  # the row p95_latency_ms came from
    cost: CostEstimate | None = None  # how cost_per_1k was reached
    # Features confirmed not on the offering itself but by OpenRouter's
    # listing of the provider's own API for this model (own_api_features).
    feature_sources: dict[str, Deployment] = dataclasses.field(default_factory=dict)

    @property
    def routes(self) -> list[str]:
        return [e.deployment.route for e in self.endpoints]


def routable_endpoints(offering: Offering) -> list[Deployment]:
    """The endpoints a request may be routed to: listed now, with the
    normal status (OpenRouter doesn't document the others), in the standard
    service tier when the listing has any (flex is processed at lower
    priority; priority costs more)."""
    endpoints = [d for d in offering.deployments if d.is_endpoint and d.retired_at is None and d.status in (0, None)]
    standard = [d for d in endpoints if d.service_tier is None]
    return standard or endpoints


def _endpoint_reason_label(reason: str) -> str:
    for prefix, label in (
        ("missing required feature: ", "without "), ("required feature not confirmed for this offering: ", "unconfirmed "),
        ("context window", "too small a context window"), ("cost ", "over the cost ceiling"),
        ("quantization ", "below the required quantization"), ("uptime ", "below the required uptime"),
    ):
        if reason.startswith(prefix):
            return label + reason[len(prefix):] if label.endswith(" ") else label
    return reason


def _endpoint_exclusion(reasons: list[str]) -> str:
    """One reason for an offering none of whose endpoints qualifies."""
    if len(set(reasons)) == 1:
        return reasons[0]
    counts = collections.Counter(_endpoint_reason_label(r) for r in reasons)
    return f"no endpoint meets the request: of its {len(reasons)} endpoints, " + ", ".join(
        f"{n} {label}" for label, n in counts.most_common()
    )


def _no_available_endpoint(endpoints: list[Deployment]) -> str:
    """For an offering whose endpoints are on file but none can take
    requests: all no longer listed, or listed with a status other than the
    normal one."""
    retired = sum(d.retired_at is not None for d in endpoints)
    abnormal = collections.Counter(d.status for d in endpoints if d.retired_at is None)
    parts = [f"{retired} no longer listed"] if retired else []
    parts += [f"{n} with status {status} (not the normal 0)" for status, n in sorted(abnormal.items())]
    return f"no endpoint available: of its {len(endpoints)} endpoints, " + ", ".join(parts)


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
    measurements_by_model: dict[uuid.UUID, list[Measurement]] = {}
    for m in db.execute(
        select(Measurement).where(Measurement.subject_type.in_([SubjectType.OFFERING.value, SubjectType.MODEL.value]))
    ).scalars():
        target = measurements_by_offering if m.subject_type == SubjectType.OFFERING.value else measurements_by_model
        target.setdefault(m.subject_id, []).append(m)
    routable = {o.id: routable_endpoints(o) for o in offerings}
    endpoints_by_host: dict[tuple[uuid.UUID, str], list[Deployment]] = {}
    for o in offerings:
        for d in routable[o.id]:
            if d.host_name:
                endpoints_by_host.setdefault((o.model_id, d.host_name), []).append(d)
    books_by_endpoint = endpoint_price_books(db, [d.id for ds in routable.values() for d in ds])

    screened: list[Screened] = []
    excluded: list[Exclusion] = []
    for offering in offerings:
        if offering.id in exclude_offering_ids:
            continue
        provider_name = offering.provider.name
        model_name = offering.model.canonical_name
        own_book = price_book(db, offering.id)
        cost = estimate_task_cost(own_book, assumed)
        cost_per_1k, pricing_age_hours = cost.per_1k_tasks_usd, cost.pricing_age_hours
        pricing_evidence_id = _price_evidence(own_book.base)

        o_measurements = measurements_by_offering.get(offering.id, [])
        latency_m = _latest_measurement(o_measurements, "p95_latency_ms", task_profile)
        p95_latency_ms = numeric_value(latency_m)
        context_m = _latest_measurement(o_measurements, "max_context_tokens", None)
        context_tokens = numeric_value(context_m) if context_m else (offering.limits or {}).get("max_context_tokens")

        options: list[EndpointOption] = []
        feature_sources: dict[str, Deployment] = {}
        if routable[offering.id]:
            # Each endpoint is checked on its own price, context and features;
            # the offering qualifies through the ones that pass.
            reasons = []
            for d in routable[offering.id]:
                ep_book = books_by_endpoint.get(d.id, PriceBook({}))
                ep_estimate = estimate_task_cost(ep_book, assumed)
                ep_cost, ep_age = ep_estimate.per_1k_tasks_usd, ep_estimate.pricing_age_hours
                ep_context = d.context_tokens or context_tokens
                ep_reason, ep_unverified = _check_hard_constraints(
                    offering, constraints, workload, ep_cost, p95_latency_ms, ep_context,
                    features={**(offering.api_features or {}), **(d.features or {})}, endpoint=d,
                )
                if ep_reason:
                    reasons.append(ep_reason)
                else:
                    options.append(EndpointOption(
                        d, ep_cost, ep_age, ep_context, ep_unverified, _price_evidence(ep_book.base), ep_estimate,
                    ))
            options.sort(key=lambda e: (len(e.unverified), e.cost_per_1k if e.cost_per_1k is not None else math.inf, e.deployment.route))
            if options:
                best = options[0]
                reason, unverified = None, best.unverified
                cost_per_1k, pricing_age_hours, context_tokens = best.cost_per_1k, best.pricing_age_hours, best.context_tokens
                pricing_evidence_id, cost = best.pricing_evidence_id, best.estimate
            else:
                reason, unverified = _endpoint_exclusion(reasons), []
        else:
            own = offering.api_features or {}
            borrowed = {k: v for k, v in own_api_features(offering, endpoints_by_host).items() if k not in own}
            reason, unverified = _check_hard_constraints(
                offering, constraints, workload, cost_per_1k, p95_latency_ms, context_tokens,
                features={**{k: value for k, (value, _) in borrowed.items()}, **own},
            )
            feature_sources = {k: d for k, (_, d) in borrowed.items()}
            listed = [d for d in offering.deployments if d.is_endpoint]
            if listed and reason is None:
                # Its endpoints are known and none can take a request now:
                # the listing's own price would describe nothing callable.
                reason, unverified = _no_available_endpoint(listed), []
        free = is_free_offering(offering, cost_per_1k)
        if reason is None and not include_free_variants and free:
            reason = "free variant: priced at $0 (usually rate-limited), which skews cost ranking (set include_free_variants=true to include)"
        if reason:
            excluded.append(Exclusion(offering=offering, provider_name=provider_name, model_name=model_name, reason=reason))
            continue
        screened.append(Screened(
            offering, provider_name, model_name, cost_per_1k, pricing_age_hours, o_measurements,
            p95_latency_ms, context_tokens, unverified, free,
            model_measurements=measurements_by_model.get(offering.model_id, []), endpoints=options,
            pricing_evidence_id=pricing_evidence_id, latency_measurement=latency_m if p95_latency_ms is not None else None,
            cost=cost, feature_sources=feature_sources,
        ))
    return screened, excluded


def _price_evidence(prices: dict) -> uuid.UUID | None:
    row = prices.get(PriceType.INPUT_TOKEN.value) or prices.get(PriceType.OUTPUT_TOKEN.value)
    return row.source_evidence_id if row else None


def cost_notes(cost: CostEstimate | None, constraints: Constraints, workload: Workload | None) -> list[str]:
    """How the cost was reached, beyond input and output tokens: the
    long-context tier, prices assumed, what is missing or left out."""
    notes = []
    if cost is not None:
        if cost.per_1k_tasks_usd is None and cost.missing != ["input and output token prices"]:
            notes.append(f"cost: unknown, no {', '.join(cost.missing)} on file")
        if cost.long_context_tier is not None:
            notes.append(f"long-context prices: each request's prompt is over {cost.long_context_tier:,} tokens")
        notes += cost.notes
    if left_out := uncosted_modalities(constraints.input_modalities, constraints.output_modalities, workload or Workload()):
        notes.append(f"cost leaves out {', '.join(left_out)}: how many tokens they take isn't published per model")
    return notes


def own_api_features(
    offering: Offering, endpoints: dict[tuple[uuid.UUID, str], list[Deployment]],
) -> dict[str, tuple[object, Deployment]]:
    """What a provider's own API supports for this model, as OpenRouter lists
    that API among the model's endpoints (OWN_API_HOST_ON_OPENROUTER): the
    evidence for a direct offering, which has no endpoint list of its own.
    Only features every such endpoint agrees on; feature -> (value, endpoint)."""
    host = OWN_API_HOST_ON_OPENROUTER.get(offering.provider.name)
    listed = endpoints.get((offering.model_id, host), []) if host else []
    out: dict[str, tuple[object, Deployment]] = {}
    for feature in sorted({key for d in listed for key in (d.features or {})}):
        values = [(d.features or {}).get(feature) for d in listed]
        if None not in values and len(set(values)) == 1:
            out[feature] = (values[0], listed[0])
    return out


def own_api_note(feature_sources: dict[str, Deployment], required: list[str]) -> str | None:
    used = [f for f in required if f in feature_sources]
    if not used:
        return None
    d = feature_sources[used[0]]
    return f"{', '.join(used)}: as OpenRouter lists {d.host_name}'s own API for this model (endpoint {d.route})"


def latency_note(m: Measurement) -> str:
    over = f"on {(m.context or {})['task_profile']}" if (m.context or {}).get("task_profile") else "across all task types"
    calls = f" from {m.sample_size} calls" if m.sample_size else ""
    return f"p95 latency {numeric_value(m):,.0f} ms{calls} {over}, measured by ModelLattice through the host's default routing"


def endpoint_note(endpoints: list[EndpointOption]) -> str:
    best = endpoints[0].deployment
    uptime = f"{best.uptime_1d:g}% uptime over the last day" if best.uptime_1d is not None else "uptime not published"
    note = (
        f"served by endpoint {best.route} ({best.host_name}, quantization {best.quantization or 'not published'}, {uptime}); "
        "cost, context and features are that endpoint's"
    )
    if len(endpoints) > 1:
        note += f"; {len(endpoints) - 1} more endpoint(s) also qualify"
    return note + ". `connection.request_options` keeps the request on these endpoints"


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

        q, scope, same_model = resolve_quality(o_measurements, offering.model_id, task_profile, evaluated_models)
        evidence: list[str] = []
        if unverified:
            why = [f"NOT checked, no evidence on file: {', '.join(unverified)}", "meets every other hard constraint in this request"]
        else:
            why = ["meets all hard constraints in this request"]

        regions = None
        if constraints.data_residency:
            regions = sorted({d.region for d in offering.deployments if d.region and d.data_residency in constraints.data_residency})
            why.append(_residency_note(offering, regions))

        if s.endpoints:
            why.append(endpoint_note(s.endpoints))
        if note := own_api_note(s.feature_sources, constraints.requires):
            why.append(note)
        if s.latency_measurement is not None:
            why.append(latency_note(s.latency_measurement))
        why += cost_notes(s.cost, constraints, workload)
        if same_model is not None:
            why.append(same_model_note(same_model))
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
                connection=connection_for(provider_name, offering.provider_model_name, regions, s.routes),
                quality_scope=scope,
                endpoints=s.endpoints,
                pricing_evidence_id=s.pricing_evidence_id,
                quality_evidence_id=q.evidence_id,
                p95_latency_ms=s.p95_latency_ms,
                latency_evidence_id=s.latency_measurement.evidence_id if s.latency_measurement is not None else None,
                cost_breakdown=s.cost.breakdown if s.cost is not None and s.cost.per_1k_tasks_usd is not None else None,
                long_context_tier=s.cost.long_context_tier if s.cost is not None else None,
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
    if (missing_key := _policy_sort_key(policy)) is not None:
        # Still after every candidate with both cost and quality, but in the
        # policy's own order (cheapest / best first), missing values last.
        unknown.sort(key=missing_key)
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
        own_prices = get_current_prices(db, offering.id)
        cost_per_1k, pricing_age_hours = cost_from_prices(own_prices, 500, 300)
        o_measurements = by_offering.get(offering.id, [])
        q, scope, same_model = resolve_quality(o_measurements, offering.model_id, task_profile, evaluated_models)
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
                why=[same_model_note(same_model)] if same_model else [],
                same_model=same_model,
                connection=connection_for(offering.provider.name, offering.provider_model_name),
                quality_scope=scope,
                pricing_evidence_id=_price_evidence(own_prices),
                quality_evidence_id=q.evidence_id,
            )
        )
    return out
