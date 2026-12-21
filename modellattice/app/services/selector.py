"""The selection engine behind contract v1 (POST /v1/select, MCP
select_models). Specification: docs/specs/agent-selection-contract-v1.md.

1. Interpret: map each requested capability to the evidence that can
   establish it, and say so in the answer.
2. Filter: the same hard-constraint step as /v1/recommend
   (recommender.screen_offerings). A required capability is a hard
   constraint.
3. Gather evidence per candidate and per graded capability, with its
   origin, source, dates and freshness.
4. Cost for the stated task size.
5. Rank on the weighted objectives (graded capabilities, cost, latency),
   each normalized among the candidates; mark the trade-off (Pareto) front.
   A measured score is ranked on the lower end of its interval, so a small
   lucky sample doesn't beat a large consistent one.
6. Explain, connect, and log the selection.
"""
import collections
import dataclasses
import datetime as dt
import math
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.attribute_registry import RANKABLE_DIMENSIONS
from app.capabilities import (
    CAPABILITY_BY_ID,
    CAPABILITY_LIST_VERSION,
    DOMAIN_BY_ID,
    ORIGIN_OF_EVIDENCE_TYPE,
    Capability,
    Origin,
)
from app.connection_registry import connection_for
from app.connectors.base import SOURCE_CURRENT_DAYS
from app.models.catalog import Deployment
from app.models.decision import RecommendationLog
from app.models.measurement import Measurement
from app.models.types import MeasurementStatus, SubjectType
from app.schemas.recommend import Constraints
from app.schemas.select import (
    CapabilityEvidence,
    ConnectionOut,
    CostOut,
    Interpretation,
    ModelRef,
    OfferingRef,
    ScoredOn,
    SelectCandidate,
    SelectRequest,
    SelectResponse,
)
from app.schemas.select import Exclusion as ExclusionOut
from app.schemas.evidence import EndpointOut
from app.services.cost import per_request_tokens
from app.services.evidence import sources_by_id
from app.services.ranking import latest_measurement
from app.services.recommender import (
    STALE_EVAL_DAYS,
    Exclusion,
    Screened,
    _residency_note,
    cost_notes,
    endpoint_note,
    latency_note,
    own_api_note,
    same_model_evaluations,
    screen_offerings,
)
from app.task_profiles import KNOWN_TASK_PROFILES

QUALITY_KEY = "task_quality_score"

# Where an exclusion reason starts -> the group it is counted under.
_REASON_GROUPS = (
    "lifecycle", "batch-only listing", "provider explicitly excluded", "residency", "no_training_on_inputs",
    "required feature not confirmed", "missing required feature", "input_modalities", "output_modalities",
    "context window", "cost", "p95 latency", "free variant", "no usable evidence", "no endpoint meets the request",
    "no endpoint available",
)


# Screening is shared with /v1/recommend and names limits as that API does.
_CONTRACT_NAMES = {"max_cost_per_1k_tasks_usd": "max_cost_per_task_usd"}


def _contract_names(limits: list[str]) -> list[str]:
    return [_CONTRACT_NAMES.get(name, name) for name in limits]


def _reason_group(reason: str) -> str:
    return next((g for g in _REASON_GROUPS if reason.startswith(g)), reason.split(":")[0])


def _utc(value: dt.datetime | None) -> dt.datetime | None:
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=dt.timezone.utc)
    return value


def freshness(m: Measurement | None, origin: Origin | None, now: dt.datetime) -> str:
    """current | outdated | conflicting | withdrawn | unknown. A fact is
    outdated once its source hasn't confirmed it for longer than that kind of
    evidence is expected to last: an evaluation 14 days, anything a connector
    re-reads every 6 hours 7 days."""
    if m is None:
        return "unknown"
    if m.status == MeasurementStatus.CONFLICTING.value:
        return "conflicting"
    if m.status != MeasurementStatus.SUPPORTED.value:
        return "withdrawn"
    confirmed = _utc(m.last_verified_at or m.observed_at)
    if confirmed is None:
        return "unknown"
    limit = STALE_EVAL_DAYS if origin == Origin.MODELLATTICE_MEASURED else SOURCE_CURRENT_DAYS
    return "current" if now - confirmed <= dt.timedelta(days=limit) else "outdated"


def _profile_versions(db: Session, capabilities: list[Capability]) -> dict[str, tuple[str, int]]:
    """For each measured capability, the evaluation version to compare
    everyone on: the one with the most offerings evaluated (ties: the
    newer). Versions are never mixed. Returns key -> (profile, count)."""
    keys = {c.task_profile for c in capabilities if c.task_profile}
    if not keys:
        return {}
    evaluated: dict[str, set] = collections.defaultdict(set)
    for subject_id, context in db.execute(
        select(Measurement.subject_id, Measurement.context).where(
            Measurement.attribute_key == QUALITY_KEY, Measurement.status == MeasurementStatus.SUPPORTED.value,
        )
    ):
        evaluated[(context or {}).get("task_profile")].add(subject_id)
    out = {}
    for key in keys:
        versions = [p for p in KNOWN_TASK_PROFILES if p.split("@")[0] == key]
        best = max(versions, key=lambda p: (len(evaluated.get(p, ())), int(p.split("@")[1])))
        out[key] = (best, len(evaluated.get(best, ())))
    return out


def _exact_profile_row(rows: list[Measurement], profile: str) -> Measurement | None:
    """The newest quality row for exactly this profile and version - never
    a row without a profile, never another version."""
    exact = [m for m in rows if m.attribute_key == QUALITY_KEY and (m.context or {}).get("task_profile") == profile]
    return max(exact, key=lambda m: _utc(m.observed_at) or dt.datetime.min.replace(tzinfo=dt.timezone.utc), default=None)


@dataclasses.dataclass
class _Objective:
    name: str
    weight: float
    values: dict[uuid.UUID, float | None]
    higher_is_better: bool
    log_scale: bool
    evidence: str

    def normalized(self) -> dict[uuid.UUID, float | None]:
        def transform(v):
            if v is None:
                return None
            return math.log10(v + 1e-4) if self.log_scale else v

        t = {k: transform(v) for k, v in self.values.items()}
        known = [v for v in t.values() if v is not None]
        if not known:
            return {k: None for k in t}
        lo, hi = min(known), max(known)
        out = {}
        for k, v in t.items():
            if v is None:
                out[k] = None
            elif hi == lo:
                out[k] = 1.0
            else:
                n = (v - lo) / (hi - lo)
                out[k] = n if self.higher_is_better else 1.0 - n
        return out


def _constraints(req: SelectRequest, required: list[Capability]) -> Constraints:
    c = req.constraints
    return Constraints(
        max_cost_per_1k_tasks_usd=c.max_cost_per_task_usd * 1000 if c.max_cost_per_task_usd is not None else None,
        max_p95_latency_ms=c.max_p95_latency_ms,
        min_context_tokens=c.min_context_tokens,
        input_modalities=req.requirements.input_modalities,
        output_modalities=req.requirements.output_modalities,
        data_residency=list(c.data_residency) if c.data_residency else None,
        no_training_on_inputs=True if c.no_training_on_inputs else None,
        requires=[cap.feature for cap in required],
        excluded_providers=c.excluded_providers,
        min_uptime_percent=c.min_uptime_percent,
        min_quantization_bits=c.min_quantization_bits,
    )


def _hard_requirement_lines(req: SelectRequest, required: list[Capability]) -> list[str]:
    r, c, w = req.requirements, req.constraints, req.workload
    lines = []
    if r.input_modalities:
        lines.append(f"accepts: {', '.join(r.input_modalities)}")
    if r.output_modalities:
        lines.append(f"produces: {', '.join(r.output_modalities)}")
    lines += [f"{cap.id} (provider-declared)" for cap in required]
    if c.min_context_tokens:
        lines.append(f"context window >= {c.min_context_tokens:,} tokens")
    lines.append(f"context window holds one request of the stated task ({math.ceil(sum(per_request_tokens(w))):,} tokens)")
    if c.max_cost_per_task_usd is not None:
        lines.append(f"cost <= ${c.max_cost_per_task_usd} per task")
    if c.max_p95_latency_ms is not None:
        lines.append(f"p95 latency <= {c.max_p95_latency_ms} ms")
    if c.data_residency:
        lines.append(f"listed in a region in {', '.join(c.data_residency)}")
    if c.no_training_on_inputs:
        lines.append("provider confirms no training on inputs")
    if c.excluded_providers:
        lines.append(f"not from: {', '.join(c.excluded_providers)}")
    if c.min_uptime_percent is not None:
        lines.append(f"endpoint uptime >= {c.min_uptime_percent:g}% over the last day")
    if c.min_quantization_bits is not None:
        lines.append(f"endpoint quantization >= {c.min_quantization_bits}-bit")
    if c.require_capability_evidence:
        lines.append("evidence on file for every requested graded capability")
    lines.append("callable now: not deprecated, retired or batch-only" + ("" if req.include_free_variants else ", not a $0 free variant"))
    return lines


def _fmt(v: float | None) -> str:
    return "?" if v is None else f"{v:.2f}"


def _on_model(cap: Capability) -> bool:
    dim = RANKABLE_DIMENSIONS.get(cap.attribute_key) if cap.attribute_key else None
    return dim is not None and dim.subject_type == SubjectType.MODEL.value


def _third_party_evidence(cap: Capability, row: Measurement | None) -> str:
    """What the score is; for a benchmark run, which run it came from."""
    ctx = (row.context or {}) if row is not None else {}
    if ctx.get("benchmark") and ctx.get("epoch_model_version"):
        return f"{ctx['benchmark']}, best of the settings tested: run {ctx['epoch_model_version']}"
    return cap.attribute_key


def _endpoint_freshness(d: Deployment, now: dt.datetime) -> str:
    at = _utc(d.last_verified_at or d.created_at)
    if at is None:
        return "unknown"
    return "current" if now - at <= dt.timedelta(days=SOURCE_CURRENT_DAYS) else "outdated"


def _usable(row: Measurement | None) -> bool:
    raw = (row.value or {}).get("raw") if row is not None else None
    return row is not None and row.status == MeasurementStatus.SUPPORTED.value and isinstance(raw, (int, float))


def select_offerings(db: Session, req: SelectRequest, now: dt.datetime | None = None) -> dict:
    now = now or dt.datetime.now(dt.timezone.utc)
    requested = [CAPABILITY_BY_ID[c] for c in req.requirements.capabilities] + [DOMAIN_BY_ID[d] for d in req.requirements.domains]
    required = [c for c in requested if c.kind == "required"]
    graded = [c for c in requested if c.kind == "graded"]
    versions = _profile_versions(db, graded)
    siblings = {key: same_model_evaluations(db, profile) for key, (profile, _) in versions.items()}
    sibling_ids = [e.quality.measurement_id for by_model in siblings.values() for e in by_model.values()]
    sibling_rows = {m.id: m for m in db.execute(select(Measurement).where(Measurement.id.in_(sibling_ids))).scalars()} if sibling_ids else {}

    constraints = _constraints(req, required)
    screened, excluded = screen_offerings(db, constraints, req.workload, req.include_free_variants)

    # Evidence per candidate. Sources are looked up once, at the end.
    evidence: dict[uuid.UUID, list[tuple[Capability, Measurement | None, CapabilityEvidence]]] = {}
    borrowed: list[tuple[CapabilityEvidence, Deployment]] = []
    for s in screened:
        items = []
        for cap in requested:
            if cap.kind == "required":
                # Screening confirmed the feature; this row (if any) says who declared it and when.
                row = latest_measurement(s.measurements, cap.feature_attribute, None)
                endpoint = s.feature_sources.get(cap.feature)
                if row is None and endpoint is not None:
                    # Confirmed by OpenRouter's listing of the provider's own API.
                    ev = CapabilityEvidence(
                        capability=cap.id, status="supported", value=True, origin=cap.origin.value,
                        evidence=f"api_features.{cap.feature}: as OpenRouter lists {endpoint.host_name}'s own API "
                                 f"for this model (endpoint {endpoint.route})",
                        observed_at=endpoint.created_at, last_verified_at=endpoint.last_verified_at or endpoint.created_at,
                        freshness=_endpoint_freshness(endpoint, now),
                    )
                    items.append((cap, None, ev))
                    borrowed.append((ev, endpoint))
                    continue
                items.append((cap, row, CapabilityEvidence(
                    capability=cap.id, status="supported", value=True, origin=cap.origin.value,
                    evidence=f"api_features.{cap.feature}",
                    observed_at=row.observed_at if row else None,
                    last_verified_at=(row.last_verified_at or row.observed_at) if row else None,
                    freshness=freshness(row, cap.origin, now),
                )))
                continue
            profile = versions[cap.task_profile][0] if cap.task_profile else None
            if profile:
                row = _exact_profile_row(s.measurements, profile)
            else:
                row = latest_measurement(s.model_measurements if _on_model(cap) else s.measurements, cap.attribute_key, None)
            scope = None if row is None else ("model" if _on_model(cap) else "this_offering")
            same = None
            if profile and not _usable(row):
                # Quality belongs to the model: use its evaluation through another offering.
                same = siblings.get(cap.task_profile, {}).get(s.offering.model_id)
                if same is not None and sibling_rows.get(same.quality.measurement_id) is not None:
                    row, scope = sibling_rows[same.quality.measurement_id], "same_model"
                else:
                    same = None
            raw = (row.value or {}) if row else {}
            usable = _usable(row)
            ci = raw.get("ci") or [None, None]
            ci_low, ci_high = (ci + [None, None])[:2] if usable else (None, None)
            status = "supported" if usable else (
                "not_evaluated" if row is None else "conflicting" if row.status == MeasurementStatus.CONFLICTING.value else "withdrawn"
            )
            items.append((cap, row, CapabilityEvidence(
                capability=cap.id, status=status, value=float(raw["raw"]) if usable else None,
                ci_low=ci_low, ci_high=ci_high,
                ranked_on=(ci_low if ci_low is not None else float(raw["raw"])) if usable else None,
                sample_size=row.sample_size if usable else None, maturity=row.maturity if usable else None,
                evidence=f"ModelLattice evaluation {profile}" if profile else _third_party_evidence(cap, row),
                origin=cap.origin.value,
                observed_at=row.observed_at if row else None,
                last_verified_at=(row.last_verified_at or row.observed_at) if row else None,
                freshness=freshness(row, cap.origin, now),
                same_model_evaluation=same.as_dict() if same else None,
                scope=scope,
            )))
        evidence[s.offering.id] = items

    if req.constraints.require_capability_evidence and graded:
        kept = []
        for s in screened:
            missing = [ev.capability for cap, _, ev in evidence[s.offering.id] if cap.kind == "graded" and ev.status != "supported"]
            if missing:
                excluded.append(Exclusion(
                    offering=s.offering, provider_name=s.provider_name, model_name=s.model_name,
                    reason=f"no usable evidence for: {', '.join(missing)} (require_capability_evidence is on)",
                ))
            else:
                kept.append(s)
        screened = kept

    sources = sources_by_id(db, [
        *(row.evidence_id for items in evidence.values() for _, row, _ in items if row is not None),
        *(s.pricing_evidence_id for s in screened),
        *(s.latency_measurement.evidence_id for s in screened if s.latency_measurement is not None),
        *(d.source_evidence_id for _, d in borrowed),
    ])
    for ev, d in borrowed:
        if (src := sources.get(d.source_evidence_id)) is not None:
            ev.source, ev.origin = src, ORIGIN_OF_EVIDENCE_TYPE.get(src.type, Origin.PROVIDER_DECLARED).value
    for items in evidence.values():
        for cap, row, ev in items:
            src = sources.get(row.evidence_id) if row is not None else None
            if src is not None:
                ev.source = src
                ev.origin = ORIGIN_OF_EVIDENCE_TYPE.get(src.type, cap.origin).value

    # Objectives. Graded capabilities share the quality weight equally.
    prefs = req.preferences
    objectives: list[_Objective] = []
    notes: list[str] = []
    ids = [s.offering.id for s in screened]
    if graded and prefs.quality > 0:
        for cap in graded:
            values = {oid: next(ev.ranked_on for c, _, ev in evidence[oid] if c is cap) for oid in ids}
            if cap.task_profile:
                profile, count = versions[cap.task_profile]
                source = f"ModelLattice evaluation {profile}, lower end of the 95% interval ({count} offerings evaluated in the catalog)"
            else:
                source = f"{cap.attribute_key} ({cap.origin.value.replace('_', ' ')})"
            objectives.append(_Objective(cap.id, prefs.quality / len(graded), values, True, False, source))
    elif prefs.quality > 0:
        notes.append("the quality weight was not used: no graded capability was requested")
    if prefs.cost > 0:
        objectives.append(_Objective(
            "cost", prefs.cost, {s.offering.id: s.cost_per_1k for s in screened}, False, True,
            "current prices for the stated task size (log scale)",
        ))
    if prefs.latency > 0:
        objectives.append(_Objective(
            "latency", prefs.latency, {s.offering.id: s.p95_latency_ms for s in screened}, False, True,
            "p95 latency on file (log scale)",
        ))
    for o in objectives:
        if not any(v is not None for v in o.values.values()):
            notes.append(f"no eligible candidate has evidence for {o.name}, so it doesn't affect the order")

    normalized = {o.name: o.normalized() for o in objectives}
    total_weight = sum(o.weight for o in objectives)
    scores: dict[uuid.UUID, tuple[float | None, float | None]] = {}
    for oid in ids:
        known = [(o.weight, normalized[o.name][oid]) for o in objectives if normalized[o.name][oid] is not None]
        kw = sum(w for w, _ in known)
        scores[oid] = ((sum(w * v for w, v in known) / kw) if kw else None, (kw / total_weight) if total_weight else None)

    complete = [oid for oid in ids if objectives and all(normalized[o.name][oid] is not None for o in objectives)]

    def dominates(a, b):
        va = [normalized[o.name][a] for o in objectives]
        vb = [normalized[o.name][b] for o in objectives]
        return all(x >= y for x, y in zip(va, vb)) and any(x > y for x, y in zip(va, vb))

    front = {oid for oid in complete if not any(dominates(other, oid) for other in complete if other != oid)}

    def order(s: Screened):
        score, coverage = scores[s.offering.id]
        tier = 2 if not coverage else (0 if coverage >= 1 else 1)
        return (len(s.unverified), tier, -(score or 0.0), s.cost_per_1k if s.cost_per_1k is not None else math.inf, s.model_name)

    ordered = sorted(screened, key=order)
    top = ordered[0] if ordered else None
    top_values = {o.name: o.values.get(top.offering.id) for o in objectives} if top else {}

    candidates: list[SelectCandidate] = []
    for rank, s in enumerate(ordered[: req.limit], start=1):
        oid = s.offering.id
        score, coverage = scores[oid]
        why = (
            [f"NOT checked, no evidence on file: {', '.join(_contract_names(s.unverified))}", "meets every other hard constraint"]
            if s.unverified else ["meets every hard constraint"]
        )
        regions = None
        if req.constraints.data_residency:
            regions = sorted({d.region for d in s.offering.deployments if d.region and d.data_residency in req.constraints.data_residency})
            why.append(_residency_note(s.offering, regions))
        for cap, _, ev in evidence[oid]:
            if cap.kind == "required":
                continue
            if ev.status == "supported":
                line = f"{cap.id}: {_fmt(ev.value)}"
                if ev.ci_low is not None:
                    line += f" (95% interval {_fmt(ev.ci_low)}-{_fmt(ev.ci_high)}, {ev.sample_size} tasks, ranked on {_fmt(ev.ranked_on)})"
                if ev.scope == "same_model" and ev.same_model_evaluation:
                    sm = ev.same_model_evaluation
                    line += (
                        f"; measured on the same model through {sm.provider_name}, not through this offering: "
                        "a host can serve a model differently (e.g. quantized)"
                    )
                why.append(line)
            else:
                why.append(f"{cap.id}: {ev.status.replace('_', ' ')}")
            if ev.freshness == "outdated":
                why.append(f"{cap.id}: evidence is outdated (last confirmed {ev.last_verified_at:%Y-%m-%d})")
        if s.endpoints:
            why.append(endpoint_note(s.endpoints))
        if note := own_api_note(s.feature_sources, constraints.requires):
            why.append(note)
        if s.latency_measurement is not None:
            why.append(latency_note(s.latency_measurement))
        if s.cost_per_1k is None:
            why.append("cost: unknown (no complete price on file)")
        why += cost_notes(s.cost, constraints, req.workload)
        if oid in front:
            line = "on the trade-off front: no other candidate is at least as good on every objective"
            if top is not None and oid != top.offering.id:
                diffs = []
                for o in objectives:
                    mine, theirs = o.values.get(oid), top_values.get(o.name)
                    if mine is None or theirs is None or mine == theirs:
                        continue
                    if o.name == "cost" and theirs:
                        diffs.append(f"costs {mine / theirs:.2g}x as much")
                    elif o.name != "cost":
                        diffs.append(f"{o.name} {_fmt(mine)} vs {_fmt(theirs)}")
                if diffs:
                    line += "; compared with #1: " + ", ".join(diffs)
            why.append(line)
        if s.free:
            why.append("free variant: $0 and usually rate-limited")
        connection = connection_for(s.provider_name, s.offering.provider_model_name, regions, s.routes)
        candidates.append(SelectCandidate(
            rank=rank,
            model=ModelRef(id=s.offering.model_id, name=s.model_name, developer=s.offering.model.developer.name if s.offering.model.developer else None),
            offering=OfferingRef(id=oid, provider=s.provider_name, provider_model_name=s.offering.provider_model_name, lifecycle=s.offering.lifecycle),
            score=round(score, 4) if score is not None else None,
            coverage=round(coverage, 4) if coverage is not None else None,
            pareto_optimal=(oid in front) if oid in complete else None,
            capabilities=[ev for _, _, ev in evidence[oid]],
            cost=CostOut(
                per_task_usd=round(s.cost_per_1k / 1000, 6), per_1k_tasks_usd=s.cost_per_1k, pricing_age_hours=s.pricing_age_hours,
                breakdown=s.cost.breakdown if s.cost is not None else {},
                long_context_tier=s.cost.long_context_tier if s.cost is not None else None,
            ) if s.cost_per_1k is not None else None,
            p95_latency_ms=s.p95_latency_ms,
            context_tokens=s.context_tokens,
            unverified_constraints=_contract_names(s.unverified),
            is_free_variant=s.free,
            why=why,
            connection=ConnectionOut(**connection) if connection else None,
            pricing_source=sources.get(s.pricing_evidence_id),
            latency_source=sources.get(s.latency_measurement.evidence_id) if s.latency_measurement is not None else None,
            endpoints=[EndpointOut(**e.as_dict()) for e in s.endpoints],
        ))

    interpretation = Interpretation(
        hard_requirements=_hard_requirement_lines(req, required),
        scored_on=[
            ScoredOn(objective=o.name, weight=round(o.weight, 4), evidence=o.evidence,
                     candidates_with_evidence=sum(v is not None for v in o.values.values()))
            for o in objectives
        ],
        ordering=(
            "candidates whose hard limits were all checked first; then those with evidence for every objective, "
            "then some, then none; then by weighted score (each objective normalized 0-1 among the eligible candidates)"
        ),
        notes=notes,
    )
    return {
        "interpretation": interpretation,
        "eligible_count": len(ordered),
        "candidates": candidates,
        "pareto_front": [s.offering.id for s in ordered if s.offering.id in front],
        "fallback_chain": [s.offering.id for s in ordered[1:3]],
        "excluded": excluded,
    }


def run_selection(db: Session, req: SelectRequest, channel: str) -> SelectResponse:
    """Selects, logs the selection (inputs, answer and exclusions) and
    returns the contract's response. Shared by REST and MCP."""
    result = select_offerings(db, req)
    excluded = [
        ExclusionOut(offering_id=e.offering.id, provider_name=e.provider_name, model_name=e.model_name, reason=e.reason)
        for e in result["excluded"]
    ]
    log = RecommendationLog(
        request={**req.model_dump(mode="json"), "channel": channel},
        candidates=[c.model_dump(mode="json") for c in result["candidates"]],
        excluded=[e.model_dump(mode="json") for e in excluded],
        ranking=[str(c.offering.id) for c in result["candidates"]],
        explanation={"contract": "select", "contract_version": req.contract_version, "capability_list_version": CAPABILITY_LIST_VERSION},
    )
    db.add(log)
    db.commit()
    db.refresh(log)
    return SelectResponse(
        capability_list_version=CAPABILITY_LIST_VERSION,
        selection_id=log.id,
        task=req.task,
        interpretation=result["interpretation"],
        cost_assumptions=req.workload,
        eligible_count=result["eligible_count"],
        candidates=result["candidates"],
        pareto_front=result["pareto_front"],
        fallback_chain=result["fallback_chain"],
        excluded_by_reason=dict(collections.Counter(_reason_group(e.reason) for e in excluded).most_common()),
        excluded=excluded,
    )
