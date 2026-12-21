"""ModelLattice MCP server (v0.2 Section 8.3): the agent-native channel.

Tools call the same service layer as the REST API directly (no HTTP hop),
so behavior never drifts between the two surfaces. Run with:

    .venv/Scripts/python.exe -m mcp_server.server

and point an MCP-capable client (Claude Desktop, an agent framework) at it
over stdio.
"""
import dataclasses
import datetime as dt
import uuid

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import ValidationError

from app.connection_registry import connection_for
from app.db import SessionLocal
from app.models.decision import RecommendationLog
from app.models.feedback import FeedbackEvent
from app.capabilities import capability_list
from app.schemas.recommend import Feature, InputModality, OutputModality, PolicyName, RecommendRequest, Workload
from app.schemas.select import SelectRequest
from app.services.details import evidence_detail, model_detail, offering_detail
from app.services.evidence import sources_by_id
from app.services.selector import run_selection
from app.services.cost import estimate_cost_per_1k_tasks
from app.services.ranking import COST_KEY, DimensionWeight, RankingError, rank_offerings, rank_sort_key, resolve_dimension, validate_mode
from app.services.recommender import build_recommendation, evaluate_offerings
from app.task_profiles import UnknownTaskProfile, validate_task_profile


class StrictFastMCP(FastMCP):
    """FastMCP silently drops arguments a tool doesn't have. Here that would
    drop an agent's limit (e.g. a misspelt `min_context_tokens`) and answer
    as if it had been applied, so unknown arguments are refused by name."""

    async def call_tool(self, name, arguments):
        tool = next((t for t in await self.list_tools() if t.name == name), None)
        if tool is not None:
            valid = tool.inputSchema.get("properties", {})
            unknown = sorted(set(arguments or {}) - set(valid))
            if unknown:
                raise ToolError(f"unknown argument(s) for {name}: {', '.join(unknown)}; valid: {', '.join(valid)}")
        return await super().call_tool(name, arguments)


def _plain(value):
    """UUIDs and datetimes as strings, for a tool's JSON answer."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, dt.datetime):
        return value.isoformat()
    return str(value) if isinstance(value, uuid.UUID) else value


mcp = StrictFastMCP("modellattice")


@mcp.tool()
def find_models(provider: str | None = None, requires_tool_calling: bool = False) -> list[dict]:
    """Search the catalog of tracked offerings, optionally filtered by
    provider name or a requirement for tool/function calling support.
    Each result carries `connection`: what a caller needs to call that
    offering's provider DIRECTLY with its OWN API key - null when the
    provider has no connection info on file, or the listing accepts only
    batch jobs (see app/connection_registry.py)."""
    db = SessionLocal()
    try:
        from sqlalchemy import select
        from sqlalchemy.orm import selectinload

        from app.models.catalog import Offering

        stmt = select(Offering).options(selectinload(Offering.model), selectinload(Offering.provider))
        out = []
        for o in db.execute(stmt).scalars().all():
            if provider and o.provider.name.lower() != provider.lower():
                continue
            if requires_tool_calling and not (o.api_features or {}).get("tool_calling"):
                continue
            out.append(
                {
                    "offering_id": str(o.id),
                    "provider_name": o.provider.name,
                    "model_name": o.model.canonical_name,
                    "lifecycle": o.lifecycle,
                    "api_features": o.api_features,
                    "connection": connection_for(o.provider.name, o.provider_model_name),
                }
            )
        return out
    finally:
        db.close()


@mcp.tool()
def get_connection_info(offering_id: str) -> dict:
    """What a caller needs to call this offering's provider DIRECTLY,
    using the caller's OWN API key: the base URL, the exact model
    identifier to pass, and the auth scheme that provider expects.
    ModelLattice never makes this call itself and never holds or asks
    for the caller's key - connection info only (see
    app/connection_registry.py). Returns `connection: null` when the
    offering's provider has no connection info on file or the listing
    accepts only batch jobs, never a guessed URL. The address makes no
    promise about where data is processed: for that, call recommend_model
    with `data_residency`, which returns regional addresses."""
    db = SessionLocal()
    try:
        from sqlalchemy import select
        from sqlalchemy.orm import selectinload

        from app.models.catalog import Offering

        offering = db.execute(
            select(Offering).where(Offering.id == uuid.UUID(offering_id)).options(selectinload(Offering.provider))
        ).scalar_one_or_none()
        if offering is None:
            return {"error": "offering not found"}
        return {
            "offering_id": offering_id,
            "provider_name": offering.provider.name,
            "connection": connection_for(offering.provider.name, offering.provider_model_name),
        }
    finally:
        db.close()


@mcp.tool()
def recommend_model(
    task_profile: str,
    policy: PolicyName = "balanced",
    max_cost_per_1k_tasks_usd: float | None = None,
    max_p95_latency_ms: int | None = None,
    data_residency: list[str] | None = None,
    no_training_on_inputs: bool = False,
    requires: list[Feature] | None = None,
    current_offering_id: str | None = None,
    dimensions: list[dict] | None = None,
    mode: str = "relative",
    include_free_variants: bool = False,
    min_context_tokens: int | None = None,
    input_modalities: list[InputModality] | None = None,
    output_modalities: list[OutputModality] | None = None,
    excluded_providers: list[str] | None = None,
    avg_input_tokens: int | None = None,
    avg_output_tokens: int | None = None,
    min_uptime_percent: float | None = None,
    min_quantization_bits: int | None = None,
    avg_reasoning_tokens: int | None = None,
    cached_input_share: float | None = None,
    avg_audio_input_tokens: int | None = None,
    avg_audio_output_tokens: int | None = None,
    requests_per_task: int | None = None,
    web_searches_per_task: int | None = None,
) -> dict:
    """Get a ranked, explainable model recommendation for a task, under
    the given constraints. State every hard limit you have: an argument or
    value this tool doesn't know is an error, never ignored. A limit with
    no evidence to check it against is listed in that recommendation's
    `unverified_constraints`; treat it as unknown, not as met.
    `input_modalities` are the types you will send ('file' for documents
    such as PDF). Pass `avg_input_tokens`/`avg_output_tokens` for your
    typical task, or costs assume 500/300 (see `cost_assumptions`). Also
    `avg_reasoning_tokens`, `cached_input_share` (0-1),
    `avg_audio_input_tokens`/`avg_audio_output_tokens`, `requests_per_task`
    and `web_searches_per_task` when they apply: each published charge is
    counted (`cost_breakdown`), and one with no price on file makes the cost
    unknown. Images, video and files aren't costed; `why` says so.
    `task_profile` must be one of the measured
    profiles (structured-extraction@1, code-edit@1, tool-use-agent@1,
    rag-qa@1, summarization@1, translation-en-bn@1 for English to Bangla,
    or the same at @2); any other returns an error rather than a
    different profile's scores. Quality comes with `ci_low`/`ci_high`
    (95% Wilson), `sample_size` and `maturity` (S3 needs 30+ scored
    tasks; smaller samples are S2) - read the interval, not just the
    score - plus `eval_age_days`/`eval_stale` (stale after 14 days).
    ':free' variants are excluded (listed under `excluded`) unless
    `include_free_variants` is true. Mirrors POST /v1/recommend, including
    policy="capability_weighted": pass `dimensions` as
    `[{"attribute_key": "intelligence_index", "weight": 2.0}, ...]`
    (a rankable UMIM dimension such as "task_quality_score", or
    "cost_per_1k_tasks_usd") and `mode` as "relative" (normalized within the
    candidates) or "absolute" (percentile vs the whole catalog, only
    meaningful with `dimensions`). Each recommendation also carries
    `connection`: what a caller needs to call that offering's provider
    DIRECTLY with its OWN API key - ModelLattice never makes the call
    itself (see app/connection_registry.py). With `data_residency` it is
    the provider's regional address instead."""
    try:
        validate_task_profile(task_profile, allow_none=False)
        sizes = {
            "avg_input_tokens": avg_input_tokens, "avg_output_tokens": avg_output_tokens,
            "avg_reasoning_tokens": avg_reasoning_tokens, "cached_input_share": cached_input_share,
            "avg_audio_input_tokens": avg_audio_input_tokens, "avg_audio_output_tokens": avg_audio_output_tokens,
            "requests_per_task": requests_per_task, "web_searches_per_task": web_searches_per_task,
        }
        workload = {k: v for k, v in sizes.items() if v is not None} or None
        # The REST request model, so that both surfaces refuse the same things.
        req = RecommendRequest(
            task_profile=task_profile, policy=policy, mode=mode, dimensions=dimensions or [], workload=workload,
            include_free_variants=include_free_variants, current_offering=current_offering_id,
            constraints={
                "max_cost_per_1k_tasks_usd": max_cost_per_1k_tasks_usd, "max_p95_latency_ms": max_p95_latency_ms,
                "min_context_tokens": min_context_tokens, "input_modalities": input_modalities or [],
                "output_modalities": output_modalities or [], "data_residency": data_residency,
                "no_training_on_inputs": no_training_on_inputs or None, "requires": requires or [],
                "excluded_providers": excluded_providers or [],
                "min_uptime_percent": min_uptime_percent, "min_quantization_bits": min_quantization_bits,
            },
        )
    except UnknownTaskProfile as e:
        return {"error": str(e)}
    except ValidationError as e:
        return {"error": "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())}
    db = SessionLocal()
    try:
        exclude = {req.current_offering} if req.current_offering else set()

        weights = None
        if req.policy == "capability_weighted":
            if not req.dimensions:
                return {"error": "policy 'capability_weighted' requires at least one entry in `dimensions`"}
            try:
                for d in req.dimensions:
                    resolve_dimension(d.attribute_key)
            except RankingError as e:
                return {"error": str(e)}
            weights = [DimensionWeight(d.attribute_key, d.weight) for d in req.dimensions]

        result = build_recommendation(
            db, req.task_profile, req.policy, req.constraints, exclude, dimensions=weights, mode=req.mode,
            include_free_variants=req.include_free_variants, workload=req.workload,
        )

        log = RecommendationLog(
            request={**req.model_dump(mode="json"), "channel": "mcp"},
            candidates=[{"offering_id": str(c.offering.id)} for c in result.candidates],
            excluded=[{"offering_id": str(e.offering.id), "reason": e.reason} for e in result.excluded],
            ranking=[str(c.offering.id) for c in result.candidates],
            explanation={"policy": policy, "task_profile": task_profile},
        )
        db.add(log)
        db.commit()
        db.refresh(log)
        sources = sources_by_id(db, [
            evidence_id for c in result.candidates
            for evidence_id in (
            c.quality_evidence_id, c.pricing_evidence_id, c.latency_evidence_id, *(s.evidence_id for s in c.capability_scores),
        )
        ])

        def _source(evidence_id):
            return sources[evidence_id].model_dump(mode="json") if evidence_id in sources else None

        return {
            "recommendation_id": str(log.id),
            "cost_assumptions": (req.workload or Workload()).model_dump(),
            "recommendations": [
                {
                    "rank": i,
                    "offering_id": str(c.offering.id),
                    "provider_name": c.provider_name,
                    "model_name": c.model_name,
                    "est_cost_per_1k_tasks_usd": c.cost_per_1k_tasks_usd,
                    "quality_score": c.quality_score,
                    "ci_low": c.quality_ci[0],
                    "ci_high": c.quality_ci[1],
                    "sample_size": c.quality_sample_size,
                    "maturity": c.quality_maturity,
                    "quality_status": "evaluated" if c.quality_score is not None else "not_evaluated",
                    "same_model_evaluation": _plain(c.same_model.as_dict()) if c.same_model else None,
                    "quality_scope": c.quality_scope,
                    "quality_source": _source(c.quality_evidence_id),
                    "eval_age_days": c.eval_age_days,
                    "eval_stale": c.eval_stale,
                    "is_free_variant": c.is_free_variant,
                    "why": c.why,
                    "unverified_constraints": c.unverified,
                    "evidence": c.evidence,
                    "connection": c.connection,
                    "pricing_source": _source(c.pricing_evidence_id),
                    "p95_latency_ms": c.p95_latency_ms,
                    "cost_breakdown": c.cost_breakdown,
                    "long_context_tier": c.long_context_tier,
                    "latency_source": _source(c.latency_evidence_id),
                    "endpoints": [_plain(e.as_dict()) for e in c.endpoints],
                    "capability_scores": [
                        {**_plain({k: v for k, v in dataclasses.asdict(s).items() if k != "evidence_id"}), "source": _source(s.evidence_id)}
                        for s in c.capability_scores
                    ],
                    "coverage": c.coverage,
                }
                for i, c in enumerate(result.candidates, start=1)
            ],
            "excluded": [
                {"offering_id": str(e.offering.id), "provider_name": e.provider_name, "reason": e.reason}
                for e in result.excluded
            ],
            "fallback_chain": [str(x) for x in result.fallback_chain],
        }
    finally:
        db.close()


@mcp.tool()
def compare_models(
    offering_ids: list[str], task_profile: str | None = None,
    dimensions: list[dict] | None = None, mode: str = "relative",
) -> list[dict]:
    """Compare named offerings on cost and quality for a task profile.
    Mirrors GET /v1/compare. Optionally rank them by one or more
    dimensions: pass `dimensions` as `[{"attribute_key":
    "intelligence_index", "weight": 1.0}, ...]` (a rankable UMIM
    dimension, or "cost_per_1k_tasks_usd") and `mode` as "relative"
    (normalized within these offerings) or "absolute" (percentile vs the
    whole catalog) - adds `rank`/`composite_score`/`coverage`/
    `capability_scores` to each result. Each result also carries
    `connection`: what a caller needs to call that offering's provider
    DIRECTLY with its OWN API key (see app/connection_registry.py).
    `task_profile`, when given, must be a measured profile (see
    recommend_model); quality is never borrowed from another profile."""
    try:
        validate_task_profile(task_profile)
    except UnknownTaskProfile as e:
        return [{"error": str(e)}]
    db = SessionLocal()
    try:
        ids = [uuid.UUID(x) for x in offering_ids]
        candidates = evaluate_offerings(db, ids, task_profile)
        if not candidates:
            return []

        rows = {
            c.offering.id: {
                "offering_id": str(c.offering.id),
                "provider_name": c.provider_name,
                "model_name": c.model_name,
                "est_cost_per_1k_tasks_usd": c.cost_per_1k_tasks_usd,
                "quality_score": c.quality_score,
                "ci_low": c.quality_ci[0],
                "ci_high": c.quality_ci[1],
                "sample_size": c.quality_sample_size,
                "maturity": c.quality_maturity,
                "eval_age_days": c.eval_age_days,
                "eval_stale": c.eval_stale,
                "is_free_variant": c.is_free_variant,
                "same_model_evaluation": _plain(c.same_model.as_dict()) if c.same_model else None,
                "quality_scope": c.quality_scope,
                "evidence": c.evidence,
                "connection": c.connection,
            }
            for c in candidates
        }
        if not dimensions:
            return list(rows.values())

        try:
            validate_mode(mode)
            for d in dimensions:
                resolve_dimension(d["attribute_key"])
            weights = [DimensionWeight(d["attribute_key"], d.get("weight", 1.0)) for d in dimensions]
            ranked = rank_offerings(
                db, [c.offering for c in candidates], weights, mode, task_profile=task_profile,
                precomputed_values={COST_KEY: {c.offering.id: c.cost_per_1k_tasks_usd for c in candidates}},
            )
        except RankingError as e:
            return [{"error": str(e)}]

        ordered_ids = sorted(rows, key=lambda oid: rank_sort_key(ranked[oid]))
        out = []
        for position, oid in enumerate(ordered_ids, start=1):
            r = ranked[oid]
            out.append(
                {
                    **rows[oid], "rank": position, "mode": mode, "composite_score": r.composite_score,
                    "coverage": r.coverage,
                    "capability_scores": [_plain(dataclasses.asdict(s)) for s in r.dimension_scores],
                }
            )
        return out
    finally:
        db.close()


@mcp.tool()
def estimate_cost(offering_id: str, avg_input_tokens: int = 500, avg_output_tokens: int = 300) -> dict:
    """Estimate the cost per 1,000 tasks for an offering given an average
    input/output token workload (a per-request fee on file is included).
    For reasoning, caching, audio or web searches use recommend_model or
    select_models, which take the whole task size."""
    db = SessionLocal()
    try:
        cost, age_hours = estimate_cost_per_1k_tasks(db, uuid.UUID(offering_id), avg_input_tokens, avg_output_tokens)
        if cost is None:
            return {"offering_id": offering_id, "error": "pricing incomplete for this offering"}
        return {"offering_id": offering_id, "est_cost_per_1k_tasks_usd": cost, "pricing_age_hours": age_hours}
    finally:
        db.close()


@mcp.tool()
def get_alternatives(offering_id: str, task_profile: str | None = None) -> dict:
    """Find fallback, upgrade, downgrade or lateral substitute offerings
    for a given offering, via the relationship graph (UMRG v0). Traverses
    both directions of a relationship edge (v0.1 Section 6.3) - shares
    app/services/alternatives.py with GET /v1/alternatives, so both
    surfaces behave identically. Each alternative lists its cost and
    `quality_by_task` (every task it has a quality score for); pass
    `task_profile` to also get `quality_score` for that one task."""
    try:
        validate_task_profile(task_profile)
    except UnknownTaskProfile as e:
        return {"error": str(e)}
    db = SessionLocal()
    try:
        from app.models.catalog import Offering
        from app.services.alternatives import find_alternatives

        offering = db.get(Offering, uuid.UUID(offering_id))
        if offering is None:
            return {"offering_id": offering_id, "error": "offering not found"}
        alts = find_alternatives(db, offering, task_profile)
        return {
            "offering_id": offering_id,
            "alternatives": [
                {
                    "relationship_type": a["relationship_type"],
                    "direction": a["direction"],
                    "confidence": a["confidence"],
                    "target_offering_id": str(a["target_offering_id"]) if a["target_offering_id"] else None,
                    "provider_name": a["target"]["provider_name"] if a["target"] else None,
                    "model_name": a["target"]["model_name"] if a["target"] else None,
                    "est_cost_per_1k_tasks_usd": a["target"]["est_cost_per_1k_tasks_usd"] if a["target"] else None,
                    "quality_score": a["target"]["quality_score"] if a["target"] else None,
                    "quality_by_task": a["target"]["quality_by_task"] if a["target"] else {},
                    "profile": a["profile"],
                }
                for a in alts
            ],
        }
    finally:
        db.close()


@mcp.tool()
def report_outcome(
    tenant_id: str,
    source_type: str,
    offering_id: str | None = None,
    observations: dict | None = None,
    rating: int | None = None,
    recommendation_id: str | None = None,
) -> dict:
    """Report a task outcome as UMFR feedback (metadata only - never pass
    raw prompts or responses in `observations`)."""
    db = SessionLocal()
    try:
        event = FeedbackEvent(
            tenant_id=tenant_id,
            source_type=source_type,
            offering_id=uuid.UUID(offering_id) if offering_id else None,
            observations=observations or {},
            rating=rating,
            recommendation_id=uuid.UUID(recommendation_id) if recommendation_id else None,
            event_time=dt.datetime.now(dt.timezone.utc),
        )
        db.add(event)
        db.commit()
        db.refresh(event)
        return {"feedback_id": str(event.id), "ingested_at": event.ingested_at.isoformat()}
    finally:
        db.close()


@mcp.tool()
def check_regression(
    offering_id: str, task_profile: str | None = None, window_minutes: int | None = None, source: str = "both",
) -> dict:
    """Check an offering for a latency or error-rate regression (v0.2
    Section 12, week 10): compares the most recent window of real
    evidence (eval history and/or UMFR feedback) against the window
    before it. Returns insufficient_data rather than a guess when either
    window is too thin."""
    db = SessionLocal()
    try:
        from app.monitoring.regression import check_regression as _check

        window = dt.timedelta(minutes=window_minutes) if window_minutes else dt.timedelta(days=7)
        result = _check(db, uuid.UUID(offering_id), task_profile=task_profile, window=window, source=source)
        return {
            "offering_id": offering_id,
            "baseline": {"n": result.baseline.n, "mean_latency_ms": result.baseline.mean_latency_ms, "error_rate": result.baseline.error_rate},
            "recent": {"n": result.recent.n, "mean_latency_ms": result.recent.mean_latency_ms, "error_rate": result.recent.error_rate},
            "latency_regression": result.latency_regression,
            "error_rate_regression": result.error_rate_regression,
            "insufficient_data": result.insufficient_data,
            "reasons": result.reasons,
        }
    finally:
        db.close()


def _lookup(fn, raw_id: str, what: str) -> dict:
    try:
        key = uuid.UUID(raw_id)
    except ValueError:
        return {"error": f"{what}_id is not a valid id: {raw_id!r}"}
    db = SessionLocal()
    try:
        found = fn(db, key)
        return found.model_dump(mode="json") if found is not None else {"error": f"{what} not found"}
    finally:
        db.close()


@mcp.tool()
def get_model(model_id: str) -> dict:
    """What is known about one model, whoever serves it (same as GET
    /v1/models/{id}): facts about the model itself such as third-party
    scores, ModelLattice evaluations with the offering each was measured
    through, and its offerings. Every fact names its source."""
    return _lookup(model_detail, model_id, "model")


@mcp.tool()
def get_offering(offering_id: str) -> dict:
    """One offering (same as GET /v1/offerings/{id}): its prices, facts
    measured on it, the companies (endpoints) serving it with their own
    price, limits, quantization and features, and its connection. Every
    fact names its source."""
    return _lookup(offering_detail, offering_id, "offering")


@mcp.tool()
def get_evidence(evidence_id: str) -> dict:
    """One source (same as GET /v1/evidence/{id}): its type, origin
    (provider_declared, third_party_measured, modellattice_measured or
    modellattice_inferred), where it was read and how."""
    return _lookup(evidence_detail, evidence_id, "evidence")


@mcp.tool()
def list_capabilities() -> dict:
    """The capability list for select_models: the capability ids it accepts,
    whether each is a yes/no requirement or a graded score, and the evidence
    behind each; and the knowledge domains (mathematics, science, law,
    medicine, ...) it accepts in `domains`, each with the published score it
    ranks on."""
    return capability_list()


@mcp.tool()
def select_models(
    task: str | None = None,
    input_modalities: list[InputModality] | None = None,
    output_modalities: list[OutputModality] | None = None,
    capabilities: list[str] | None = None,
    domains: list[str] | None = None,
    max_cost_per_task_usd: float | None = None,
    max_p95_latency_ms: int | None = None,
    min_context_tokens: int | None = None,
    data_residency: list[str] | None = None,
    no_training_on_inputs: bool = False,
    excluded_providers: list[str] | None = None,
    require_capability_evidence: bool = False,
    avg_input_tokens: int = 500,
    avg_output_tokens: int = 300,
    quality_weight: float = 1.0,
    cost_weight: float = 1.0,
    latency_weight: float = 0.0,
    include_free_variants: bool = False,
    limit: int = 10,
    min_uptime_percent: float | None = None,
    min_quantization_bits: int | None = None,
    avg_reasoning_tokens: int | None = None,
    cached_input_share: float | None = None,
    avg_audio_input_tokens: int | None = None,
    avg_audio_output_tokens: int | None = None,
    requests_per_task: int | None = None,
    web_searches_per_task: int | None = None,
) -> dict:
    """Choose a model and provider for a job (selection contract v1, the same
    as POST /v1/select). Describe what you will send (`input_modalities`,
    'file' for documents such as PDF), what you need back, the `capabilities`
    you need (ids from list_capabilities), any knowledge `domains` (also from
    list_capabilities; ranked on a published score at the model's best
    setting, never proof of fitness for clinical or legal decisions), your
    typical task size (tokens,
    plus reasoning, cached share, audio, requests and web searches per task
    when they apply) and your limits. Returns ranked candidates, each with
    the evidence for every requested capability (origin, source, dates,
    freshness), cost per task with its breakdown by charge, trade-offs and a `connection` to call the provider directly with your own
    key. A limit with no evidence to check it is listed in
    `unverified_constraints`: treat it as unknown, not as met. Anything this
    tool doesn't understand is an error, never ignored."""
    try:
        req = SelectRequest(
            task=task,
            requirements={
                "input_modalities": input_modalities or [], "output_modalities": output_modalities or [],
                "capabilities": capabilities or [], "domains": domains or [],
            },
            constraints={
                "max_cost_per_task_usd": max_cost_per_task_usd, "max_p95_latency_ms": max_p95_latency_ms,
                "min_context_tokens": min_context_tokens, "data_residency": data_residency,
                "no_training_on_inputs": no_training_on_inputs, "excluded_providers": excluded_providers or [],
                "require_capability_evidence": require_capability_evidence,
                "min_uptime_percent": min_uptime_percent, "min_quantization_bits": min_quantization_bits,
            },
            workload={
                "avg_input_tokens": avg_input_tokens, "avg_output_tokens": avg_output_tokens,
                **{k: v for k, v in {
                    "avg_reasoning_tokens": avg_reasoning_tokens, "cached_input_share": cached_input_share,
                    "avg_audio_input_tokens": avg_audio_input_tokens, "avg_audio_output_tokens": avg_audio_output_tokens,
                    "requests_per_task": requests_per_task, "web_searches_per_task": web_searches_per_task,
                }.items() if v is not None},
            },
            preferences={"quality": quality_weight, "cost": cost_weight, "latency": latency_weight},
            include_free_variants=include_free_variants, limit=limit,
        )
    except ValidationError as e:
        return {"error": "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())}
    db = SessionLocal()
    try:
        return run_selection(db, req, channel="mcp").model_dump(mode="json")
    finally:
        db.close()


if __name__ == "__main__":
    mcp.run()
