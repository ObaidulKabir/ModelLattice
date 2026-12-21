"""POST /v1/recommend (v0.2 Section 8.1-8.2).

Every call is written to recommendation_log before the response is
returned, so recommendations are auditable regardless of whether the
client later reports an outcome (v0.2 Section 10, neutrality safeguard).
"""
import dataclasses
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db import get_db
from app.models.decision import RecommendationLog
from app.schemas.evidence import EndpointOut
from app.schemas.recommend import (
    Exclusion as ExclusionOut,
)
from app.schemas.recommend import (
    ConnectionOut,
    DimensionScoreOut,
    Freshness,
    QualityEstimate,
    Recommendation,
    RecommendRequest,
    RecommendResponse,
    Workload,
)
from app.services.evidence import sources_by_id
from app.services.ranking import DimensionWeight, RankingError, resolve_dimension, validate_mode
from app.services.recommender import build_recommendation
from app.task_profiles import UnknownTaskProfile, validate_task_profile

router = APIRouter(prefix="/v1", tags=["recommend"])


@router.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest, db: Session = Depends(get_db)):
    try:
        validate_task_profile(req.task_profile, allow_none=False)
    except UnknownTaskProfile as e:
        raise HTTPException(status_code=422, detail=str(e))
    exclude = {req.current_offering} if req.current_offering else set()

    dimensions = None
    if req.policy == "capability_weighted":
        if not req.dimensions:
            raise HTTPException(status_code=422, detail="policy 'capability_weighted' requires at least one entry in `dimensions`")
        try:
            validate_mode(req.mode)
            for d in req.dimensions:
                resolve_dimension(d.attribute_key)
        except RankingError as e:
            raise HTTPException(status_code=422, detail=str(e))
        dimensions = [DimensionWeight(d.attribute_key, d.weight) for d in req.dimensions]

    result = build_recommendation(
        db=db,
        task_profile=req.task_profile,
        policy=req.policy,
        constraints=req.constraints,
        exclude_offering_ids=exclude,
        dimensions=dimensions,
        mode=req.mode,
        include_free_variants=req.include_free_variants,
        workload=req.workload,
    )

    sources = sources_by_id(db, [
        evidence_id for c in result.candidates
        for evidence_id in (
            c.quality_evidence_id, c.pricing_evidence_id, c.latency_evidence_id, *(s.evidence_id for s in c.capability_scores),
        )
    ])
    recs = []
    for i, c in enumerate(result.candidates, start=1):
        recs.append(
            Recommendation(
                rank=i,
                offering_id=c.offering.id,
                provider_name=c.provider_name,
                model_name=c.model_name,
                est_cost_per_1k_tasks_usd=c.cost_per_1k_tasks_usd,
                quality=QualityEstimate(
                    score=c.quality_score,
                    ci_low=c.quality_ci[0],
                    ci_high=c.quality_ci[1],
                    maturity=c.quality_maturity,
                    sample_size=c.quality_sample_size,
                    status="evaluated" if c.quality_score is not None else "not_evaluated",
                    same_model_evaluation=c.same_model.as_dict() if c.same_model else None,
                    scope=c.quality_scope,
                    source=sources.get(c.quality_evidence_id),
                ),
                why=c.why,
                unverified_constraints=c.unverified,
                evidence=c.evidence,
                freshness=Freshness(
                    pricing_age_hours=c.pricing_age_hours, eval_age_days=c.eval_age_days, eval_stale=c.eval_stale,
                ),
                is_free_variant=c.is_free_variant,
                capability_scores=[
                    DimensionScoreOut(**dataclasses.asdict(s), source=sources.get(s.evidence_id)) for s in c.capability_scores
                ],
                coverage=c.coverage,
                connection=ConnectionOut(**c.connection) if c.connection else None,
                pricing_source=sources.get(c.pricing_evidence_id),
                p95_latency_ms=c.p95_latency_ms,
                cost_breakdown=c.cost_breakdown,
                long_context_tier=c.long_context_tier,
                latency_source=sources.get(c.latency_evidence_id),
                endpoints=[EndpointOut(**e.as_dict()) for e in c.endpoints],
            )
        )

    excluded_out = [
        ExclusionOut(
            offering_id=e.offering.id, provider_name=e.provider_name, model_name=e.model_name, reason=e.reason
        )
        for e in result.excluded
    ]

    log = RecommendationLog(
        tenant_id=req.tenant_id,
        request=req.model_dump(mode="json"),
        candidates=[r.model_dump(mode="json") for r in recs],
        excluded=[e.model_dump(mode="json") for e in excluded_out],
        ranking=[str(r.offering_id) for r in recs],
        explanation={"policy": req.policy, "task_profile": req.task_profile},
    )
    db.add(log)
    db.commit()
    db.refresh(log)

    return RecommendResponse(
        recommendation_id=log.id,
        task_profile=req.task_profile,
        policy=req.policy,
        cost_assumptions=req.workload or Workload(),
        recommendations=recs,
        excluded=excluded_out,
        fallback_chain=result.fallback_chain,
    )


@router.post("/recommend/{recommendation_id}/accept")
def mark_accepted(recommendation_id: uuid.UUID, accepted: bool, db: Session = Depends(get_db)):
    """Lets the calling orchestrator confirm whether it actually used the
    top recommendation, closing the loop on the audit log (v0.2 Section 14,
    recommendation acceptance)."""
    log = db.get(RecommendationLog, recommendation_id)
    if log is None:
        return {"error": "not found"}
    log.accepted = accepted
    db.commit()
    return {"recommendation_id": recommendation_id, "accepted": accepted}
