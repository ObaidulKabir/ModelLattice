"""Shared alternatives resolution for GET /v1/alternatives and the MCP
get_alternatives tool, so the bidirectional-traversal logic (v0.1 Section
6.3) lives in exactly one place.
"""
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.catalog import Offering
from app.models.measurement import Measurement
from app.models.relationship import Relationship
from app.models.types import MeasurementStatus, SubjectType
from app.services.recommender import evaluate_offerings
from app.services.variants import is_batch_variant
from app.task_profiles import KNOWN_TASK_PROFILES

QUALITY_KEY = "task_quality_score"


def _representative_offering_id(db: Session, model_id: uuid.UUID) -> uuid.UUID | None:
    """A model-level relationship (e.g. a naming-convention tier edge)
    names a Model, which may expose several Offerings (different hosts,
    or free/paid tiers of the same host). Picks one to show: prefer a
    generally-available offering that isn't batch-only, else any."""
    rows = db.execute(select(Offering).where(Offering.model_id == model_id)).scalars().all()
    if not rows:
        return None
    callable_rows = [o for o in rows if not is_batch_variant(o)] or rows
    ga = [o for o in callable_rows if o.lifecycle == "generally_available"]
    return (ga or callable_rows)[0].id


def _evaluated_profiles(db: Session, offering_ids: list[uuid.UUID]) -> list[str]:
    """Task profiles any offering of these offerings' models has a quality
    score for."""
    models = select(Offering.model_id).where(Offering.id.in_(offering_ids))
    contexts = db.execute(
        select(Measurement.context)
        .join(Offering, Offering.id == Measurement.subject_id)
        .where(
            Measurement.subject_type == SubjectType.OFFERING.value, Measurement.attribute_key == QUALITY_KEY,
            Measurement.status == MeasurementStatus.SUPPORTED.value, Offering.model_id.in_(models),
        )
    ).scalars()
    found = {(ctx or {}).get("task_profile") for ctx in contexts}
    return [p for p in KNOWN_TASK_PROFILES if p in found]


def _quality(c) -> dict:
    return {
        "score": c.quality_score, "ci": list(c.quality_ci) if c.quality_ci else None,
        "sample_size": c.quality_sample_size, "maturity": c.quality_maturity,
        "scope": c.quality_scope, "eval_stale": c.eval_stale,
    }


def quality_by_task(db: Session, offering_ids: list[uuid.UUID]) -> dict[uuid.UUID, dict[str, dict]]:
    """Every task each offering has a quality score for: its own evaluation,
    else the same model's through another offering (`scope` says which), as
    recommendations rank on. Quality is measured per task, so there is no
    one score without a task."""
    out: dict[uuid.UUID, dict[str, dict]] = {oid: {} for oid in offering_ids}
    for profile in _evaluated_profiles(db, offering_ids) if offering_ids else []:
        for c in evaluate_offerings(db, offering_ids, profile):
            if c.quality_score is not None:
                out[c.offering.id][profile] = _quality(c)
    return out


def find_alternatives(db: Session, offering: Offering, task_profile: str | None = None) -> list[dict]:
    """Substitutes, tier up/down and lineage relationships for an
    offering. Looks both forward AND backward (v0.1 Section 6.3:
    "bidirectional navigation" - an edge A->B must be traversable from
    B's side too, using the reverse_profile, which is independently
    worded rather than assumed equivalent).

    Each target carries `quality_by_task`, every task it has a quality score
    for, and with a `task_profile` also `quality_score` for that task (null
    without one: quality is measured per task)."""
    subject_ids = {offering.id, offering.model_id}
    rels = (
        db.execute(
            select(Relationship).where(
                (Relationship.source_id.in_(subject_ids) | Relationship.target_id.in_(subject_ids)),
                Relationship.lifecycle_status == "active",
            )
        )
        .scalars()
        .all()
    )
    if not rels:
        return []

    resolved: list[tuple[Relationship, bool, uuid.UUID | None]] = []
    for r in rels:
        traversed_forward = r.source_id in subject_ids
        other_id = r.target_id if traversed_forward else r.source_id
        other_type = r.target_type if traversed_forward else r.source_type
        other_offering_id = other_id if other_type == "offering" else _representative_offering_id(db, other_id)
        resolved.append((r, traversed_forward, other_offering_id))

    target_ids = list(dict.fromkeys(oid for _, _, oid in resolved if oid))
    candidates_by_id = {c.offering.id: c for c in evaluate_offerings(db, target_ids, task_profile)}
    by_task = quality_by_task(db, target_ids)

    out = []
    for r, traversed_forward, other_offering_id in resolved:
        cand = candidates_by_id.get(other_offering_id) if other_offering_id else None
        out.append(
            {
                "relationship_type": r.type,
                "direction": "forward" if traversed_forward else "reverse",
                "confidence": r.confidence,
                "profile": r.forward_profile if traversed_forward else r.reverse_profile,
                "target_offering_id": other_offering_id if cand else None,
                "target": (
                    {
                        "provider_name": cand.provider_name,
                        "model_name": cand.model_name,
                        "est_cost_per_1k_tasks_usd": cand.cost_per_1k_tasks_usd,
                        "quality_task_profile": task_profile,
                        "quality_score": cand.quality_score,
                        "quality": _quality(cand) if task_profile and cand.quality_score is not None else None,
                        "quality_by_task": by_task.get(other_offering_id, {}),
                    }
                    if cand
                    else None
                ),
            }
        )
    return out
