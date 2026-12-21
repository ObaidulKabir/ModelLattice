"""Model, offering and evidence lookups shared by REST (GET /v1/models/{id},
/v1/offerings/{id}, /v1/evidence/{id}) and MCP (get_model, get_offering,
get_evidence), so the two never disagree. Every fact carries its source."""
import collections
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.connection_registry import connection_for
from app.models.catalog import Model, Offering
from app.models.measurement import EvidenceSource, Measurement
from app.models.pricing import PricePoint
from app.models.types import MeasurementStatus, PriceType, SubjectType
from app.schemas.catalog import (
    EndpointDetail,
    EvaluationOut,
    FactOut,
    ModelDetail,
    OfferingDetail,
    OfferingRefOut,
    PricePointOut,
)
from app.schemas.evidence import EvidenceOut
from app.schemas.recommend import ConnectionOut
from app.services.cost import current_price_rows, endpoint_prices
from app.services.evidence import evidence_out, sources_by_id
from app.services.ranking import _EPOCH

QUALITY_KEY = "task_quality_score"


def _newest_per_key(rows: list[Measurement]) -> list[Measurement]:
    """The newest row per (attribute, task profile); history stays in the table."""
    newest: dict[tuple, Measurement] = {}
    for m in sorted(rows, key=lambda m: m.observed_at or _EPOCH, reverse=True):
        newest.setdefault((m.attribute_key, (m.context or {}).get("task_profile")), m)
    return sorted(newest.values(), key=lambda m: (m.attribute_key, (m.context or {}).get("task_profile") or ""))


def _fact(m: Measurement, sources: dict) -> dict:
    value = m.value or {}
    usable = m.status == MeasurementStatus.SUPPORTED.value
    return dict(
        attribute_key=m.attribute_key, value=value.get("raw") if usable else None, status=m.status,
        task_profile=(m.context or {}).get("task_profile"), ci=value.get("ci") if usable else None,
        sample_size=m.sample_size, maturity=m.maturity, missing_reason=m.missing_reason,
        observed_at=m.observed_at, last_verified_at=m.last_verified_at or m.observed_at, source=sources.get(m.evidence_id),
        benchmark_run=(m.context or None) if (m.context or {}).get("benchmark") else None,
    )


def _offering_ref(o: Offering) -> OfferingRefOut:
    return OfferingRefOut(
        id=o.id, provider_name=o.provider.name, provider_model_name=o.provider_model_name, lifecycle=o.lifecycle,
        active_endpoints=sum(1 for d in o.deployments if d.is_endpoint and d.retired_at is None),
    )


def model_detail(db: Session, model_id: uuid.UUID) -> ModelDetail | None:
    model = db.execute(
        select(Model).where(Model.id == model_id).options(
            selectinload(Model.developer),
            selectinload(Model.offerings).selectinload(Offering.provider),
            selectinload(Model.offerings).selectinload(Offering.deployments),
        )
    ).scalar_one_or_none()
    if model is None:
        return None
    offerings = {o.id: o for o in model.offerings}
    model_rows = list(db.execute(select(Measurement).where(
        Measurement.subject_type == SubjectType.MODEL.value, Measurement.subject_id == model.id,
    )).scalars())
    eval_rows = list(db.execute(select(Measurement).where(
        Measurement.subject_type == SubjectType.OFFERING.value, Measurement.attribute_key == QUALITY_KEY,
        Measurement.subject_id.in_(list(offerings)),
    )).scalars()) if offerings else []

    # Per evaluation version, the offering's newest usable score with the most tasks.
    best: dict[str, Measurement] = {}
    by_offering = collections.defaultdict(list)
    for m in eval_rows:
        by_offering[m.subject_id].append(m)
    for rows in by_offering.values():
        for m in _newest_per_key(rows):
            profile = (m.context or {}).get("task_profile")
            if m.status != MeasurementStatus.SUPPORTED.value or profile is None:
                continue
            current = best.get(profile)
            if current is None or (m.sample_size or 0, m.observed_at or _EPOCH) > (current.sample_size or 0, current.observed_at or _EPOCH):
                best[profile] = m

    facts = _newest_per_key(model_rows)
    sources = sources_by_id(db, [m.evidence_id for m in facts] + [m.evidence_id for m in best.values()])
    return ModelDetail(
        id=model.id, name=model.canonical_name, developer=model.developer.name if model.developer else None,
        modalities=model.modalities or [],
        facts=[FactOut(**_fact(m, sources)) for m in facts],
        evaluations=[
            EvaluationOut(**_fact(m, sources), measured_on=_offering_ref(offerings[m.subject_id]))
            for _, m in sorted(best.items())
        ],
        offerings=[_offering_ref(o) for o in sorted(model.offerings, key=lambda o: (o.provider.name, o.provider_model_name))],
    )


def offering_detail(db: Session, offering_id: uuid.UUID) -> OfferingDetail | None:
    o = db.execute(
        select(Offering).where(Offering.id == offering_id).options(
            selectinload(Offering.model), selectinload(Offering.provider), selectinload(Offering.deployments),
        )
    ).scalar_one_or_none()
    if o is None:
        return None
    prices = current_price_rows(db, o.id)
    facts = _newest_per_key(list(db.execute(select(Measurement).where(
        Measurement.subject_type == SubjectType.OFFERING.value, Measurement.subject_id == o.id,
    )).scalars()))
    endpoints = sorted((d for d in o.deployments if d.is_endpoint and d.retired_at is None), key=lambda d: d.route)
    ep_prices = endpoint_prices(db, [d.id for d in endpoints])
    sources = sources_by_id(
        db,
        [p.source_evidence_id for p in prices] + [m.evidence_id for m in facts] + [d.source_evidence_id for d in endpoints],
    )

    def _amount(prices_of: dict, price_type: str) -> float | None:
        row = prices_of.get(price_type)
        return row.amount if row is not None else None

    connection = connection_for(o.provider.name, o.provider_model_name)
    return OfferingDetail(
        id=o.id, model_id=o.model_id, model_name=o.model.canonical_name, provider_name=o.provider.name,
        provider_model_name=o.provider_model_name, lifecycle=o.lifecycle, api_features=o.api_features or {},
        limits=o.limits or {},
        prices=[
            PricePointOut.model_validate(p).model_copy(update={"source": sources.get(p.source_evidence_id)})
            for p in sorted(prices, key=lambda p: p.price_type)
        ],
        facts=[FactOut(**_fact(m, sources)) for m in facts],
        endpoints=[
            EndpointDetail(
                id=d.id, route=d.route, host=d.host_name, quantization=d.quantization, service_tier=d.service_tier,
                status=d.status, context_tokens=d.context_tokens, max_output_tokens=d.max_output_tokens,
                features=d.features, input_per_1m_usd=_amount(ep_prices.get(d.id, {}), PriceType.INPUT_TOKEN.value),
                output_per_1m_usd=_amount(ep_prices.get(d.id, {}), PriceType.OUTPUT_TOKEN.value),
                uptime_1d_percent=d.uptime_1d,
                last_verified_at=d.last_verified_at, source=sources.get(d.source_evidence_id),
            )
            for d in endpoints
        ],
        retired_endpoints=sum(1 for d in o.deployments if d.is_endpoint and d.retired_at is not None),
        connection=ConnectionOut(**connection) if connection else None,
    )


def evidence_detail(db: Session, evidence_id: uuid.UUID) -> EvidenceOut | None:
    e = db.get(EvidenceSource, evidence_id)
    return evidence_out(e) if e is not None else None


def price_sources(db: Session, prices: list[PricePoint]) -> list[PricePointOut]:
    sources = sources_by_id(db, [p.source_evidence_id for p in prices])
    return [PricePointOut.model_validate(p).model_copy(update={"source": sources.get(p.source_evidence_id)}) for p in prices]
