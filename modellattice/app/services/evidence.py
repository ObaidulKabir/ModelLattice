"""Turning stored evidence ids into sources a caller can read."""
import uuid
from collections.abc import Iterable

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.capabilities import ORIGIN_OF_EVIDENCE_TYPE
from app.models.measurement import EvidenceSource
from app.schemas.evidence import EvidenceOut, SourceOut


def origin_of(evidence_type: str | None) -> str | None:
    origin = ORIGIN_OF_EVIDENCE_TYPE.get(evidence_type)
    return origin.value if origin else None


def evidence_out(e: EvidenceSource) -> EvidenceOut:
    return EvidenceOut(
        id=e.id, type=e.type, origin=origin_of(e.type), uri=e.uri, method=e.method, collected_at=e.collected_at,
        content_hash=e.content_hash, notes=e.notes,
    )


def sources_by_id(db: Session, ids: Iterable[uuid.UUID | None]) -> dict[uuid.UUID, SourceOut]:
    wanted = {i for i in ids if i is not None}
    if not wanted:
        return {}
    return {
        e.id: SourceOut(id=e.id, type=e.type, origin=origin_of(e.type), uri=e.uri, method=e.method, collected_at=e.collected_at)
        for e in db.execute(select(EvidenceSource).where(EvidenceSource.id.in_(wanted))).scalars()
    }
