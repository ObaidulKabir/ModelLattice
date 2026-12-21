"""Where a fact came from, in every response that returns one."""
import datetime as dt
import uuid

from pydantic import BaseModel


class SourceOut(BaseModel):
    """One piece of evidence. `origin` says who stands behind it:
    provider_declared, third_party_measured, modellattice_measured or
    modellattice_inferred. GET /v1/evidence/{id} returns the same record."""

    id: uuid.UUID | None = None
    type: str
    origin: str | None = None
    uri: str | None = None
    method: str | None = None
    collected_at: dt.datetime | None = None


class EvidenceOut(SourceOut):
    content_hash: str | None = None  # sha256 of what was read, when the source was a fetched document
    notes: str | None = None


class EndpointOut(BaseModel):
    """One company serving an offering (e.g. one of an OpenRouter listing's
    providers), as checked against the request."""

    route: str  # pass it as the host asks: see connection.request_options
    host: str | None = None
    quantization: str | None = None  # null = not published
    service_tier: str | None = None  # null = standard
    context_tokens: float | None = None
    max_output_tokens: int | None = None
    per_1k_tasks_usd: float | None = None
    pricing_age_hours: float | None = None
    uptime_1d_percent: float | None = None  # null = not published
    uptime_checked_at: dt.datetime | None = None
    unverified_constraints: list[str] = []
