import datetime as dt
import uuid
from typing import Any

from pydantic import BaseModel, ConfigDict

from app.schemas.evidence import SourceOut
from app.schemas.recommend import ConnectionOut


class ProviderOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    name: str
    type: str


class ModelOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    family: str
    version: str | None
    modalities: list
    developer_id: uuid.UUID | None


class OfferingOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    model_id: uuid.UUID
    provider_id: uuid.UUID
    provider_model_name: str
    api_features: dict
    limits: dict
    lifecycle: str

    # denormalized for convenience in list views
    provider_name: str | None = None
    model_family: str | None = None
    model_version: str | None = None
    connection: ConnectionOut | None = None


class PricePointOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    price_type: str
    unit: str
    amount: float | None  # null unless state == "known" - never a sentinel standing in for "we don't know"
    state: str  # PriceState: "known" | "variable"
    currency: str
    effective_from: dt.datetime
    effective_to: dt.datetime | None
    last_verified_at: dt.datetime | None = None  # when a source last confirmed it, even if unchanged
    # Set on a long-context tier: the price applies to a request whose prompt
    # is strictly over this many tokens, in place of the base price.
    min_prompt_tokens: int | None = None
    source: SourceOut | None = None


class FactOut(BaseModel):
    """The newest value on file for one attribute, with where it came from."""

    attribute_key: str
    value: Any = None  # null when withdrawn, conflicting or unknown: read `status`
    status: str
    task_profile: str | None = None
    ci: list[float | None] | None = None
    sample_size: int | None = None
    maturity: str | None = None
    missing_reason: str | None = None
    observed_at: dt.datetime | None = None
    last_verified_at: dt.datetime | None = None
    source: SourceOut | None = None
    # For a third-party benchmark score: which run it came from (benchmark,
    # the source's model id and setting, standard error, run id).
    benchmark_run: dict | None = None


class OfferingRefOut(BaseModel):
    id: uuid.UUID
    provider_name: str
    provider_model_name: str
    lifecycle: str
    active_endpoints: int = 0


class EvaluationOut(FactOut):
    measured_on: OfferingRefOut  # the offering the model was called through


class ModelDetail(BaseModel):
    """What is known about a model, whoever serves it."""

    id: uuid.UUID
    name: str
    developer: str | None = None
    modalities: list
    facts: list[FactOut]  # stored on the model: third-party scores, parameter count, ...
    evaluations: list[EvaluationOut]  # ModelLattice's, per evaluation version: the one with the most tasks
    offerings: list[OfferingRefOut]


class EndpointDetail(BaseModel):
    id: uuid.UUID
    route: str
    host: str | None = None
    quantization: str | None = None
    service_tier: str | None = None
    status: int | None = None
    context_tokens: int | None = None
    max_output_tokens: int | None = None
    features: dict | None = None
    input_per_1m_usd: float | None = None
    output_per_1m_usd: float | None = None
    uptime_1d_percent: float | None = None  # as of last_verified_at; null = not published
    last_verified_at: dt.datetime | None = None
    source: SourceOut | None = None


class OfferingDetail(BaseModel):
    """One provider's offering of a model: price, limits, facts measured
    on it, and the companies (endpoints) that serve it."""

    id: uuid.UUID
    model_id: uuid.UUID
    model_name: str
    provider_name: str
    provider_model_name: str
    lifecycle: str
    api_features: dict
    limits: dict
    prices: list[PricePointOut]
    facts: list[FactOut]
    endpoints: list[EndpointDetail]
    retired_endpoints: int = 0  # no longer listed by the host; kept on file, never routed to
    connection: ConnectionOut | None = None
