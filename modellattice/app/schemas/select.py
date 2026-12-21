"""The agent selection contract, version 1 (POST /v1/select).

An agent describes its job and its limits; the answer is ranked model and
provider pairs with the evidence for each, a cost estimate for the stated
task size, the trade-offs, and how to connect. Requests are strict: a name
the contract doesn't know is refused with a 422 that says what is allowed.
Specification: docs/specs/agent-selection-contract-v1.md.
"""
import datetime as dt
import uuid
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.capabilities import CAPABILITY_BY_ID, DOMAIN_BY_ID
from app.schemas.evidence import EndpointOut, SourceOut  # noqa: F401  (SourceOut is part of this contract)
from app.schemas.recommend import (
    ConnectionOut,
    Exclusion,
    InputModality,
    OutputModality,
    QuantizationBits,
    SameModelEvaluation,
    Workload,
    _StrictRequest,
)

CONTRACT_VERSION = "1"
Residency = Literal["EU", "US", "APAC"]


class Requirements(_StrictRequest):
    input_modalities: list[InputModality] = Field(
        default_factory=list, description="every type you will send; 'file' means documents such as PDF",
    )
    output_modalities: list[OutputModality] = Field(default_factory=list, description="every type the model must produce")
    capabilities: list[str] = Field(default_factory=list, description="ids from GET /v1/capabilities")
    domains: list[str] = Field(
        default_factory=list, description="knowledge domains from GET /v1/capabilities, ranked on like graded capabilities",
    )

    @field_validator("capabilities")
    @classmethod
    def _known_capabilities(cls, value: list[str]) -> list[str]:
        unknown = [c for c in value if c not in CAPABILITY_BY_ID]
        if unknown:
            raise ValueError(
                f"unknown capability {', '.join(unknown)}; valid: {', '.join(CAPABILITY_BY_ID)}. "
                "What a model accepts or produces (image, audio, video, file) goes in input_modalities / output_modalities"
            )
        return list(dict.fromkeys(value))

    @field_validator("domains")
    @classmethod
    def _known_domains(cls, value: list[str]) -> list[str]:
        unknown = [d for d in value if d not in DOMAIN_BY_ID]
        if unknown:
            raise ValueError(
                f"unknown domain {', '.join(unknown)}; valid: {', '.join(DOMAIN_BY_ID)}. "
                "Only domains with published evidence are listed"
            )
        return list(dict.fromkeys(value))


class SelectConstraints(_StrictRequest):
    max_cost_per_task_usd: float | None = Field(default=None, gt=0)
    max_p95_latency_ms: int | None = Field(default=None, ge=1)
    min_context_tokens: int | None = Field(default=None, ge=1)
    data_residency: list[Residency] | None = None
    no_training_on_inputs: bool = False
    excluded_providers: list[str] = Field(default_factory=list)
    min_uptime_percent: float | None = Field(
        default=None, ge=0, le=100,
        description="per endpoint: share of requests that succeeded over the last day, as the host last published it",
    )
    min_quantization_bits: QuantizationBits | None = Field(
        default=None, description="per endpoint: e.g. 8 accepts fp8, int8 and 16-bit; 16 accepts only fp16, bf16 and fp32",
    )
    require_capability_evidence: bool = Field(
        default=False, description="exclude candidates with no evidence for a requested graded capability",
    )


class Preferences(_StrictRequest):
    """Relative weights of the three objectives. Only their ratios matter."""

    quality: float = Field(default=1.0, ge=0, description="the requested graded capabilities, equally shared")
    cost: float = Field(default=1.0, ge=0)
    latency: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def _something_to_rank_on(self):
        if self.quality == self.cost == self.latency == 0:
            raise ValueError("at least one preference weight must be above 0")
        return self


class SelectRequest(_StrictRequest):
    contract_version: Literal["1"] = CONTRACT_VERSION
    task: str | None = Field(default=None, max_length=500, description="free text, recorded with the selection, never interpreted")
    requirements: Requirements = Field(default_factory=Requirements)
    constraints: SelectConstraints = Field(default_factory=SelectConstraints)
    workload: Workload = Field(default_factory=Workload)
    preferences: Preferences = Field(default_factory=Preferences)
    include_free_variants: bool = False
    limit: int = Field(default=10, ge=1, le=50)


# ---------------------------------------------------------------- response


class CapabilityEvidence(BaseModel):
    capability: str
    status: str  # supported | not_evaluated | withdrawn | conflicting
    value: float | bool | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    ranked_on: float | None = None  # the number used for ranking: the interval's lower bound when there is one
    sample_size: int | None = None
    maturity: str | None = None
    evidence: str | None = None  # e.g. the evaluation profile and version used
    origin: str | None = None
    source: SourceOut | None = None
    observed_at: dt.datetime | None = None
    last_verified_at: dt.datetime | None = None
    freshness: str  # current | outdated | conflicting | withdrawn | unknown
    same_model_evaluation: SameModelEvaluation | None = None  # where it was measured, when scope is same_model
    # Whose evidence it is: "model" (a fact about the model, whoever serves
    # it), "this_offering", "same_model" (measured on another offering of the
    # model; ranked on, as quality belongs to the model) or null (none).
    scope: str | None = None


class CostOut(BaseModel):
    per_task_usd: float
    per_1k_tasks_usd: float
    pricing_age_hours: float | None = None
    breakdown: dict[str, float] = Field(default_factory=dict, description="per 1,000 tasks, by charge")
    long_context_tier: int | None = None  # the prompt size over which the prices used apply, when a tier applied


class ModelRef(BaseModel):
    id: uuid.UUID
    name: str
    developer: str | None = None


class OfferingRef(BaseModel):
    id: uuid.UUID
    provider: str
    provider_model_name: str
    lifecycle: str


class SelectCandidate(BaseModel):
    rank: int
    model: ModelRef
    offering: OfferingRef
    score: float | None = None  # weighted score over the objectives with evidence, 0..1
    coverage: float | None = None  # share of the requested weight that had evidence
    pareto_optimal: bool | None = None  # None when an objective is unknown for it
    capabilities: list[CapabilityEvidence]
    cost: CostOut | None = None
    p95_latency_ms: float | None = None
    context_tokens: float | None = None
    unverified_constraints: list[str]
    is_free_variant: bool
    why: list[str]
    connection: ConnectionOut | None = None
    pricing_source: SourceOut | None = None
    latency_source: SourceOut | None = None
    endpoints: list[EndpointOut] = Field(
        default_factory=list,
        description="the offering's endpoints that meet the request, best first; cost and context are the first one's",
    )


class ScoredOn(BaseModel):
    objective: str  # a capability id, "cost" or "latency"
    weight: float
    evidence: str
    candidates_with_evidence: int


class Interpretation(BaseModel):
    hard_requirements: list[str]
    scored_on: list[ScoredOn]
    ordering: str
    notes: list[str]


class SelectResponse(BaseModel):
    contract_version: str = CONTRACT_VERSION
    capability_list_version: str
    selection_id: uuid.UUID
    task: str | None = None
    interpretation: Interpretation
    cost_assumptions: Workload
    eligible_count: int
    candidates: list[SelectCandidate]
    pareto_front: list[uuid.UUID]
    fallback_chain: list[uuid.UUID]
    excluded_by_reason: dict[str, int]
    excluded: list[Exclusion]
