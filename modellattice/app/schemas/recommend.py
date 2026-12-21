"""Request/response contracts for POST /v1/recommend, matching the example
exchange in v0.2 Section 8.2.

Requests are strict: a field, feature, modality or policy this version
doesn't know is refused with a 422 that names it. Ignoring it would return
models that break a requirement the caller believes was applied.
"""
import datetime as dt
import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.evidence import EndpointOut, SourceOut

# Yes/no features that a connector actually records in Offering.api_features.
Feature = Literal["tool_calling", "json_schema_output"]
InputModality = Literal["text", "image", "audio", "video", "file"]
OutputModality = Literal["text", "image", "audio", "video"]
PolicyName = Literal["quality_first", "cost_first", "balanced", "capability_weighted"]


class _StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


QuantizationBits = Literal[4, 6, 8, 16, 32]


class Constraints(_StrictRequest):
    """Hard limits. A candidate known to break one is excluded. If there is
    no evidence either way, a numeric limit or modality is reported in
    `unverified_constraints`, while residency, training policy and `requires`
    exclude the candidate."""

    max_cost_per_1k_tasks_usd: float | None = None
    max_p95_latency_ms: int | None = None
    min_context_tokens: int | None = Field(default=None, ge=1)
    input_modalities: list[InputModality] = Field(
        default_factory=list, description="every type the model must accept; use 'file' for documents such as PDF",
    )
    output_modalities: list[OutputModality] = Field(default_factory=list, description="every type the model must produce")
    data_residency: list[str] | None = None
    no_training_on_inputs: bool | None = None
    requires: list[Feature] = Field(default_factory=list)
    excluded_providers: list[str] = Field(default_factory=list)
    min_uptime_percent: float | None = Field(
        default=None, ge=0, le=100,
        description="per endpoint: share of requests that succeeded over the last day, as the host last published it",
    )
    min_quantization_bits: QuantizationBits | None = Field(
        default=None, description="per endpoint: e.g. 8 accepts fp8, int8 and 16-bit; 16 accepts only fp16, bf16 and fp32",
    )


class Workload(_StrictRequest):
    """The size of a typical task. Costs depend on it: a 100,000-token
    document costs about 200 times as much to read as the default. Every
    charge with a published price is counted; one the task needs with no
    price on file makes the cost unknown. Image, video and file inputs and
    image or video outputs aren't costed: their size in tokens isn't
    published per model."""

    avg_input_tokens: int = Field(default=500, ge=1)
    avg_output_tokens: int = Field(default=300, ge=1)
    avg_reasoning_tokens: int = Field(
        default=0, ge=0, description="hidden reasoning tokens per task, billed on top of the output",
    )
    cached_input_share: float = Field(
        default=0, ge=0, le=1, description="share of input tokens read from the provider's prompt cache, e.g. a repeated system prompt",
    )
    avg_audio_input_tokens: int = Field(default=0, ge=0, description="audio sent per task, in the model's audio tokens")
    avg_audio_output_tokens: int = Field(default=0, ge=0, description="audio produced per task, in the model's audio tokens")
    requests_per_task: int = Field(
        default=1, ge=1, description="model calls per task: a per-request fee applies to each, and tokens are spread over them",
    )
    web_searches_per_task: int = Field(default=0, ge=0)


class DimensionWeightIn(_StrictRequest):
    attribute_key: str = Field(..., description="a rankable UMIM dimension, e.g. 'intelligence_index', or 'cost_per_1k_tasks_usd'")
    weight: float = Field(default=1.0, gt=0)


class RecommendRequest(_StrictRequest):
    task_profile: str = Field(..., description="e.g. 'structured-extraction@1'")
    policy: PolicyName = Field(
        default="balanced",
        description="quality_first | cost_first | balanced | capability_weighted (needs `dimensions`)",
    )
    dimensions: list[DimensionWeightIn] = Field(
        default_factory=list, description="only used by policy=capability_weighted"
    )
    mode: Literal["relative", "absolute"] = Field(
        default="relative",
        description="relative (normalized within the candidates) | absolute (percentile vs the whole catalog); only used by capability_weighted",
    )
    constraints: Constraints = Field(default_factory=Constraints)
    workload: Workload | None = Field(
        default=None, description="typical tokens per task, used for every cost; the response repeats what was used in `cost_assumptions`",
    )
    include_free_variants: bool = Field(
        default=False,
        description=(
            "include ':free' variants in the ranking. Off by default: free variants are rate-limited "
            "and their $0 cost skews every cost comparison; they are listed under `excluded` instead"
        ),
    )
    current_offering: uuid.UUID | None = None
    tenant_id: str | None = None


class Freshness(BaseModel):
    pricing_age_hours: float | None = None
    eval_age_days: float | None = None
    eval_stale: bool | None = None  # true when the quality evaluation is older than STALE_EVAL_DAYS; null = no evaluation


class SameModelEvaluation(BaseModel):
    """The same model's evaluation through ANOTHER offering. Quality belongs
    to the model, so an offering not evaluated itself is ranked on this,
    with `scope: "same_model"`. A host can still serve a model differently
    (e.g. quantized)."""

    offering_id: uuid.UUID
    provider_name: str
    score: float
    ci_low: float | None = None
    ci_high: float | None = None
    maturity: str | None = None
    sample_size: int | None = None
    eval_age_days: float | None = None


class QualityEstimate(BaseModel):
    score: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    maturity: str | None = None
    sample_size: int | None = None  # scored tasks behind the estimate - read ci/maturity with this
    status: str = "not_evaluated"  # "evaluated" | "not_evaluated" - never a zero score for missing evidence
    same_model_evaluation: SameModelEvaluation | None = None  # where the score was measured, when not on this offering
    scope: str | None = None  # "this_offering" | "same_model" | null (not evaluated)
    source: SourceOut | None = None


class DimensionScoreOut(BaseModel):
    attribute_key: str
    raw_value: float | None = None
    normalized_score: float | None = None  # null = unknown (never 0)
    status: str = "unknown"  # "supported" | "unknown" (no evidence, or withdrawn by its source) | "conflicting" (sources disagree)
    last_verified_at: dt.datetime | None = None  # when a source last confirmed the value
    scope: str | None = None  # "model" | "this_offering" | "same_model" | null
    source: SourceOut | None = None


class ConnectionOut(BaseModel):
    """What a caller needs to call this offering's provider DIRECTLY,
    with the caller's OWN API key - ModelLattice never makes this call
    itself (see app/connection_registry.py). None when there is no address
    on file that fits: an unlisted provider, a batch-only listing, or no
    regional address for a residency request - never a guessed URL."""

    api_base_url: str
    model_id: str  # the provider's own model identifier - pass this as "model" in the request
    auth_scheme: str
    docs_url: str
    # Only for a data_residency request: the address for each matching region.
    # `api_base_url` is the first of them.
    region_base_urls: dict[str, str] | None = None
    # Add these to the request body to be served only by the endpoints that
    # were checked (e.g. OpenRouter's {"provider": {"order": [...],
    # "allow_fallbacks": false}}). Without them the host may route to an
    # endpoint with another price, quantization or feature set.
    request_options: dict | None = None


class Recommendation(BaseModel):
    rank: int
    offering_id: uuid.UUID
    provider_name: str
    model_name: str
    est_cost_per_1k_tasks_usd: float | None = None
    cost_breakdown: dict[str, float] | None = None  # per 1,000 tasks, by charge
    long_context_tier: int | None = None  # the prompt size over which the prices used apply, when a tier applied
    quality: QualityEstimate
    why: list[str]
    unverified_constraints: list[str] = Field(
        default_factory=list, description="limits from the request that could NOT be checked for this offering: no evidence on file",
    )
    evidence: list[str]
    freshness: Freshness
    capability_scores: list[DimensionScoreOut] = Field(default_factory=list)
    coverage: float | None = None  # share of requested dimension weight with evidence (capability_weighted only)
    connection: ConnectionOut | None = None
    is_free_variant: bool = False
    pricing_source: SourceOut | None = None
    p95_latency_ms: float | None = None  # null = not measured; see why for how it was measured
    latency_source: SourceOut | None = None
    endpoints: list[EndpointOut] = Field(
        default_factory=list,
        description="the offering's endpoints that meet the request, best first; cost is the first one's. Empty when no endpoint data is on file",
    )


class Exclusion(BaseModel):
    offering_id: uuid.UUID
    provider_name: str
    model_name: str
    reason: str


class RecommendResponse(BaseModel):
    recommendation_id: uuid.UUID
    task_profile: str
    policy: str
    cost_assumptions: Workload
    recommendations: list[Recommendation]
    excluded: list[Exclusion]
    fallback_chain: list[uuid.UUID]
