"""Capability list v1: what an agent can ask for by name in POST /v1/select.

Deliberately small. A capability is listed only when the platform holds
evidence that can establish it, so that asking for one never just returns
"unknown" for every model. The capabilities are separate, combinable labels
rather than one tree: a request may name several, and each is checked or
scored on its own evidence.

Two kinds:
- `required`: a yes/no fact. A candidate without it is excluded.
- `graded`: a score. Candidates are ranked on it; one without evidence is
  kept, shown as not evaluated, and ranked lower.

Knowledge domains (DOMAINS) are graded capabilities asked for in
`requirements.domains`. Each is backed by one published score of the model,
at the best setting its source tested. A high score in a field is not
evidence that a model is fit to make decisions in it (clinical, legal).

Adding a capability is an additive change (CAPABILITY_LIST_VERSION goes up;
existing requests keep working). Renaming or removing one is not.
Specification: docs/specs/agent-selection-contract-v1.md.
"""
import dataclasses
import enum

from app.models.types import EvidenceType

CAPABILITY_LIST_VERSION = "2"  # 2: knowledge domains added


class Origin(str, enum.Enum):
    """Who established a fact. Every piece of evidence the contract returns
    carries one."""

    PROVIDER_DECLARED = "provider_declared"  # the provider or host says so (docs, catalog listing)
    THIRD_PARTY_MEASURED = "third_party_measured"  # someone else tested it
    MODELLATTICE_MEASURED = "modellattice_measured"  # ModelLattice called the model and scored it
    MODELLATTICE_INFERRED = "modellattice_inferred"  # ModelLattice derived it from other evidence


ORIGIN_OF_EVIDENCE_TYPE: dict[str, Origin] = {
    EvidenceType.OFFICIAL_DOC.value: Origin.PROVIDER_DECLARED,
    EvidenceType.THIRD_PARTY.value: Origin.THIRD_PARTY_MEASURED,
    EvidenceType.PLATFORM_EVAL.value: Origin.MODELLATTICE_MEASURED,
    EvidenceType.TELEMETRY.value: Origin.MODELLATTICE_MEASURED,
    EvidenceType.DERIVED_INFERENCE.value: Origin.MODELLATTICE_INFERRED,
}


@dataclasses.dataclass(frozen=True)
class Capability:
    id: str
    group: str  # task | agentic | reasoning | language | domain
    kind: str  # required | graded
    label: str
    origin: Origin
    # What the evidence establishes, and what it doesn't.
    evidence_note: str
    # required: the Offering.api_features key, and the Measurement attribute
    # that records where the fact came from.
    feature: str | None = None
    feature_attribute: str | None = None
    # graded: a ModelLattice task profile key (any version) ...
    task_profile: str | None = None
    # ... or a third-party score's attribute key.
    attribute_key: str | None = None


CAPABILITIES: tuple[Capability, ...] = (
    Capability(
        "tool_calling", "agentic", "required", "Can call functions/tools", Origin.PROVIDER_DECLARED,
        "The provider lists function calling as supported. Says nothing about how well it is done.",
        feature="tool_calling", feature_attribute="supports_tool_calling",
    ),
    Capability(
        "structured_output", "task", "required", "Can be held to a JSON schema", Origin.PROVIDER_DECLARED,
        "The provider lists JSON-schema-constrained output as supported.",
        feature="json_schema_output", feature_attribute="supports_json_schema_output",
    ),
    Capability(
        "information_extraction", "task", "graded", "Extracts fields from text into a schema", Origin.MODELLATTICE_MEASURED,
        "ModelLattice evaluation structured-extraction: field-level accuracy against gold answers.",
        task_profile="structured-extraction",
    ),
    Capability(
        "code_editing", "task", "graded", "Fixes code so that tests pass", Origin.MODELLATTICE_MEASURED,
        "ModelLattice evaluation code-edit: the returned file is run against real tests.",
        task_profile="code-edit",
    ),
    Capability(
        "tool_selection", "agentic", "graded", "Picks the right tool and arguments", Origin.MODELLATTICE_MEASURED,
        "ModelLattice evaluation tool-use-agent: the first tool call is compared with the expected one. "
        "Multi-step agent work is not tested.",
        task_profile="tool-use-agent",
    ),
    Capability(
        "grounded_question_answering", "task", "graded", "Answers from a supplied passage", Origin.MODELLATTICE_MEASURED,
        "ModelLattice evaluation rag-qa: a judge from another developer rates correctness and grounding.",
        task_profile="rag-qa",
    ),
    Capability(
        "summarization", "task", "graded", "Summarizes a document", Origin.MODELLATTICE_MEASURED,
        "ModelLattice evaluation summarization: a judge rates coverage, faithfulness and length.",
        task_profile="summarization",
    ),
    Capability(
        "translation_en_bn", "language", "graded", "Translates English to Bangla", Origin.MODELLATTICE_MEASURED,
        "ModelLattice evaluation translation-en-bn: a judge whose ratings were checked against a person.",
        task_profile="translation-en-bn",
    ),
    Capability(
        "general_reasoning", "reasoning", "graded", "General reasoning (one overall score)", Origin.THIRD_PARTY_MEASURED,
        "Artificial Analysis Intelligence Index, as listed by OpenRouter. A general score, not specific to any task.",
        attribute_key="intelligence_index",
    ),
)

CAPABILITY_BY_ID: dict[str, Capability] = {c.id: c for c in CAPABILITIES}

_AA_DOMAIN = (
    "Artificial Analysis {index} Index, as listed by OpenRouter: benchmarks weighted by how often each skill "
    "comes up in {work} ({parts}). The model's best result across the settings Artificial Analysis tested. "
    "0-100, higher is better.{caveat} Source: Artificial Analysis (artificialanalysis.ai) via OpenRouter "
    "(openrouter.ai/rankings)."
)
_EPOCH = (
    " The model's best result across the settings Epoch AI tested; the evidence names the run. "
    "Source: Epoch AI Benchmarking Hub (epoch.ai/benchmarks), CC BY 4.0."
)


def _aa(domain: str, label: str, index: str, work: str, parts: str, key: str, caveat: str = "") -> Capability:
    note = _AA_DOMAIN.format(index=index, work=work, parts=parts, caveat=f" {caveat}" if caveat else "")
    return Capability(domain, "domain", "graded", label, Origin.THIRD_PARTY_MEASURED, note, attribute_key=key)


DOMAINS: tuple[Capability, ...] = (
    Capability(
        "mathematics", "domain", "graded", "Solves competition mathematics problems", Origin.THIRD_PARTY_MEASURED,
        "OTIS Mock AIME 2024-2025, run by Epoch AI: competition problems with exact answers. "
        "Share solved, 0-1. Many strong models solve nearly all of it, so it separates them little." + _EPOCH,
        attribute_key="otis_mock_aime_score",
    ),
    Capability(
        "science", "domain", "graded", "Answers graduate-level physics, chemistry and biology questions",
        Origin.THIRD_PARTY_MEASURED,
        "GPQA Diamond, run by Epoch AI: 198 multiple-choice questions written by experts, one score for the three "
        "fields together. Share correct, 0-1; guessing scores 0.25." + _EPOCH,
        attribute_key="gpqa_diamond_score",
    ),
    _aa("engineering", "Engineering work", "Engineering", "engineering work",
        "engineering knowledge, science, reasoning, agentic coding, agentic knowledge work", "engineering_index"),
    _aa("medicine", "Healthcare and medical work", "Healthcare & Medical", "clinical and medical work",
        "medical knowledge, agentic knowledge work, long-context reasoning, tool use, avoiding made-up answers, reasoning",
        "healthcare_and_medical_index", "Not evidence that a model is fit for clinical decisions."),
    _aa("law", "Legal work", "Legal", "legal work",
        "legal knowledge, agentic knowledge work, reasoning, avoiding made-up answers, long documents, tool use",
        "legal_index", "Not evidence that a model is fit to give legal advice."),
    _aa("finance", "Finance and accounting work", "Finance & Accounting", "finance and accounting work",
        "agentic knowledge work, business knowledge, reasoning, avoiding made-up answers, tool use, long documents",
        "finance_and_accounting_index"),
    _aa("economics", "Economics work", "Economics", "economics work",
        "economics knowledge, agentic knowledge work, reasoning, long-context reasoning", "economics_index"),
    _aa("business_operations", "Operations, HR, marketing, sales and support work", "Strategy & Ops",
        "operations, HR, marketing, sales and support work",
        "tool use, agentic knowledge work, business knowledge, long documents, avoiding made-up answers",
        "strategy_and_ops_index"),
)

DOMAIN_BY_ID: dict[str, Capability] = {d.id: d for d in DOMAINS}


def capability_list() -> dict:
    """The list as GET /v1/capabilities and the MCP tool return it."""
    return {
        "capability_list_version": CAPABILITY_LIST_VERSION,
        "capabilities": [
            {
                "id": c.id, "group": c.group, "kind": c.kind, "label": c.label, "origin": c.origin.value,
                "evidence": c.evidence_note,
            }
            for c in CAPABILITIES
        ],
        "domains": [
            {"id": d.id, "kind": d.kind, "label": d.label, "origin": d.origin.value, "evidence": d.evidence_note}
            for d in DOMAINS
        ],
        "domains_note": (
            "Ask for these in requirements.domains: candidates are ranked on each one's score, and one without a "
            "score is kept, shown as not evaluated. Physics, chemistry and biology share one score (science). "
            "Computer science, the humanities and the social sciences have no published source yet."
        ),
        "origins": [o.value for o in Origin],
    }
