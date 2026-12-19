"""Task banks by (profile key, version) - Phase 2 of
docs/reviews/2026-12-16-quality-measurement-review.md (addition 7).

- Version 1 banks are the small Python modules in app/evals/tasks/. They
  are public (this repository is public) and stay as worked samples.
- Version 2+ banks are ~50 tasks each and must NOT be public: a model
  trained on the test set scores itself. They are authored outside git
  (evals_private/, git-ignored), uploaded into the `task_profile` table
  by scripts/upload_task_bank.py, and loaded from there at run time.
  Nothing in the API, MCP server or dashboard reads that table.

Every bank carries a content hash; the runner writes it into the
evidence `method`, so each published score traces to the exact bank it
was measured on without the bank itself being published.

Bank definition (TaskProfile.definition), one JSON object:
    {"kind": "text"|"code"|"tools"|"judge", "system_prompt": str,
     "max_tokens": int, "schema": {...}?, "tools": [...]?, "tasks": [...]}
Task fields by profile:
    structured-extraction  id, text, gold
    code-edit              id, description, starter_code, test_code,
                           reference_fix (validator only - never sent)
    tool-use-agent         id, prompt, expected_tool (null = no call), expected_args
    rag-qa                 id, passage, question, gold_answer
    summarization          id, document, max_words, key_facts (list)
    translation-en-bn      id, source, must_convey (list), traps (list), paragraphs
"""
import dataclasses
import hashlib
import json
import typing

from sqlalchemy.orm import Session

from app.evals.tasks import (
    code_edit_v1,
    rag_qa_v1,
    structured_extraction_v1,
    summarization_v1,
    tool_use_agent_v1,
    translation_en_bn_v1,
)
from app.models.decision import TaskProfile

# Scoring kind per profile key - fixed by the scorer each kind needs, not
# by the bank, so an uploaded bank can't switch a profile's scoring method.
PROFILE_KINDS: dict[str, str] = {
    "structured-extraction": "text",
    "code-edit": "code",
    "tool-use-agent": "tools",
    "rag-qa": "judge",
    "summarization": "judge",
    "translation-en-bn": "judge",
}

REQUIRED_TASK_FIELDS: dict[str, tuple[str, ...]] = {
    "structured-extraction": ("id", "text", "gold"),
    "code-edit": ("id", "description", "starter_code", "test_code", "reference_fix"),
    "tool-use-agent": ("id", "prompt", "expected_tool", "expected_args"),
    "rag-qa": ("id", "passage", "question", "gold_answer"),
    "summarization": ("id", "document", "max_words", "key_facts"),
    "translation-en-bn": ("id", "source", "must_convey", "traps", "paragraphs"),
}

# Fields kept in the stored bank for validation only and never handed to
# the runner, so they can't leak into a prompt.
_PRIVATE_TASK_FIELDS = {"reference_fix"}

_V1_MODULES = {
    "structured-extraction": structured_extraction_v1,
    "code-edit": code_edit_v1,
    "tool-use-agent": tool_use_agent_v1,
    "rag-qa": rag_qa_v1,
    "summarization": summarization_v1,
    "translation-en-bn": translation_en_bn_v1,
}

DEFAULT_MAX_TOKENS = 1024

# Profiles whose judge was checked against a person: only that judge may score
# them. The others accept any judge from another developer.
REQUIRED_JUDGES: dict[str, str] = {"translation-en-bn": translation_en_bn_v1.JUDGE}

# Extra options for one call, where a profile needs more than the client's
# defaults (1,024 tokens, 60 seconds). Set here and not by an uploaded bank:
# like the judge prompt, they are part of how the profile is scored.
_CALL_OPTIONS: dict[str, dict] = {"translation-en-bn": {"timeout": translation_en_bn_v1.TIMEOUT_S}}
_JUDGE_OPTIONS: dict[str, dict] = {
    "translation-en-bn": {"max_tokens": translation_en_bn_v1.JUDGE_MAX_TOKENS, "timeout": translation_en_bn_v1.JUDGE_TIMEOUT_S},
}


class UnknownTaskBankError(RuntimeError):
    pass


@dataclasses.dataclass
class Bank:
    """The interface the runner reads. Upper-case names match the v1
    modules' attributes, so v1 and v2 banks are interchangeable."""

    key: str
    version: int
    kind: str
    SYSTEM_PROMPT: str
    TASKS: list[dict]
    content_hash: str
    max_tokens: int = DEFAULT_MAX_TOKENS
    SCHEMA: dict | None = None
    TOOLS: list[dict] | None = None
    build_judge_prompt: typing.Callable[[dict, str], str] | None = None

    @property
    def call_options(self) -> dict:
        return _CALL_OPTIONS.get(self.key, {})

    @property
    def judge_options(self) -> dict:
        return _JUDGE_OPTIONS.get(self.key, {})


def content_hash(definition: dict) -> str:
    canonical = json.dumps(definition, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _summarization_v2_judge_prompt(task: dict, candidate_summary: str) -> str:
    word_count = len(candidate_summary.split())
    facts = "\n".join(f"- {f}" for f in task["key_facts"])
    return (
        f"Source document:\n{task['document']}\n\n"
        f"Key facts a good summary covers:\n{facts}\n\n"
        f"Word limit: {task['max_words']} words. Candidate summary word count: {word_count}.\n\n"
        f"Candidate summary to grade: {candidate_summary}\n\n"
        "Grading rubric (average these three, each 0.0-1.0, into one overall score):\n"
        "- Coverage: the share of the key facts the summary conveys.\n"
        "- Faithfulness: 0.0 if it states anything the document does not support.\n"
        "- Concision: 0.0 if it exceeds the word limit; otherwise 1.0 unless it pads."
    )


def _judge_prompt_for(key: str, version: int):
    if key == "rag-qa":
        return rag_qa_v1.build_judge_prompt  # same fields and rubric in v2
    if key == "summarization":
        return summarization_v1.build_judge_prompt if version == 1 else _summarization_v2_judge_prompt
    if key == "translation-en-bn":
        return translation_en_bn_v1.build_judge_prompt
    return None


def _v1_bank(key: str) -> Bank:
    module = _V1_MODULES[key]
    tasks = list(module.TASKS)
    return Bank(
        key=key, version=1, kind=PROFILE_KINDS[key], SYSTEM_PROMPT=module.SYSTEM_PROMPT, TASKS=tasks,
        content_hash=content_hash({"tasks": tasks, "system_prompt": module.SYSTEM_PROMPT}),
        max_tokens=getattr(module, "MAX_TOKENS", DEFAULT_MAX_TOKENS),
        SCHEMA=getattr(module, "SCHEMA", None), TOOLS=getattr(module, "TOOLS", None),
        build_judge_prompt=_judge_prompt_for(key, 1),
    )


def bank_from_definition(key: str, version: int, definition: dict) -> Bank:
    tasks = []
    for t in definition["tasks"]:
        task = {k: v for k, v in t.items() if k not in _PRIVATE_TASK_FIELDS}
        if key == "code-edit":
            task["prompt"] = f"{task['description']}\n\nFile to fix:\n\n{task['starter_code']}"
        tasks.append(task)
    return Bank(
        key=key, version=version, kind=PROFILE_KINDS[key], SYSTEM_PROMPT=definition["system_prompt"],
        TASKS=tasks, content_hash=content_hash(definition),
        max_tokens=int(definition.get("max_tokens") or DEFAULT_MAX_TOKENS),
        SCHEMA=definition.get("schema"), TOOLS=definition.get("tools"),
        build_judge_prompt=_judge_prompt_for(key, version),
    )


def load_bank(db: Session, key: str, version: int) -> Bank:
    if key not in PROFILE_KINDS:
        raise UnknownTaskBankError(f"no task bank implemented for {key!r}")
    if version == 1:
        return _v1_bank(key)
    row = db.get(TaskProfile, (key, version))
    if row is None or not (row.definition or {}).get("tasks"):
        raise UnknownTaskBankError(
            f"task bank {key}@{version} has not been uploaded to this database "
            "(scripts/upload_task_bank.py)"
        )
    return bank_from_definition(key, version, row.definition)
