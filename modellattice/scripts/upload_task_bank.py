"""Validate a private task bank and upload it into the `task_profile`
table (app/evals/banks.py). Dry run unless --apply.

The bank file lives outside git (evals_private/, git-ignored): this
repository is public, and a model trained on the test set scores itself.

    python -m scripts.upload_task_bank evals_private/code_edit_v2.json            # validate only
    python -m scripts.upload_task_bank evals_private/code_edit_v2.json --apply    # validate + upload

Targets whatever DATABASE_URL points at. Validation, before anything is
written:
- the profile key is known and the version is >= 2 (v1 lives in code);
- task ids are unique and every task has its profile's required fields;
- the bank has at least --min-tasks tasks (default 40);
- tool-use tasks only name tools the bank offers;
- code-edit: every starter file FAILS its tests and every reference fix
  PASSES them, run through the real scorer
  (app/evals/scorers.py::score_code_edit) - proof the bank itself is
  correct before any money is spent on it.

File format (one JSON object): {"key": ..., "version": 2, "label": ...,
"system_prompt": ..., "max_tokens": ..., "schema"?: ..., "tools"?: ...,
"tasks": [...]} - see app/evals/banks.py for each profile's task fields.
"""
import argparse
import json
import sys
from pathlib import Path

from app.evals.banks import PROFILE_KINDS, REQUIRED_TASK_FIELDS, bank_from_definition, content_hash
from app.evals.scorers import score_code_edit

_DEFINITION_KEYS = ("system_prompt", "max_tokens", "schema", "tools", "tasks")


def validate(bank: dict, min_tasks: int = 40) -> list[str]:
    """Returns a list of problems; empty means the bank is valid."""
    problems: list[str] = []
    key, version = bank.get("key"), bank.get("version")
    if key not in PROFILE_KINDS:
        return [f"unknown profile key {key!r}"]
    if not isinstance(version, int) or version < 2:
        problems.append("version must be an integer >= 2 (version 1 banks live in app/evals/tasks/)")
    if not bank.get("system_prompt"):
        problems.append("system_prompt is required")
    tasks = bank.get("tasks") or []
    if len(tasks) < min_tasks:
        problems.append(f"only {len(tasks)} tasks; at least {min_tasks} required")

    seen: set[str] = set()
    for i, t in enumerate(tasks):
        tid = t.get("id", f"#{i}")
        if tid in seen:
            problems.append(f"duplicate task id {tid!r}")
        seen.add(tid)
        missing = [f for f in REQUIRED_TASK_FIELDS[key] if f not in t]
        if missing:
            problems.append(f"{tid}: missing {', '.join(missing)}")
        if "difficulty" in t and t["difficulty"] not in ("standard", "hard"):
            problems.append(f"{tid}: difficulty must be 'standard' or 'hard'")

    if key == "structured-extraction" and not bank.get("schema"):
        problems.append("structured-extraction banks need a bank-level schema")
    if key == "tool-use-agent":
        offered = {(tool.get("function") or {}).get("name") for tool in bank.get("tools") or []}
        if not offered:
            problems.append("tool-use-agent banks need a bank-level tools list")
        for t in tasks:
            if t.get("expected_tool") is not None and t.get("expected_tool") not in offered:
                problems.append(f"{t.get('id')}: expects tool {t.get('expected_tool')!r}, which the bank doesn't offer")
    if key == "summarization":
        for t in tasks:
            if not t.get("key_facts"):
                problems.append(f"{t.get('id')}: key_facts must be a non-empty list")
    if key == "translation-en-bn":
        for t in tasks:
            if not t.get("must_convey"):
                problems.append(f"{t.get('id')}: must_convey must be a non-empty list")
    if key == "code-edit" and not problems:
        for t in tasks:
            if score_code_edit(t["starter_code"], t["test_code"]).passed:
                problems.append(f"{t['id']}: starter code already passes its tests - nothing to fix")
            fix = score_code_edit(t["reference_fix"], t["test_code"])
            if not fix.passed:
                problems.append(f"{t['id']}: reference fix fails its own tests ({fix.detail.get('stdout_tail', '')[-200:]!r})")
    return problems


def definition_of(bank: dict) -> dict:
    return {k: bank[k] for k in _DEFINITION_KEYS if k in bank}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    parser.add_argument("--apply", action="store_true", help="upload after validating (default: validate only)")
    parser.add_argument("--min-tasks", type=int, default=40)
    args = parser.parse_args(argv)

    bank = json.loads(args.path.read_text(encoding="utf-8"))
    problems = validate(bank, args.min_tasks)
    label = f"{bank.get('key')}@{bank.get('version')}"
    if problems:
        print(f"INVALID {label}: {len(problems)} problem(s)")
        for p in problems:
            print(f"  - {p}")
        return 1

    definition = definition_of(bank)
    bank_from_definition(bank["key"], bank["version"], definition)  # the runner can load it
    print(f"VALID {label}: {len(bank['tasks'])} tasks, content hash {content_hash(definition)}")
    if not args.apply:
        print("dry run - nothing written (pass --apply to upload)")
        return 0

    from app.db import SessionLocal
    from app.models.decision import TaskProfile

    db = SessionLocal()
    try:
        row = db.get(TaskProfile, (bank["key"], bank["version"]))
        if row is None:
            row = TaskProfile(key=bank["key"], version=bank["version"], label=bank.get("label") or label)
            db.add(row)
            action = "created"
        else:
            action = "replaced"
        row.label = bank.get("label") or row.label
        row.definition = definition
        row.metrics = {"content_hash": content_hash(definition), "n_tasks": len(bank["tasks"])}
        db.commit()
        print(f"uploaded: {label} {action}")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
