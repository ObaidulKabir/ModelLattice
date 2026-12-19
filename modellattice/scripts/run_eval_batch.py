"""Spend one approved budget across MANY offerings in a single,
still-manual invocation (v0.2 Section 12, closing the real coverage gap:
546 offerings x 5 task profiles, ~8 genuine live-evaluation data points
today). This does not change the project's standing rule that evals are
a deliberate, explicit action, never an automatic background one
(app/config.py) - it's a second manual command, not a scheduler hook.

All 6 task profiles are supported, but `--all-profiles` leaves out
`translation-en-bn`: run it by name, with `--priority translation`.
`rag-qa`, `summarization` and `translation-en-bn` are judge-scored and
need `--judge-provider-model-name` (`translation-en-bn` accepts only
`qwen/qwen4-max`): ONE judge, explicitly chosen by you, reused for every candidate in the
batch - exactly the same judge-required rule scripts/run_eval.py already
enforces for a single call, just applied once per batch instead of once
per invocation. Picking a good judge model is a quality judgment call
this project has never auto-decided anywhere; batching doesn't change
that. OpenRouter-evaluable offerings only (matching what
app/evals/model_client.py can call live today); non-OpenRouter providers
stay single-invocation via scripts/run_eval.py.

Usage:
    .venv/Scripts/python.exe -m scripts.run_eval_batch \\
        --task-profile structured-extraction --version 1 \\
        --max-total-budget-usd 5.00 --limit 50 [--dry-run]

    # Phase 2 priority pass: a named set (app/evals/priority.py) on every
    # general profile of the private v2 banks, 3 repeats per task, one budget.
    .venv/Scripts/python.exe -m scripts.run_eval_batch \\
        --priority agent-os --all-profiles --version 2 --repeats 3 \\
        --judge-provider-model-name google/gemini-3.8-flash \\
        --max-run-budget-usd 10 --max-total-budget-usd 50 [--dry-run]

    .venv/Scripts/python.exe -m scripts.run_eval_batch \\
        --task-profile rag-qa --max-total-budget-usd 5.00 --limit 20 \\
        --judge-provider-model-name "openai/gpt-5"

Selection (app/evals/batch.py::select_targets): offerings with ZERO
task_quality_score evidence for this exact profile@version, cheapest
known price first - so a shared budget stretches across the most
offerings before it runs out. For a judge-scored profile, the judge's
own offering is excluded from selection (a model can never judge
itself). The price preview shown below (and by --dry-run) is the
CANDIDATE's cost only - it does not add the judge's own call cost, which
depends on actual response length, not a fixed per-call estimate.
--max-total-budget-usd is a ceiling on top of (never a replacement for)
the existing EVAL_WEEKLY_BUDGET_USD / EVAL_MAX_RUN_BUDGET_USD caps that
app/evals/runner.py::run_evaluation still enforces on every single call
(including the judge's own spend, which it already folds into that
call's reported cost).
"""
import argparse
import sys

from app.config import get_settings
from app.db import SessionLocal
from app.evals.jobs import (
    ALL_PROFILES, GENERAL_PROFILES, JUDGE_PROFILES, JobParamsError, default_client_factory, normalize_params, preview_job, run_eval_job,
)
from app.evals.model_client import NoLiveKeyError, UnsupportedProviderError
from app.evals.priority import PRIORITY_SETS
from app.evals.runner import get_weekly_spent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real ModelLattice evaluations across many offerings in one budget-gated batch.")
    parser.add_argument("--task-profile", choices=ALL_PROFILES)
    parser.add_argument("--all-profiles", action="store_true", help="run every general profile in turn, sharing one total budget (not translation-en-bn)")
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--priority", choices=sorted(PRIORITY_SETS), help="evaluate a named priority set instead of zero-coverage breadth")
    parser.add_argument("--repeats", type=int, default=1, help="attempts per task (n stays the task count)")
    parser.add_argument("--max-run-budget-usd", type=float, help="cap per offering per profile (default EVAL_MAX_RUN_BUDGET_USD)")
    parser.add_argument("--max-total-budget-usd", type=float, required=True)
    parser.add_argument("--limit", type=int, default=50, help="max offerings per profile (breadth mode)")
    parser.add_argument("--dry-run", action="store_true", help="show what would run and an estimated cost; spend nothing")
    parser.add_argument("--judge-offering", help=argparse.SUPPRESS)  # kept for old invocations; use the name
    parser.add_argument("--judge-provider-model-name", help="Judge's provider model name (judge-scored profiles only)")
    args = parser.parse_args()

    if bool(args.task_profile) == bool(args.all_profiles):
        parser.error("pass exactly one of --task-profile or --all-profiles")
    profiles = GENERAL_PROFILES if args.all_profiles else [args.task_profile]
    judge = args.judge_provider_model_name
    if args.judge_offering and not judge:
        from app.models.catalog import Offering
        import uuid
        with SessionLocal() as s:
            o = s.get(Offering, uuid.UUID(args.judge_offering))
            judge = o.provider_model_name if o else None
    if any(p in JUDGE_PROFILES for p in profiles) and not judge:
        parser.error("this profile is judge-scored: pass --judge-provider-model-name")
    if not any(p in JUDGE_PROFILES for p in profiles) and judge:
        parser.error(f"{args.task_profile!r} is not judge-scored: --judge-provider-model-name does not apply")

    settings = get_settings()
    try:
        params = normalize_params({
            "priority_set": args.priority, "profiles": profiles, "version": args.version, "repeats": args.repeats,
            "judge": judge or "", "limit": args.limit, "max_total_budget_usd": args.max_total_budget_usd,
            "max_run_budget_usd": args.max_run_budget_usd or settings.eval_max_run_budget_usd,
        })
    except JobParamsError as e:
        parser.error(str(e))

    db = SessionLocal()
    try:
        print(f"Weekly eval spend so far: ${get_weekly_spent(db):.2f} of ${settings.eval_weekly_budget_usd:.2f}")
        if judge:
            print(f"Judge for judge-scored profiles: {judge}")
        if args.dry_run:
            for p in preview_job(db, params):
                print(f"\n== {p.profile}@{params['version']}")
                if p.bank_error:
                    print(f"  {p.bank_error}")
                    continue
                for name, reason in p.skipped:
                    print(f"  skip {name}: {reason}")
                for name in p.targets:
                    print(f"  run  {name}")
                est = f"${p.est_cost_usd:.4f}" if p.est_cost_usd is not None else "unknown (missing pricing)"
                print(f"  {p.attempts} attempts, estimated cost {est} ({'includes' if p.profile == 'translation-en-bn' else 'excludes'} reasoning tokens)")
            print("\n--dry-run: no evaluations were run, no budget was spent.")
            return

        def _factory(offering):
            try:
                return default_client_factory(offering)
            except (NoLiveKeyError, UnsupportedProviderError) as e:
                print(f"\nRefusing to run: {e}", file=sys.stderr)
                sys.exit(2)

        summary = run_eval_job(db, params, _factory, log=print)
        print(f"\nTotal spent: ${summary['total_spent_usd']:.4f} of ${params['max_total_budget_usd']:.2f}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
