"""Priority evaluation sets (docs/reviews/2026-12-16-quality-measurement-
review.md, addition 8): offerings a consumer actually chooses between,
evaluated at full size on every profile ahead of breadth-first coverage.

Plain data - add a set or a slug here. Slugs are OpenRouter
provider_model_names, the only provider the eval runner can call live.
Run with: python -m scripts.run_eval_batch --priority agent-os --all-profiles ...
"""
PRIORITY_SETS: dict[str, list[str]] = {
    # Agent OS's actual candidates, from its own model-selection.json
    # (AgentOS/samples/MarketBrief/model-selection.json, 2026-12-17), in its
    # tier order: standard, advanced, premium. The first version of this set
    # (GPT-6 luna / 6.2-sol / 6.3-astra) didn't match it - only luna overlapped.
    "agent-os": [
        "openai/gpt-6-luna",
        "google/gemini-3.8-flash",
        "anthropic/claude-haiku-5.5",
        "openai/gpt-6.1-sol",
        "anthropic/claude-sonnet-5.5",
        "anthropic/claude-opus-5.5",
    ],
    # Low-cost models for English-to-Bangla translation, from the pilot
    # (research-engine/DESIGN.md, section 4.4).
    "translation": [
        "deepseek/deepseek-v4.1-flash-1214",
        "google/gemini-3.8-flash",
        "openai/gpt-6-luna",
        "anthropic/claude-haiku-5.5",
    ],
}

# Settings the admin page starts from for a set that differs from the usual
# (app/evals/jobs.py::DEFAULT_PARAMS).
SET_PARAMS: dict[str, dict] = {
    "translation": {
        "profiles": ["translation-en-bn"], "repeats": 1, "max_run_budget_usd": 1.0, "max_total_budget_usd": 3.0,
    },
}
