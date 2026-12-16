"""Priority evaluation sets (docs/reviews/2026-12-16-quality-measurement-
review.md, addition 8): offerings a consumer actually chooses between,
evaluated at full size on every profile ahead of breadth-first coverage.

Plain data - add a set or a slug here. Slugs are OpenRouter
provider_model_names, the only provider the eval runner can call live.
Run with: python -m scripts.run_eval_batch --priority agent-os --all-profiles ...
"""
PRIORITY_SETS: dict[str, list[str]] = {
    # Agent OS's candidates, chosen 2026-12-16.
    "agent-os": [
        "openai/gpt-6-luna",
        "openai/gpt-6.2-sol",
        "openai/gpt-6.3-astra",
    ],
}
