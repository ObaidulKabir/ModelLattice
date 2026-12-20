"""Offering variants identified by their provider's own slug suffix.

OpenRouter publishes some models a second time under a suffixed slug:
- ':free' - a zero-price, rate-limited copy (e.g. 'free-models-per-day'
  quotas). Its $0.00 cost wins every cost comparison and its rate limits
  make it unfit for most production traffic, so recommendations leave it
  out unless the caller opts in (docs/reviews/2026-12-16-quality-
  measurement-review.md, fix 4).
- Any offering with a KNOWN price of $0 for the workload (e.g. OpenRouter's
  "Free Models Router", whose slug has no ':free' suffix) is treated the
  same way: its cost skews comparisons exactly like a ':free' slug does.
  A variable or unknown price is never treated as $0.
- ':batch' - a batch-API-only copy that the chat-completions endpoint
  rejects with HTTP 404, so the eval runner can never call it. It is never
  recommended and carries no connection: OpenRouter lists /api/v1/batches
  as its only endpoint (all 91 of them, checked 2026-12-21).
"""
from app.models.catalog import Offering


def is_free_variant(offering: Offering) -> bool:
    return (offering.provider_model_name or "").endswith(":free")


def is_batch_slug(provider_model_name: str | None) -> bool:
    return (provider_model_name or "").endswith(":batch")


def is_batch_variant(offering: Offering) -> bool:
    return is_batch_slug(offering.provider_model_name)


def is_free_offering(offering: Offering, cost_per_1k_tasks_usd: float | None) -> bool:
    """A ':free' slug, or a known price of exactly $0 (cost None - unknown
    or variable - is never read as free)."""
    return is_free_variant(offering) or cost_per_1k_tasks_usd == 0.0
