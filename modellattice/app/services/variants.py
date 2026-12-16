"""Offering variants identified by their provider's own slug suffix.

OpenRouter publishes some models a second time under a suffixed slug:
- ':free' - a zero-price, rate-limited copy (e.g. 'free-models-per-day'
  quotas). Its $0.00 cost wins every cost comparison and its rate limits
  make it unfit for most production traffic, so recommendations leave it
  out unless the caller opts in (docs/reviews/2026-12-16-quality-
  measurement-review.md, fix 4).
- ':batch' - a batch-API-only copy that the chat-completions endpoint
  rejects with HTTP 404, so the eval runner can never call it.
"""
from app.models.catalog import Offering


def is_free_variant(offering: Offering) -> bool:
    return (offering.provider_model_name or "").endswith(":free")


def is_batch_variant(offering: Offering) -> bool:
    return (offering.provider_model_name or "").endswith(":batch")
