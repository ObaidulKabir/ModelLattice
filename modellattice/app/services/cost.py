"""Cost estimation from current price points (UMIM D10, v0.1 Section 4.1).

A task is described by its size (`Workload`): input, output and reasoning
tokens, audio tokens, how much input is read from the provider's cache,
requests and web searches per task. Every charge with a published price is
counted (estimate_task_cost), and the long-context tier the prompt falls
into is applied. A charge the task needs with no price on file makes the
cost unknown, never a smaller number.

Not costed: image, video and file inputs, and image or video outputs. How
many tokens an image takes isn't published per model, and OpenRouter's
`image` price is documented as per image but published at the per-token
prompt rate, so neither reading can be trusted (uncosted_modalities).
"""
import dataclasses
import datetime as dt
import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.catalog import Offering
from app.models.pricing import PricePoint
from app.models.types import OfferingLifecycle, PriceState, PriceType

DEFAULT_AVG_INPUT_TOKENS = 500
DEFAULT_AVG_OUTPUT_TOKENS = 300

PER_1M_TOKENS = "per_1m_tokens"
_UNIT_OF_TYPE = {PriceType.REQUEST.value: "per_request", PriceType.WEB_SEARCH.value: "per_search"}


def unit_for(price_type: str) -> str:
    return _UNIT_OF_TYPE.get(price_type, PER_1M_TOKENS)


def _is_known_price(pp: PricePoint) -> bool:
    """state is the authoritative signal; the amount check is defense in
    depth for any row not written through upsert_price (seed data, a
    migration backfill, a future bypass) - a price is never trusted as a
    number unless BOTH say so."""
    return pp.state == PriceState.KNOWN.value and pp.amount is not None and pp.amount >= 0


def get_current_prices(db: Session, offering_id: uuid.UUID) -> dict[str, PricePoint]:
    """Current (effective_to IS NULL) price points for an offering, keyed by
    price_type. If more than one current row exists for a type (a data
    error), the most recently effective one wins."""
    rows = (
        db.execute(
            select(PricePoint)
            .where(
                PricePoint.offering_id == offering_id, PricePoint.deployment_id.is_(None),
                PricePoint.effective_to.is_(None), PricePoint.min_prompt_tokens.is_(None),
            )
            .order_by(PricePoint.effective_from.desc())
        )
        .scalars()
        .all()
    )
    out: dict[str, PricePoint] = {}
    for row in rows:
        out.setdefault(row.price_type, row)
    return out


def estimate_cost_per_1k_tasks(
    db: Session,
    offering_id: uuid.UUID,
    avg_input_tokens: int = DEFAULT_AVG_INPUT_TOKENS,
    avg_output_tokens: int = DEFAULT_AVG_OUTPUT_TOKENS,
) -> tuple[float | None, float | None]:
    """Returns (cost_per_1k_tasks_usd, pricing_age_hours), or (None, None)
    when either input or output token pricing is unavailable."""
    return cost_from_prices(get_current_prices(db, offering_id), avg_input_tokens, avg_output_tokens)


@dataclasses.dataclass
class PriceBook:
    """One offering's or endpoint's current prices: the base price of each
    type, and long-context tiers (threshold -> prices that replace the base
    for a request whose prompt is strictly over the threshold)."""

    base: dict[str, PricePoint]
    tiers: dict[int, dict[str, PricePoint]] = dataclasses.field(default_factory=dict)

    def for_prompt(self, prompt_tokens: float) -> tuple[dict[str, PricePoint], int | None]:
        over = [t for t in self.tiers if prompt_tokens > t]
        if not over:
            return self.base, None
        tier = max(over)  # only the highest applicable tier applies
        return {**self.base, **self.tiers[tier]}, tier


def _book(rows) -> PriceBook:
    """Rows newest first; if a type has two current rows (a data error),
    the most recently effective one wins."""
    book = PriceBook({}, {})
    for row in rows:
        target = book.base if row.min_prompt_tokens is None else book.tiers.setdefault(row.min_prompt_tokens, {})
        target.setdefault(row.price_type, row)
    return book


def current_price_rows(db: Session, offering_id: uuid.UUID) -> list[PricePoint]:
    """An offering's own current prices, tiers included."""
    return list(db.execute(
        select(PricePoint)
        .where(PricePoint.offering_id == offering_id, PricePoint.deployment_id.is_(None), PricePoint.effective_to.is_(None))
        .order_by(PricePoint.effective_from.desc())
    ).scalars())


def price_book(db: Session, offering_id: uuid.UUID) -> PriceBook:
    return _book(current_price_rows(db, offering_id))


def endpoint_price_books(db: Session, deployment_ids: list[uuid.UUID]) -> dict[uuid.UUID, PriceBook]:
    """Current prices per endpoint (Deployment.route rows), one query."""
    rows: dict[uuid.UUID, list[PricePoint]] = {}
    if deployment_ids:
        for row in db.execute(
            select(PricePoint)
            .where(PricePoint.deployment_id.in_(deployment_ids), PricePoint.effective_to.is_(None))
            .order_by(PricePoint.effective_from.desc())
        ).scalars():
            rows.setdefault(row.deployment_id, []).append(row)
    return {d: _book(r) for d, r in rows.items()}


def endpoint_prices(db: Session, deployment_ids: list[uuid.UUID]) -> dict[uuid.UUID, dict[str, PricePoint]]:
    """Each endpoint's base prices, one per type."""
    return {d: book.base for d, book in endpoint_price_books(db, deployment_ids).items()}


@dataclasses.dataclass
class CostEstimate:
    per_1k_tasks_usd: float | None  # None = unknown: see `missing`
    pricing_age_hours: float | None  # since the stalest price used was last confirmed
    breakdown: dict[str, float]  # per 1,000 tasks, by charge
    missing: list[str]  # charges the task needs that have no price on file
    notes: list[str]  # assumptions made where a specific price wasn't on file
    long_context_tier: int | None = None  # the tier's min_prompt_tokens, when one applied
    evidence_id: uuid.UUID | None = None  # the input price's source


def _size(workload, name: str, default=0):
    return getattr(workload, name, default) or default


def per_request_tokens(workload) -> tuple[float, float]:
    """(prompt, completion) tokens of one request: a task's tokens are
    spread over its requests."""
    requests = _size(workload, "requests_per_task", 1)
    prompt = workload.avg_input_tokens + _size(workload, "avg_audio_input_tokens")
    completion = workload.avg_output_tokens + _size(workload, "avg_reasoning_tokens") + _size(workload, "avg_audio_output_tokens")
    return prompt / requests, completion / requests


def _rate(pp: PricePoint | None, unit: str = PER_1M_TOKENS) -> float | None:
    """USD per token (or per request / search). Any unit other than the
    expected one is a data error, never guessed at, and a non-known price
    (e.g. a variable-price router) has no amount to use. $0 stays valid."""
    if pp is None or pp.unit != unit or not _is_known_price(pp):
        return None
    return pp.amount / 1_000_000 if unit == PER_1M_TOKENS else pp.amount


def _verified(pp: PricePoint) -> dt.datetime:
    at = pp.last_verified_at or pp.effective_from
    return at.replace(tzinfo=dt.timezone.utc) if at.tzinfo is None else at


def estimate_task_cost(book: "PriceBook | dict[str, PricePoint]", workload, now: dt.datetime | None = None) -> CostEstimate:
    """Cost of 1,000 tasks of this size, charge by charge."""
    if not isinstance(book, PriceBook):
        book = PriceBook(book)
    prices, tier = book.for_prompt(per_request_tokens(workload)[0])
    input_pp, output_pp = prices.get(PriceType.INPUT_TOKEN.value), prices.get(PriceType.OUTPUT_TOKEN.value)
    input_rate, output_rate = _rate(input_pp), _rate(output_pp)
    if input_rate is None or output_rate is None:
        return CostEstimate(None, None, {}, ["input and output token prices"], [], tier)

    used, per_task, missing, notes = [input_pp, output_pp], {}, [], []

    def _charge(name: str, quantity: float, price_type: str, unit: str = PER_1M_TOKENS, fallback=None, note=None):
        pp = prices.get(price_type)
        rate = _rate(pp, unit)
        if rate is not None:
            used.append(pp)
            per_task[name] = quantity * rate
        elif fallback is not None:
            per_task[name] = quantity * fallback
            notes.append(note)
        else:
            missing.append(f"{name.replace('_', ' ')} price")

    cached = workload.avg_input_tokens * _size(workload, "cached_input_share", 0.0)
    per_task["input"] = (workload.avg_input_tokens - cached) * input_rate
    if cached:
        _charge("cached_input", cached, PriceType.CACHED_INPUT_TOKEN.value, fallback=input_rate,
                note="cached input costed at the full input price: no cache-read price on file")
    per_task["output"] = workload.avg_output_tokens * output_rate
    if reasoning := _size(workload, "avg_reasoning_tokens"):
        _charge("reasoning", reasoning, PriceType.REASONING_TOKEN.value, fallback=output_rate,
                note="reasoning costed at the output price: no separate reasoning price on file")
    if audio_in := _size(workload, "avg_audio_input_tokens"):
        _charge("audio_input", audio_in, PriceType.AUDIO_INPUT_TOKEN.value)
    if audio_out := _size(workload, "avg_audio_output_tokens"):
        _charge("audio_output", audio_out, PriceType.AUDIO_OUTPUT_TOKEN.value)
    if searches := _size(workload, "web_searches_per_task"):
        _charge("web_search", searches, PriceType.WEB_SEARCH.value, unit="per_search")
    request_pp = prices.get(PriceType.REQUEST.value)
    if _rate(request_pp, "per_request"):  # no per-request fee on file means none is charged
        used.append(request_pp)
        per_task["requests"] = _size(workload, "requests_per_task", 1) * _rate(request_pp, "per_request")

    now = now or dt.datetime.now(dt.timezone.utc)
    age_hours = round((now - min(_verified(pp) for pp in used)).total_seconds() / 3600, 1)
    breakdown = {name: round(cost * 1000, 4) for name, cost in per_task.items()}
    total = None if missing else round(sum(per_task.values()) * 1000, 4)
    return CostEstimate(total, age_hours, breakdown, missing, notes, tier, input_pp.source_evidence_id)


@dataclasses.dataclass
class _TokensOnly:
    avg_input_tokens: int
    avg_output_tokens: int


def cost_from_prices(
    prices: dict[str, PricePoint], avg_input_tokens: int, avg_output_tokens: int, now: dt.datetime | None = None,
) -> tuple[float | None, float | None]:
    """(cost per 1,000 tasks, pricing age) for a task of only input and
    output tokens, from base prices already loaded. A per-request fee on
    file is included."""
    est = estimate_task_cost(PriceBook(prices), _TokensOnly(avg_input_tokens, avg_output_tokens), now)
    return (est.per_1k_tasks_usd, est.pricing_age_hours) if est.per_1k_tasks_usd is not None else (None, None)


NOT_COSTED_INPUTS = ("image", "video", "file")
NOT_COSTED_OUTPUTS = ("image", "video")


def uncosted_modalities(input_modalities, output_modalities, workload) -> list[str]:
    """Parts of a task the cost leaves out: media whose size in tokens isn't
    published per model, and audio the workload gives no token count for."""
    inputs, outputs = set(input_modalities or []), set(output_modalities or [])
    out = [f"{m} input" for m in NOT_COSTED_INPUTS if m in inputs]
    if "audio" in inputs and not _size(workload, "avg_audio_input_tokens"):
        out.append("audio input")
    out += [f"{m} output" for m in NOT_COSTED_OUTPUTS if m in outputs]
    if "audio" in outputs and not _size(workload, "avg_audio_output_tokens"):
        out.append("audio output")
    return out


def pricing_freshness(db: Session, now: dt.datetime | None = None) -> dict:
    """How recently the catalog's current prices were VERIFIED by a source.

    Measured per active offering (deprecated/retired offerings are never
    re-listed by connectors, so counting them would hold the figure down
    forever), against the STALEST of that offering's current price rows -
    a price is only as fresh as its least recently confirmed component.
    Uses last_verified_at, falling back to effective_from for rows that
    predate the column, so it never claims a verification that wasn't
    recorded. An unchanged price still counts as fresh when re-checked;
    measuring last *change* (effective_from) made almost every price look
    stale regardless of how often connectors ran.
    """
    now = now or dt.datetime.now(dt.timezone.utc)
    verified = func.coalesce(PricePoint.last_verified_at, PricePoint.effective_from)
    rows = db.execute(
        select(func.min(verified))
        .join(Offering, Offering.id == PricePoint.offering_id)
        .where(
            PricePoint.effective_to.is_(None),
            PricePoint.deployment_id.is_(None),
            Offering.lifecycle.not_in([OfferingLifecycle.DEPRECATED.value, OfferingLifecycle.RETIRED.value]),
        )
        .group_by(PricePoint.offering_id)
    ).scalars().all()

    def _aware(t: dt.datetime) -> dt.datetime:
        return t.replace(tzinfo=dt.timezone.utc) if t.tzinfo is None else t

    ages_h = [(now - _aware(t)).total_seconds() / 3600 for t in rows if t is not None]
    total = len(ages_h)
    fresh = sum(1 for a in ages_h if a <= 24)
    aging = sum(1 for a in ages_h if 24 < a <= 24 * 7)
    return {
        "priced_active": total,
        "fresh_24h": fresh,
        "aging_7d": aging,
        "stale": total - fresh - aging,
        "fresh_pct": round(100 * fresh / total, 1) if total else 0,
        "most_recent_verification": _aware(max(t for t in rows if t is not None)) if total else None,
    }
