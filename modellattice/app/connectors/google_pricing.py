"""Direct-from-Google pricing connector: a real first-party cross-check
against OpenRouter's resale pricing for the same models
(app/connectors/openrouter.py), following the same identity-safety
discipline as app/connectors/openai_pricing.py (read that module's
docstring first).

Fetches https://aistudio.google.com/docs/pricing directly over plain
HTTP (200, no auth). The page's real content is a markdown document
embedded in the HTML, and the pricing tables inside it are HTML tables
written out ESCAPED (`&lt;table&gt;`, `&lt;tr&gt;`, `&lt;td&gt;`), so
they are read as text here, not with an HTML parser.

**Page structure (re-checked live 2026-12-21, after Google changed it).**
Each model has its own `## Name {#anchor}` section. Under the heading
the section links its API model id(s), e.g.
``*[`gemini-4-carbon`](/docs/models/gemini-4-carbon)*``, then has one
escaped table per service tier, each preceded by a plain label line:
`Standard`, `Batch`, `Flex`, `Priority`. Only the `Standard` table is
read. Its header row is `Feature | Free Tier | Paid Tier, per 1M tokens
in USD`; the paid column is found by that header text (and the unit in
it is required), not by position. Only the "Input price" and "Output
price ..." rows are read for prices. Until 2026-12 the same data was in
a `{% tab title="Standard" %}` block of `---`-separated bullet rows
under `## Name {% id="slug" %}` headings; that format is gone.

**Slug.** The section's linked model id when there is exactly one, or
the heading anchor when it is one of the linked ids. The anchor alone
is not always the API id (`{#gemini-robotics-er-2}` links
`gemini-robotics-er-2-preview`), and ingest matches the id against
OpenRouter's `google/{id}`.

**Reading a price cell - never guess.** A paid-tier cell holds one or
more `$amount` clauses, each with optional qualifiers. Each qualifier is
understood or the whole model is skipped:
- a modality label, e.g. `$0.25 (text / image / video) $0.50 (audio)` -
  the clause whose label includes "text" (or an unlabelled one) is the
  text-token price. A cell with no text price (`$10.00 (audio)` for TTS
  output, `$1.25 or $0.0019/min* (audio)` for transcription input) or
  no per-1M price at all (`$0.039 per image*`, `Not applicable`) skips
  the model.
- a dated change, e.g. `$0.75 through December 31, 2026. $1.50 starting
  January 1, 2027.` - the clause in effect on the run's UTC date is
  used, so the price moves on the right day without a code change.
- a prompt-size tier, e.g. `$2.00, prompts <= 200k tokens $4.00,
  prompts > 200k tokens` - the base (`<=`) tier is used, as this
  connector always has: it is the price OpenRouter lists for the same
  models (gemini-2.5-pro 1.25/10 and gemini-3.1-pro-preview 2/12 were
  cross-checked that way when this was built). Only the exact two-tier
  shape is accepted; anything else with a tier is skipped.
- per-unit restatements (`Equivalent to $0.039 per 1K image`) and
  per-minute alternatives (`or $0.0053/min*`) are dropped first.
Both an input and an output price are required; a model without one
(embeddings, Decision models with `Not applicable (0 output tokens)`)
is skipped, never written as 0.

**Governance evidence (UMIM D11), not just pricing.** The same table
has a "Used to improve our products" row - real training-data-policy
evidence. Only the Paid Tier column is used (an Offering here is paid
API access): `[No](/docs/terms)` -> `no_training_on_inputs = True`.
Anything other than Yes/No ("Not available", "N/A") is left unknown.

**A page that yields no rows is a failed run.** If Google changes the
markup again, fetch_raw() finds nothing; app/connectors/registry.py then
reports the run as FAILED instead of a quiet success with 0 rows.

**Why the parsing is anchored to the model's own section.** An
unanchored text search while first exploring this page turned up a
DIFFERENT, wrong pair of numbers for gemini-3.8-flash than its own
section contains - it had landed on an unrelated part of the document.
Every price here is read from the Standard table inside the model's own
`## ` section, and the parse was spot-checked against the live page
(see tests/test_google_pricing.py for the cell shapes it accepts).
"""
import dataclasses
import datetime as dt
import hashlib
import html
import re

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.connectors.base import upsert_price, write_feature_measurement
from app.models.catalog import Offering, Provider
from app.models.measurement import EvidenceSource
from app.models.types import OfferingLifecycle, PriceType

PRICING_URL = "https://aistudio.google.com/docs/pricing"

# One model: "## Gemini Carbon {#gemini-4-carbon}" up to the next "## " heading.
_SECTION_RE = re.compile(
    r"^## [^\n]*?\{#(?P<anchor>[a-z0-9][a-z0-9.\-]*)\}[ \t]*\r?$(?P<body>.*?)(?=^## |\Z)",
    re.MULTILINE | re.DOTALL,
)
# The API model id(s) the section links: [`gemini-4-carbon`](/docs/models/gemini-4-carbon)
_MODEL_ID_RE = re.compile(r"\[`(?P<id>[a-z0-9][a-z0-9.\-]*)`\]\(/docs/models/")
# A plain "Standard" label line, then the escaped table that follows it.
_STANDARD_TABLE_RE = re.compile(
    r"^Standard[ \t]*\r?\n\s*&lt;table&gt;(?P<table>.*?)&lt;/table&gt;", re.MULTILINE | re.DOTALL,
)
_ROW_RE = re.compile(r"&lt;tr&gt;(?P<row>.*?)&lt;/tr&gt;", re.DOTALL)
_CELL_RE = re.compile(r"&lt;(?P<tag>t[hd])&gt;(?P<cell>.*?)&lt;/(?P=tag)&gt;", re.DOTALL)

# Inside one paid-tier cell (already unescaped):
_EQUIVALENT_RE = re.compile(r",?\s*equivalent to\b.*$", re.IGNORECASE)  # "Equivalent to $0.039 per image" - a restatement
_PER_MINUTE_ALT_RE = re.compile(r"\s+or\s+\$\d[\d,]*(?:\.\d+)?/min\*?")  # "$1.25 or $0.0019/min* (audio)"
_CLAUSE_RE = re.compile(r"\$(?P<amount>\d[\d,]*(?:\.\d+)?)(?P<qualifier>[^$]*)")
_MODALITY_RE = re.compile(r"\((?P<label>[^)]*)\)")
_TIER_RE = re.compile(r"prompts\s*(?P<op><=|>)\s*(?P<k>\d+)k(?:\s+tokens)?", re.IGNORECASE)
_DATE = r"(?P<month>[A-Z][a-z]+) (?P<day>\d{1,2}), (?P<year>\d{4})"
_THROUGH_RE = re.compile(r"\bthrough\s+" + _DATE)
_STARTING_RE = re.compile(r"\bstarting\s+" + _DATE)
_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


@dataclasses.dataclass
class PriceRow:
    slug: str
    input_price_per_1m_usd: float
    output_price_per_1m_usd: float
    no_training_on_inputs: bool | None = None  # UMIM D11, from the Paid Tier column only


@dataclasses.dataclass
class _Clause:
    amount: float
    modality: set[str] | None  # words of a "(text / image / video)" label, None if unlabelled
    tier: tuple[str, int] | None  # ("<=", 200) for "prompts <= 200k tokens"
    through: dt.date | None
    starting: dt.date | None


def _cell_text(raw_cell: str) -> str:
    text = html.unescape(raw_cell).replace("\\", " ")  # "\\" is a stray markdown line break on some cells
    return " ".join(text.split())


def _parse_date(m: re.Match) -> dt.date | None:
    if m.group("month") not in _MONTHS:
        return None
    try:
        return dt.date(int(m.group("year")), _MONTHS.index(m.group("month")) + 1, int(m.group("day")))
    except ValueError:
        return None


def _parse_clause(amount: str, qualifier: str) -> _Clause | None:
    """None if any part of the qualifier isn't understood."""
    rest = qualifier

    modality = None
    labels = _MODALITY_RE.findall(rest)
    if len(labels) > 1:
        return None
    if labels:
        modality = set(re.findall(r"[a-z]+", labels[0].lower()))
        rest = _MODALITY_RE.sub(" ", rest)

    tier = None
    if (m := _TIER_RE.search(rest)) is not None:
        tier = (m.group("op"), int(m.group("k")))
        rest = rest[: m.start()] + " " + rest[m.end():]

    through = starting = None
    if (m := _THROUGH_RE.search(rest)) is not None:
        if (through := _parse_date(m)) is None:
            return None
        rest = rest[: m.start()] + " " + rest[m.end():]
    if (m := _STARTING_RE.search(rest)) is not None:
        if (starting := _parse_date(m)) is None:
            return None
        rest = rest[: m.start()] + " " + rest[m.end():]

    if re.search(r"[A-Za-z0-9]", rest):  # e.g. "per image", "per second" - not a per-1M-token price
        return None
    return _Clause(float(amount.replace(",", "")), modality, tier, through, starting)


def _current_text_price(cell: str, today: dt.date) -> float | None:
    """The per-1M-token TEXT price in effect on `today`, or None when the
    cell can't be read that way without guessing (see module docstring)."""
    cell = _PER_MINUTE_ALT_RE.sub("", _EQUIVALENT_RE.sub("", cell))
    clauses = []
    for m in _CLAUSE_RE.finditer(cell):
        clause = _parse_clause(m.group("amount"), m.group("qualifier"))
        if clause is None:
            return None
        clauses.append(clause)
    if not clauses or cell[: cell.index("$")].strip():  # text before the first price, e.g. "5,000 free ... then $14"
        return None

    in_effect = [
        c for c in clauses
        if (c.through is None or today <= c.through) and (c.starting is None or today >= c.starting)
    ]

    if any(c.tier is not None for c in in_effect):
        tiers = sorted((c.tier for c in in_effect if c.tier is not None), key=lambda t: t[0] != "<=")
        if (
            len(in_effect) != 2 or len(tiers) != 2 or any(c.modality is not None for c in in_effect)
            or [op for op, _ in tiers] != ["<=", ">"] or tiers[0][1] != tiers[1][1]
        ):
            return None
        return next(c.amount for c in in_effect if c.tier[0] == "<=")

    text_prices = [c.amount for c in in_effect if c.modality is None or "text" in c.modality]
    return text_prices[0] if len(text_prices) == 1 else None


def _parse_yes_no(text: str) -> bool | None:
    """Strips a markdown link, e.g. "[No](/docs/terms)" -> "No". Returns
    None for anything else ("Not available", "N/A") rather than guess."""
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text).strip()
    if cleaned == "Yes":
        return True
    if cleaned == "No":
        return False
    return None


def _standard_paid_cells(section_body: str) -> dict[str, str] | None:
    """{row label: Paid Tier cell} from the section's Standard table, or
    None when there is no such table with a per-1M-USD paid column."""
    table_m = _STANDARD_TABLE_RE.search(section_body)
    if table_m is None:
        return None
    rows = [
        [_cell_text(c.group("cell")) for c in _CELL_RE.finditer(r.group("row"))]
        for r in _ROW_RE.finditer(table_m.group("table"))
    ]
    if not rows:
        return None
    header = rows[0]
    paid_col = next(
        (i for i, h in enumerate(header) if h.startswith("Paid Tier") and "per 1M tokens in USD" in h), None,
    )
    if paid_col is None:
        return None

    cells: dict[str, str] = {}
    for row in rows[1:]:
        if len(row) != len(header) or row[0] in cells:
            continue
        cells[row[0]] = row[paid_col]
    return cells


def _row_value(cells: dict[str, str], label_prefix: str) -> str | None:
    """The one row whose label starts with the prefix; None if absent or
    ambiguous ("Output price (including thinking tokens)" counts as
    "Output price")."""
    matches = [v for label, v in cells.items() if label.startswith(label_prefix)]
    return matches[0] if len(matches) == 1 else None


def _slug(anchor: str, section_body: str) -> str | None:
    head = section_body.split("&lt;table&gt;", 1)[0]
    model_ids = list(dict.fromkeys(m.group("id") for m in _MODEL_ID_RE.finditer(head)))
    if anchor in model_ids or not model_ids:
        return anchor
    if len(model_ids) == 1:
        return model_ids[0]
    return None  # several ids, none matching the anchor - don't pick one


def parse_pricing_page(raw_text: str, today: dt.date) -> list[PriceRow]:
    rows: list[PriceRow] = []
    seen: set[str] = set()
    for m in _SECTION_RE.finditer(raw_text):
        slug = _slug(m.group("anchor"), m.group("body"))
        if slug is None or slug in seen:
            continue

        cells = _standard_paid_cells(m.group("body"))
        if cells is None:
            continue
        input_cell, output_cell = _row_value(cells, "Input price"), _row_value(cells, "Output price")
        if input_cell is None or output_cell is None:
            continue
        input_price, output_price = _current_text_price(input_cell, today), _current_text_price(output_cell, today)
        if input_price is None or output_price is None:
            continue

        no_training = None
        policy_cell = _row_value(cells, "Used to improve our products")
        if policy_cell is not None:
            paid_tier_value = _parse_yes_no(policy_cell)
            if paid_tier_value is not None:
                no_training = not paid_tier_value  # "used to improve products" = Yes -> no_training_on_inputs = False

        seen.add(slug)
        rows.append(
            PriceRow(
                slug=slug, input_price_per_1m_usd=input_price, output_price_per_1m_usd=output_price,
                no_training_on_inputs=no_training,
            )
        )
    return rows


def fetch_raw(timeout: float = 20.0) -> tuple[list[PriceRow], str, str]:
    resp = httpx.get(PRICING_URL, timeout=timeout, headers={"User-Agent": "modellattice-connector/0.1"})
    resp.raise_for_status()
    raw_text = resp.text
    content_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    return parse_pricing_page(raw_text, dt.datetime.now(dt.timezone.utc).date()), raw_text, content_hash


def ingest_google_pricing(db: Session, rows: list[PriceRow], evidence: EvidenceSource) -> dict:
    """Matches by raw slug against an existing "google/{slug}" Offering
    from the openrouter connector (Google's own slugs match OpenRouter's
    1:1, unlike Anthropic's page which has no slugs). Attaches a new
    direct-Google Offering to the already-known Model; never creates
    one."""
    now = dt.datetime.now(dt.timezone.utc)

    google_provider = db.execute(select(Provider).where(Provider.name == "Google")).scalar_one_or_none()
    if google_provider is None:
        return {"matched": 0, "unmatched": len(rows), "price_points_written": 0, "error": "no 'Google' provider on file yet - run the openrouter connector first"}

    matched = unmatched = price_points_written = governance_measurements_written = 0
    for row in rows:
        known = db.execute(select(Offering).where(Offering.provider_model_name == f"google/{row.slug}")).scalar_one_or_none()
        if known is None:
            unmatched += 1
            continue
        matched += 1

        direct_offering = db.execute(
            select(Offering).where(Offering.provider_id == google_provider.id, Offering.provider_model_name == row.slug)
        ).scalar_one_or_none()
        if direct_offering is None:
            direct_offering = Offering(
                model_id=known.model_id, provider_id=google_provider.id, provider_model_name=row.slug,
                lifecycle=OfferingLifecycle.GENERALLY_AVAILABLE.value,
            )
            db.add(direct_offering)
            db.flush()

        price_points_written += int(upsert_price(db, direct_offering.id, PriceType.INPUT_TOKEN.value, row.input_price_per_1m_usd, evidence.id, now))
        price_points_written += int(upsert_price(db, direct_offering.id, PriceType.OUTPUT_TOKEN.value, row.output_price_per_1m_usd, evidence.id, now))
        governance_measurements_written += int(
            write_feature_measurement(db, direct_offering.id, "no_training_on_inputs_attr", row.no_training_on_inputs, evidence.id, now)
        )
        if row.no_training_on_inputs is not None:
            # Also set on api_features, same denormalized-convenience pattern
            # app/connectors/base.py uses for tool_calling/json_schema_output -
            # this is what the recommender's hard-constraint filter actually
            # reads (app/services/recommender.py); the Measurement above is
            # the evidence trail, not what filtering queries at request time.
            direct_offering.api_features = {**(direct_offering.api_features or {}), "no_training_on_inputs": row.no_training_on_inputs}

    db.commit()
    return {
        "matched": matched, "unmatched": unmatched, "price_points_written": price_points_written,
        "governance_measurements_written": governance_measurements_written,
    }
