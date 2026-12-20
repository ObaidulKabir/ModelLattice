"""Tests app/connectors/google_pricing.py: reading the escaped HTML
tables of the live page ("## Name {#anchor}" -> plain "Standard" label
-> escaped table, Paid Tier column), the rule that a cell is read only
when every part of it is understood, that a page yielding no rows is a
failed run, and the identity-safety rule - matched by raw slug against
an existing "google/{slug}" Offering from the openrouter connector,
never a new Model.
"""
import datetime as dt

import pytest
from sqlalchemy import select

from app.connectors import registry
from app.connectors.google_pricing import (
    PriceRow,
    _current_text_price,
    _parse_yes_no,
    fetch_raw,
    ingest_google_pricing,
    parse_pricing_page,
)
from app.models.catalog import Model, Offering, Provider
from app.models.measurement import EvidenceSource, Measurement
from app.models.pricing import PricePoint
from app.models.types import EvidenceType

TODAY = dt.date(2026, 12, 21)

# One model section in the page's real format (trimmed from the live page
# on 2026-12-21): the table is written out HTML-escaped, the first data
# row uses <th> cells, and a cell can span lines. The Batch table carries
# different (half) prices and must be ignored.
SAMPLE_SECTION = """## Gemini 3.1 Pro Preview {#gemini-3.1-pro-preview}

*[`gemini-3.1-pro-preview`](/docs/models/gemini-3.1-pro-preview) and
[`gemini-3.1-pro-preview-customtools`](/docs/models/gemini-3.1-pro-preview#gemini-31-pro-preview-customtools)*

Our 3rd generation Pro model.

Standard

&lt;table&gt;
&lt;thead&gt;
&lt;tr&gt;
&lt;th&gt;

Feature

&lt;/th&gt;
&lt;th&gt;

Free Tier

&lt;/th&gt;
&lt;th&gt;

Paid Tier, per 1M tokens in USD

&lt;/th&gt;
&lt;/tr&gt;
&lt;/thead&gt;
&lt;tbody&gt;
&lt;tr&gt;
&lt;th&gt;

Input price

&lt;/th&gt;
&lt;th&gt;

Not available

&lt;/th&gt;
&lt;th&gt;

$2.00, prompts &lt;= 200k tokens
$4.00, prompts &gt; 200k tokens

&lt;/th&gt;
&lt;/tr&gt;
&lt;tr&gt;
&lt;td&gt;

Output price (including thinking tokens)

&lt;/td&gt;
&lt;td&gt;

Not available

&lt;/td&gt;
&lt;td&gt;

$12.00, prompts &lt;= 200k tokens
$18.00, prompts &gt; 200k

&lt;/td&gt;
&lt;/tr&gt;
&lt;tr&gt;
&lt;td&gt;

Used to improve our products

&lt;/td&gt;
&lt;td&gt;

Not available

&lt;/td&gt;
&lt;td&gt;

[No](/docs/terms)

&lt;/td&gt;
&lt;/tr&gt;
&lt;/tbody&gt;
&lt;/table&gt;

Batch

&lt;table&gt;
&lt;thead&gt;
&lt;tr&gt;
&lt;th&gt;Feature&lt;/th&gt;&lt;th&gt;Free Tier&lt;/th&gt;&lt;th&gt;Paid Tier, per 1M tokens in USD&lt;/th&gt;
&lt;/tr&gt;
&lt;/thead&gt;
&lt;tbody&gt;
&lt;tr&gt;&lt;td&gt;Input price&lt;/td&gt;&lt;td&gt;Not available&lt;/td&gt;&lt;td&gt;$1.00&lt;/td&gt;&lt;/tr&gt;
&lt;tr&gt;&lt;td&gt;Output price&lt;/td&gt;&lt;td&gt;Not available&lt;/td&gt;&lt;td&gt;$6.00&lt;/td&gt;&lt;/tr&gt;
&lt;/tbody&gt;
&lt;/table&gt;
"""

PAID_HEADER = ("Feature", "Free Tier", "Paid Tier, per 1M tokens in USD")


def _section(anchor, rows, *, model_ids=None, label="Standard", header=PAID_HEADER):
    """A compact section in the same format; `rows` are (feature, free, paid)."""
    ids = model_ids if model_ids is not None else [anchor]
    links = ", ".join(f"[`{i}`](/docs/models/{i})" for i in ids)
    tr = lambda cells: "&lt;tr&gt;" + "".join(f"&lt;td&gt;\n\n{c}\n\n&lt;/td&gt;" for c in cells) + "&lt;/tr&gt;\n"
    table = "&lt;table&gt;\n" + tr(header) + "".join(tr(r) for r in rows) + "&lt;/table&gt;\n"
    return f"## A Model {{#{anchor}}}\n\n*{links}*\n\n{label}\n\n{table}\n"


def _text_model(anchor, input_paid="$1.00", output_paid="$5.00", **kwargs):
    return _section(anchor, [
        ("Input price", "Free of charge", input_paid),
        ("Output price (including thinking tokens)", "Free of charge", output_paid),
        ("Used to improve our products", "[Yes](/docs/terms)", "[No](/docs/terms)"),
    ], **kwargs)


def test_reads_standard_paid_tier_prices_and_policy_not_batch():
    rows = parse_pricing_page(SAMPLE_SECTION, TODAY)
    assert rows == [PriceRow(slug="gemini-3.1-pro-preview", input_price_per_1m_usd=2.00,
                             output_price_per_1m_usd=12.00, no_training_on_inputs=True)]


def test_section_with_only_a_batch_table_is_skipped():
    assert parse_pricing_page(_text_model("gemini-x", label="Batch"), TODAY) == []


def test_several_models_on_one_page():
    page = "# Gemini Developer API pricing\n\n" + _text_model("gemini-a") + SAMPLE_SECTION + _text_model("gemini-b", "$0.30", "$2.50")
    assert [(r.slug, r.input_price_per_1m_usd, r.output_price_per_1m_usd) for r in parse_pricing_page(page, TODAY)] == [
        ("gemini-a", 1.0, 5.0), ("gemini-3.1-pro-preview", 2.0, 12.0), ("gemini-b", 0.3, 2.5),
    ]


def test_slug_is_the_linked_model_id_when_the_anchor_differs():
    # Live: "## Gemini Robotics ER 2 Preview {#gemini-robotics-er-2}" links gemini-robotics-er-2-preview.
    rows = parse_pricing_page(_text_model("gemini-robotics-er-2", model_ids=["gemini-robotics-er-2-preview"]), TODAY)
    assert [r.slug for r in rows] == ["gemini-robotics-er-2-preview"]


def test_several_linked_ids_none_matching_the_anchor_is_skipped():
    page = _text_model("gemini-live", model_ids=["gemini-live-a", "gemini-live-b"])
    assert parse_pricing_page(page, TODAY) == []


def test_paid_column_is_found_by_its_header_not_its_position():
    page = _section("gemini-x", [
        ("Input price", "$1.00", "Free of charge"),
        ("Output price", "$5.00", "Free of charge"),
    ], header=("Feature", "Paid Tier, per 1M tokens in USD", "Free Tier"))
    assert [(r.input_price_per_1m_usd, r.output_price_per_1m_usd) for r in parse_pricing_page(page, TODAY)] == [(1.0, 5.0)]


def test_table_whose_paid_column_is_not_per_1m_tokens_is_skipped():
    page = _section("gemini-x", [("Input price", "-", "$1.00"), ("Output price", "-", "$5.00")],
                    header=("Feature", "Free Tier", "Paid Tier, per image in USD"))
    assert parse_pricing_page(page, TODAY) == []


@pytest.mark.parametrize("today, expected", [
    (dt.date(2026, 12, 31), (0.75, 3.75)),  # "through December 31" includes that day
    (dt.date(2027, 1, 1), (1.50, 7.50)),
])
def test_dated_price_change_uses_the_price_in_effect_on_the_run_date(today, expected):
    # Live cell for gemini-3.8-flash on 2026-12-21.
    page = _text_model(
        "gemini-3.8-flash",
        "$0.75 through December 31, 2026. $1.50 starting January 1, 2027.",
        "$3.75 through December 31, 2026.\n$7.50 starting January 1, 2027.",
    )
    (row,) = parse_pricing_page(page, today)
    assert (row.input_price_per_1m_usd, row.output_price_per_1m_usd) == expected


def test_prompt_size_tiers_use_the_base_tier_as_before():
    # Same rule the connector has always applied (and OpenRouter's listed
    # price for these models): the "<= 200k" tier, not the long-prompt one.
    assert _current_text_price("$1.25, prompts <= 200k tokens $2.50, prompts > 200k tokens", TODAY) == 1.25
    assert _current_text_price("$10.00, prompts <= 200k tokens $15.00, prompts > 200k", TODAY) == 10.00


@pytest.mark.parametrize("cell, expected", [
    ("$4.00", 4.00),
    ("$0.25 (text / image / video) $0.50 (audio)", 0.25),
    ("$0.30 (text / image / video / audio)", 0.30),
    ("$2.00 (text/image), equivalent to $0.0011 per image*", 2.00),
    ("$7.50 (text and thinking) $30.00 (images) Equivalent to $0.0336 per 1K image, $0.0504 per 2K image", 7.50),
    ("$9.00 (text) $17.50 (video, audio included)*", 9.00),
    ("$0.50 (text) through December 31, 2026. $1.00 (text) starting January 1, 2027.", 0.50),
    ("$1.00 (text / image / video / audio) through December 31, 2026. \\\\ $2.00 (text / image / video / audio) starting January 1, 2027.", 1.00),
])
def test_text_price_is_read_from_cells_that_name_it(cell, expected):
    assert _current_text_price(cell, TODAY) == expected


@pytest.mark.parametrize("cell", [
    "$10.00 (audio)",  # TTS output: audio tokens only
    "$1.25 or $0.0019/min* (audio)",  # transcription input: audio only
    "$0.039 per image*",  # not a per-1M-token price
    "Not applicable (0 output tokens)",
    "Not available",
    "$1.00 $2.00",  # two unlabelled prices - which one?
    "$0.75 through end of year",  # a date we can't read
    "$0.75 through December 31, 2026.",  # (on 2027-01-02 below) expired, nothing replaces it
    "$2.00 (text), prompts <= 200k tokens $4.00 (text), prompts > 200k tokens",  # tier AND modality
    "$1.00, prompts <= 128k $2.00, prompts <= 200k $3.00, prompts > 200k",  # not the two-tier shape
    "5,000 free search requests per month, then $14 per 1,000 requests",
])
def test_cells_without_a_clear_text_price_are_not_guessed(cell):
    assert _current_text_price(cell, dt.date(2027, 1, 2)) is None


@pytest.mark.parametrize("input_paid, output_paid", [
    ("$1.00 (text)", "$20.00 (audio)"),  # TTS
    ("$0.30 (text / image)", "$0.039 per image*"),  # image-only output
    ("$0.10", "Not applicable (0 output tokens)"),  # no output price is not a $0 output price
])
def test_model_is_skipped_when_either_price_is_unclear(input_paid, output_paid):
    assert parse_pricing_page(_text_model("gemini-x", input_paid, output_paid), TODAY) == []


def test_model_without_an_output_row_is_skipped():
    page = _section("gemini-embedding-2", [("Text input price", "Free of charge", "$0.20")])
    assert parse_pricing_page(page, TODAY) == []


def test_parse_yes_no_strips_markdown_link():
    assert _parse_yes_no("[Yes](/docs/terms)") is True
    assert _parse_yes_no("[No](/docs/terms)") is False


def test_parse_yes_no_returns_none_for_not_available():
    # Real values seen live for some models - never guessed as True/False.
    assert _parse_yes_no("Not available") is None
    assert _parse_yes_no("N/A") is None


def test_paid_tier_yes_means_no_training_on_inputs_false():
    page = _section("gemini-x", [
        ("Input price", "-", "$1.00"), ("Output price", "-", "$5.00"),
        ("Used to improve our products", "[No](/docs/terms)", "[Yes](/docs/terms)"),
    ])
    assert parse_pricing_page(page, TODAY)[0].no_training_on_inputs is False


def test_policy_value_that_is_not_yes_or_no_stays_unknown():
    page = _section("gemini-x", [
        ("Input price", "-", "$1.00"), ("Output price", "-", "$5.00"),
        ("Used to improve our products", "N/A", "Not available"),
    ])
    assert parse_pricing_page(page, TODAY)[0].no_training_on_inputs is None


# The format the page used until 2026-12 - it must yield nothing now, and
# that must surface as a failed run (below), not as an "ok" with 0 rows.
OLD_TEMPLATE_PAGE = (
    '## Gemini 2.5 Pro  {% id=&quot;gemini-2.5-pro&quot; %}\n\n'
    '{% tabs %}\n  {% tab title=&quot;Standard&quot; %}\n'
    '  * Input price\n  * Free of charge\n  * $1.25\n\n  ---\n\n'
    '  * Output price\n  * Free of charge\n  * $10.00\n'
    '  {% /tab %}\n{% /tabs %}\n'
)


class _FakeResp:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


def test_fetch_raw_parses_the_fetched_page(monkeypatch):
    import app.connectors.google_pricing as mod

    monkeypatch.setattr(mod.httpx, "get", lambda *a, **k: _FakeResp(SAMPLE_SECTION))
    rows, raw_text, content_hash = fetch_raw()
    assert [r.slug for r in rows] == ["gemini-3.1-pro-preview"]
    assert raw_text == SAMPLE_SECTION
    assert len(content_hash) == 64


def test_page_that_yields_no_rows_is_a_failed_connector_run(monkeypatch):
    import app.connectors.google_pricing as mod

    monkeypatch.setattr(mod.httpx, "get", lambda *a, **k: _FakeResp(OLD_TEMPLATE_PAGE))
    assert fetch_raw()[0] == []

    result = registry.run_connector("google_pricing")
    assert result.ok is False
    assert "no rows" in result.error
    assert mod.PRICING_URL in result.error


def _evidence(db):
    e = EvidenceSource(type=EvidenceType.OFFICIAL_DOC.value, uri="https://example.invalid", collected_at=dt.datetime.now(dt.timezone.utc))
    db.add(e)
    db.flush()
    return e


def _openrouter_known_model(db, slug: str) -> Offering:
    developer = db.execute(select(Provider).where(Provider.name == "Google")).scalar_one_or_none()
    if developer is None:
        developer = Provider(name="Google", type="developer")
        db.add(developer)
        db.flush()
    host = db.execute(select(Provider).where(Provider.name == "OpenRouter")).scalar_one_or_none()
    if host is None:
        host = Provider(name="OpenRouter", type="host")
        db.add(host)
        db.flush()
    model = Model(family=slug.replace("-", " ").title(), developer_id=developer.id, modalities=["text"])
    db.add(model)
    db.flush()
    offering = Offering(model_id=model.id, provider_id=host.id, provider_model_name=f"google/{slug}")
    db.add(offering)
    db.commit()
    return offering


def test_matched_slug_attaches_to_existing_model(db_session):
    known = _openrouter_known_model(db_session, "gemini-2.5-pro")
    evidence = _evidence(db_session)

    summary = ingest_google_pricing(
        db_session, [PriceRow(slug="gemini-2.5-pro", input_price_per_1m_usd=1.25, output_price_per_1m_usd=10.0)], evidence,
    )

    assert summary["matched"] == 1
    assert summary["unmatched"] == 0
    direct = db_session.execute(select(Offering).where(Offering.provider_model_name == "gemini-2.5-pro", Offering.provider_id != known.provider_id)).scalar_one()
    assert direct.model_id == known.model_id
    prices = sorted(p.amount for p in db_session.execute(select(PricePoint).where(PricePoint.offering_id == direct.id)).scalars().all())
    assert prices == [1.25, 10.0]


def test_unmatched_slug_is_skipped_not_guessed(db_session):
    _openrouter_known_model(db_session, "gemini-2.5-pro")
    evidence = _evidence(db_session)
    summary = ingest_google_pricing(
        db_session, [PriceRow(slug="gemini-9-hypothetical", input_price_per_1m_usd=1.0, output_price_per_1m_usd=2.0)], evidence,
    )
    assert summary["matched"] == 0
    assert summary["unmatched"] == 1
    assert db_session.execute(select(Model)).scalars().all().__len__() == 1


def test_governance_measurement_written_on_ingest(db_session):
    _openrouter_known_model(db_session, "gemini-2.5-pro")
    evidence = _evidence(db_session)

    summary = ingest_google_pricing(
        db_session,
        [PriceRow(slug="gemini-2.5-pro", input_price_per_1m_usd=1.25, output_price_per_1m_usd=10.0, no_training_on_inputs=True)],
        evidence,
    )
    assert summary["governance_measurements_written"] == 1

    measurement = db_session.execute(select(Measurement).where(Measurement.attribute_key == "no_training_on_inputs_attr")).scalar_one()
    assert measurement.status == "supported"
    assert measurement.value["raw"] is True


def test_governance_true_sets_api_features_used_by_recommender(db_session):
    """The hard-constraint filter in app/services/recommender.py reads
    offering.api_features, not Measurement - this proves the governance
    data is actually usable for filtering, not just recorded as
    evidence nobody queries."""
    _openrouter_known_model(db_session, "gemini-2.5-pro")
    ingest_google_pricing(
        db_session,
        [PriceRow(slug="gemini-2.5-pro", input_price_per_1m_usd=1.25, output_price_per_1m_usd=10.0, no_training_on_inputs=True)],
        _evidence(db_session),
    )
    # The direct-Google offering's provider_model_name has no "google/"
    # prefix (unlike the OpenRouter one), so this is unambiguous.
    google_offering = db_session.execute(select(Offering).where(Offering.provider_model_name == "gemini-2.5-pro")).scalar_one()
    assert google_offering.api_features.get("no_training_on_inputs") is True


def test_governance_unknown_value_writes_no_measurement(db_session):
    _openrouter_known_model(db_session, "gemini-2.5-pro")
    evidence = _evidence(db_session)

    summary = ingest_google_pricing(
        db_session,
        [PriceRow(slug="gemini-2.5-pro", input_price_per_1m_usd=1.25, output_price_per_1m_usd=10.0, no_training_on_inputs=None)],
        evidence,
    )
    assert summary["governance_measurements_written"] == 0
    assert db_session.execute(select(Measurement)).scalars().all() == []


def test_rerun_with_unchanged_price_writes_nothing_new(db_session):
    _openrouter_known_model(db_session, "gemini-2.5-pro")
    row = PriceRow(slug="gemini-2.5-pro", input_price_per_1m_usd=1.25, output_price_per_1m_usd=10.0)

    first = ingest_google_pricing(db_session, [row], _evidence(db_session))
    second = ingest_google_pricing(db_session, [row], _evidence(db_session))

    assert first["price_points_written"] == 2
    assert second["price_points_written"] == 0
