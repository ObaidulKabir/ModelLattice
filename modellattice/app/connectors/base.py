"""Shared connector pipeline: identity resolution, price history, and
change detection (v0.2 Section 12, week 2: "Connectors for priority
providers and hosts. Pricing history. Identity-resolution rules and
change detection.").

A connector's own job is just to fetch and normalize into `RawOffering`.
`ingest()` below is what every connector shares: find-or-create Provider/
Model/Offering, never UPDATE a price in place (close the old row, insert
a new one - v0.1 Section 12.1/D10), write fresh evidence-backed attribute
Measurements each run, and mark offerings that silently disappeared from
a run as deprecated rather than deleting them.
"""
import dataclasses
import datetime as dt
import uuid
from collections.abc import Callable, Sequence

from sqlalchemy import Row, select
from sqlalchemy.orm import Session

from app.models.catalog import Deployment, Model, Offering, Provider
from app.models.measurement import EvidenceSource, Measurement
from app.models.pricing import PricePoint
from app.models.types import EvidenceType, MeasurementStatus, OfferingLifecycle, PriceState, PriceType, ProviderType, SubjectType
from app.services.cost import PER_1M_TOKENS, unit_for


@dataclasses.dataclass
class RawEndpoint:
    """One company serving a listing (OpenRouter's endpoints API). Prices
    in USD per token, like RawOffering."""

    route: str  # the tag that sends a request to exactly this endpoint
    host_name: str
    quantization: str | None = None  # None = not published
    service_tier: str | None = None  # None = standard
    status: int | None = None
    context_tokens: int | None = None
    max_output_tokens: int | None = None
    supports_tool_calling: bool | None = None
    supports_json_schema_output: bool | None = None
    price_input_per_token_usd: float | None = None
    price_output_per_token_usd: float | None = None
    uptime_1d: float | None = None  # percent of requests that succeeded over the last day
    extra_prices: dict[str, float] | None = None  # see RawOffering
    price_tiers: dict[int, dict[str, float]] | None = None


@dataclasses.dataclass
class RawOffering:
    """What a connector must produce per model it discovers. Prices are in
    USD per single token (not per 1M); `ingest()` does the unit conversion
    so every connector reports in the same natural unit it was given.

    The three *_index fields are third-party relative benchmark scores
    (e.g. Artificial Analysis's intelligence/coding/agentic indices, as
    bundled in OpenRouter's own catalog response) - NOT the connector's
    own official_doc evidence, so `ingest()` attributes them to a
    separate THIRD_PARTY EvidenceSource rather than the catalog listing's
    own evidence row. They populate UMIM D03 (reasoning), D04 (task
    competency) and D06 (agentic capability) respectively - all three
    previously unpopulated for any real offering."""

    developer_name: str
    model_family: str
    model_version: str | None
    provider_model_name: str  # the id the host's own API expects
    modalities: list[str]
    context_length: int | None
    supports_tool_calling: bool | None  # None = no reliable signal either way
    supports_json_schema_output: bool | None
    supports_vision_input: bool | None
    supports_audio_input: bool | None = None
    supports_audio_output: bool | None = None
    supports_video_input: bool | None = None
    price_input_per_token_usd: float | None = None
    price_output_per_token_usd: float | None = None
    intelligence_index: float | None = None  # third-party, D03
    coding_index: float | None = None  # third-party, D04
    agentic_index: float | None = None  # third-party, D06
    # Artificial Analysis's domain indexes (legal_index, ...), by attribute
    # key; stored like the three above. None = not read by this connector.
    domain_indexes: dict[str, float] | None = None
    # What the model can PRODUCE (OpenRouter architecture.output_modalities),
    # e.g. ['text'] or ['audio']. None = no signal. The eval runner needs text.
    output_modalities: list[str] | None = None
    # The companies serving this listing. None = not read this run (the
    # endpoints on file are kept); [] = the host lists none.
    endpoints: list[RawEndpoint] | None = None
    endpoints_source_uri: str | None = None
    # Prices beyond input and output tokens: price_type -> amount in its unit
    # (per 1M tokens, per request, per search). None = not read by this
    # connector (nothing on file is closed); {} = none published.
    extra_prices: dict[str, float] | None = None
    # Long-context tiers: min_prompt_tokens -> {price_type: amount}. Each
    # replaces the base prices for a request whose prompt is over it.
    price_tiers: dict[int, dict[str, float]] | None = None


@dataclasses.dataclass
class IngestSummary:
    host_provider: str
    offerings_seen: int = 0
    providers_created: int = 0
    models_created: int = 0
    offerings_created: int = 0
    price_points_written: int = 0
    measurements_written: int = 0
    measurements_withdrawn: int = 0
    offerings_deprecated: int = 0
    offerings_reactivated: int = 0
    endpoints_seen: int = 0
    endpoints_created: int = 0
    endpoints_retired: int = 0
    endpoint_prices_written: int = 0
    endpoint_reads_failed: int = 0  # listings whose endpoints couldn't be read this run (those on file are kept)
    prices_closed: int = 0  # extra prices and tiers no longer published (effective_to set, never deleted)


def _get_or_create_provider(db: Session, name: str, ptype: str) -> Provider:
    existing = db.execute(select(Provider).where(Provider.name == name)).scalar_one_or_none()
    if existing:
        return existing
    provider = Provider(name=name, type=ptype)
    db.add(provider)
    db.flush()
    return provider


def _get_or_create_model(db: Session, developer_id: uuid.UUID, family: str, version: str | None, modalities: list[str]) -> tuple[Model, bool]:
    existing = db.execute(
        select(Model).where(Model.developer_id == developer_id, Model.family == family, Model.version == version)
    ).scalar_one_or_none()
    if existing:
        existing.modalities = modalities  # OpenRouter is authoritative for current support
        return existing, False
    model = Model(developer_id=developer_id, family=family, version=version, modalities=modalities)
    db.add(model)
    db.flush()
    return model, True


def _get_or_create_offering(db: Session, model_id: uuid.UUID, provider_id: uuid.UUID, provider_model_name: str) -> tuple[Offering, bool]:
    existing = db.execute(
        select(Offering).where(Offering.provider_id == provider_id, Offering.provider_model_name == provider_model_name)
    ).scalar_one_or_none()
    if existing:
        return existing, False
    offering = Offering(model_id=model_id, provider_id=provider_id, provider_model_name=provider_model_name)
    db.add(offering)
    db.flush()
    return offering, True


def upsert_price(
    db: Session, offering_id: uuid.UUID, price_type: str, amount_per_1m: float,
    evidence_id: uuid.UUID | Callable[[], uuid.UUID], now: dt.datetime, deployment_id: uuid.UUID | None = None,
    unit: str = PER_1M_TOKENS, min_prompt_tokens: int | None = None,
) -> bool:
    """Returns True if a new price_point row was written (price changed or
    this is the first observation). With `deployment_id`, the price of that
    one endpoint; without it, the offering's own price. `amount_per_1m` is
    in `unit` (per 1M tokens unless stated), and `min_prompt_tokens` makes it
    a long-context tier.

    A negative amount is never a real price - every connector that reaches
    here reports per-token prices straight from a source, and the only
    documented real-world cause is OpenRouter's variable-price routers
    (e.g. openrouter/auto), whose "-1 per token" means "depends on the
    routed model". Recorded as PriceState.VARIABLE with amount=None, never
    as the literal sentinel number (which would read as -$1,000,000 per 1M
    tokens and corrupt any cost comparison that trusted it)."""
    state = PriceState.VARIABLE.value if amount_per_1m < 0 else PriceState.KNOWN.value
    stored_amount = None if state == PriceState.VARIABLE.value else amount_per_1m

    current = db.execute(
        select(PricePoint).where(
            PricePoint.offering_id == offering_id, PricePoint.price_type == price_type, PricePoint.effective_to.is_(None),
            PricePoint.deployment_id.is_(None) if deployment_id is None else PricePoint.deployment_id == deployment_id,
            PricePoint.min_prompt_tokens.is_(None) if min_prompt_tokens is None else PricePoint.min_prompt_tokens == min_prompt_tokens,
        )
    ).scalar_one_or_none()
    unchanged = (
        current is not None and current.unit == unit and current.state == state
        and (state != PriceState.KNOWN.value or abs(current.amount - stored_amount) < 1e-9)
    )
    if unchanged:
        current.last_verified_at = now  # re-confirmed, so it is fresh even though nothing changed
        return False  # unchanged; don't spam history
    if current:
        current.effective_to = now
    if callable(evidence_id):  # evidence created only when something is written
        evidence_id = evidence_id()
    db.add(
        PricePoint(
            offering_id=offering_id, price_type=price_type, unit=unit, deployment_id=deployment_id,
            min_prompt_tokens=min_prompt_tokens, amount=stored_amount, state=state, effective_from=now,
            last_verified_at=now, source_evidence_id=evidence_id,
        )
    )
    return True


def upsert_extra_prices(
    db: Session, offering_id: uuid.UUID, extra: dict[str, float], tiers: dict[int, dict[str, float]],
    evidence_id: uuid.UUID | Callable[[], uuid.UUID], now: dt.datetime, summary: "IngestSummary",
    deployment_id: uuid.UUID | None = None,
) -> int:
    """Stores prices beyond the base input and output token prices (other
    charges, and long-context tiers) for an offering or one endpoint, and
    closes any the source no longer publishes. Returns rows written."""
    written, published = 0, set()
    for price_type, amount in extra.items():
        written += upsert_price(db, offering_id, price_type, amount, evidence_id, now, deployment_id, unit_for(price_type))
        published.add((price_type, None))
    for threshold, prices in tiers.items():
        for price_type, amount in prices.items():
            written += upsert_price(
                db, offering_id, price_type, amount, evidence_id, now, deployment_id, unit_for(price_type), threshold,
            )
            published.add((price_type, threshold))
    base = {PriceType.INPUT_TOKEN.value, PriceType.OUTPUT_TOKEN.value}
    for row in db.execute(
        select(PricePoint).where(
            PricePoint.offering_id == offering_id, PricePoint.effective_to.is_(None),
            PricePoint.deployment_id.is_(None) if deployment_id is None else PricePoint.deployment_id == deployment_id,
        )
    ).scalars():
        if row.min_prompt_tokens is None and row.price_type in base:
            continue  # the base prices, written separately
        if (row.price_type, row.min_prompt_tokens) not in published:
            row.effective_to = now
            summary.prices_closed += 1
    return written


# Connectors run every 6 hours. A source that hasn't repeated its value for
# this long no longer counts as disagreeing: it was dropped, or its address
# changed, and it must not keep a live source's value marked as conflicting.
SOURCE_CURRENT_DAYS = 7


def _is_current(row: Measurement, now: dt.datetime) -> bool:
    confirmed = row.last_verified_at or row.observed_at
    if confirmed is None:
        return False
    if confirmed.tzinfo is None:  # SQLite (tests) drops the timezone
        confirmed = confirmed.replace(tzinfo=dt.timezone.utc)
    return now - confirmed <= dt.timedelta(days=SOURCE_CURRENT_DAYS)


def _source_key(evidence: EvidenceSource | None) -> tuple[str | None, str | None]:
    """Which source a piece of evidence came from. Every connector run adds
    its own EvidenceSource row, so the row id can't answer that."""
    return (evidence.type, evidence.uri) if evidence else (None, None)


def _history(db: Session, subject_id: uuid.UUID, attribute_key: str, subject_type: str) -> Sequence[Row]:
    """(Measurement, its EvidenceSource or None) for every row of one
    attribute of one subject, newest first."""
    return db.execute(
        select(Measurement, EvidenceSource)
        .outerjoin(EvidenceSource, EvidenceSource.id == Measurement.evidence_id)
        .where(
            Measurement.subject_type == subject_type,
            Measurement.subject_id == subject_id,
            Measurement.attribute_key == attribute_key,
        )
        .order_by(Measurement.observed_at.desc())
    ).all()


def write_measurement_if_changed(
    db: Session, subject_id: uuid.UUID, attribute_key: str, value: object, status: str,
    evidence_id: uuid.UUID, now: dt.datetime, subject_type: str = SubjectType.OFFERING.value,
    context: dict | None = None,
) -> bool:
    """Append-only, but not noisily so: a fresh row is only written when
    the value or status actually differs from the latest one on file.
    Otherwise a connector re-run on an unchanged catalog would duplicate
    every measurement every time with zero new information. An unchanged
    value gets a new `last_verified_at` instead.

    "Latest" means the latest from the SAME source. If another current
    source's latest value differs, the row is written as CONFLICTING, which
    readers treat as unknown: whichever connector ran last must not win
    silently. Once the sources agree again, the next run writes a normal row.

    `subject_type` defaults to Offering (every existing caller writes
    per-offering attributes); pass SubjectType.MODEL.value for an
    attribute that belongs to the canonical Model itself regardless of
    which host serves it (e.g. parameter count - app/connectors/epoch_ai.py).
    `context` records how the value was obtained (e.g. which benchmark run);
    a changed context is new information and gets a new row too."""
    history = _history(db, subject_id, attribute_key, subject_type)
    latest_by_source: dict[tuple, tuple[Measurement, EvidenceSource | None]] = {}
    for row, evidence in history:
        latest_by_source.setdefault(_source_key(evidence), (row, evidence))
    own, _ = latest_by_source.pop(_source_key(db.get(EvidenceSource, evidence_id)), (None, None))

    disagreeing = [
        (row, evidence) for row, evidence in latest_by_source.values()
        if row.status != MeasurementStatus.UNKNOWN.value and (row.value or {}).get("raw") != value and _is_current(row, now)
    ]
    reason = None
    if disagreeing:
        status = MeasurementStatus.CONFLICTING.value
        reason = "another source disagrees: " + "; ".join(
            f"{(row.value or {}).get('raw')} ({evidence.uri if evidence else 'source not recorded'})" for row, evidence in disagreeing
        )

    unchanged = (
        own is not None and own.status == status and (own.value or {}).get("raw") == value
        and (context is None or (own.context or {}) == context)
    )
    # Readers take the newest row. If that is another source's withdrawal, this
    # still-valid value needs a newer row to be seen.
    hidden = bool(history) and history[0][0] is not own and history[0][0].status == MeasurementStatus.UNKNOWN.value
    if unchanged and not hidden:
        own.last_verified_at = now
        return False
    db.add(
        Measurement(
            subject_type=subject_type, subject_id=subject_id, attribute_key=attribute_key,
            value={"raw": value}, status=status, missing_reason=reason, context=context or {}, evidence_id=evidence_id,
            observed_at=now, last_verified_at=now,
        )
    )
    return True


def write_feature_measurement(
    db: Session, subject_id: uuid.UUID, attribute_key: str, supported: bool | None, evidence_id: uuid.UUID,
    now: dt.datetime, subject_type: str = SubjectType.OFFERING.value,
) -> bool:
    if supported is None:
        return False  # no reliable signal either way; writing "unknown" every run would just be noise
    status = MeasurementStatus.SUPPORTED.value if supported else MeasurementStatus.UNSUPPORTED.value
    return write_measurement_if_changed(db, subject_id, attribute_key, supported, status, evidence_id, now, subject_type)


# Scores the catalog passes on from a third party (RawOffering's *_index
# fields). They describe the model, whoever serves it, so they are stored on
# the Model (migration b5d2f8a3c917 moved the older per-offering rows).
_BENCHMARK_KEYS = ("intelligence_index", "coding_index", "agentic_index")
DOMAIN_INDEX_KEYS = (
    "engineering_index", "healthcare_and_medical_index", "legal_index",
    "finance_and_accounting_index", "economics_index", "strategy_and_ops_index",
)
_ALL_INDEX_KEYS = _BENCHMARK_KEYS + DOMAIN_INDEX_KEYS


def _index_values(raw: RawOffering) -> dict[str, float]:
    values = {key: getattr(raw, key) for key in _BENCHMARK_KEYS}
    values.update({key: raw.domain_indexes.get(key) for key in DOMAIN_INDEX_KEYS} if raw.domain_indexes else {})
    return {key: value for key, value in values.items() if value is not None}


def published_model_scores(
    db: Session, source_uri: str | None, keys: Sequence[str] = _ALL_INDEX_KEYS,
) -> set[tuple[uuid.UUID, str]]:
    """(model, score) pairs whose newest row from this third-party source
    still holds a value, so that a score the source has stopped publishing
    can be withdrawn."""
    newest: dict[tuple[uuid.UUID, str], str] = {}
    for subject_id, key, status in db.execute(
        select(Measurement.subject_id, Measurement.attribute_key, Measurement.status)
        .join(EvidenceSource, EvidenceSource.id == Measurement.evidence_id)
        .where(
            Measurement.subject_type == SubjectType.MODEL.value, Measurement.attribute_key.in_(keys),
            EvidenceSource.type == EvidenceType.THIRD_PARTY.value, EvidenceSource.uri == source_uri,
        )
        .order_by(Measurement.observed_at.desc())
    ):
        newest.setdefault((subject_id, key), status)
    return {pair for pair, status in newest.items() if status != MeasurementStatus.UNKNOWN.value}


def _endpoint_state(raw: RawEndpoint) -> dict:
    features = {}
    if raw.supports_tool_calling is not None:
        features["tool_calling"] = raw.supports_tool_calling
    if raw.supports_json_schema_output is not None:
        features["json_schema_output"] = raw.supports_json_schema_output
    return {
        "host_name": raw.host_name, "quantization": raw.quantization, "service_tier": raw.service_tier,
        "status": raw.status, "context_tokens": raw.context_tokens, "max_output_tokens": raw.max_output_tokens,
        "features": features,
    }


def ingest_endpoints(
    db: Session, offering: Offering, endpoints: list[RawEndpoint], source_uri: str | None, now: dt.datetime,
    summary: IngestSummary,
) -> None:
    """Stores a listing's endpoints as endpoint Deployments of its Offering.
    An endpoint no longer listed is retired (kept, with retired_at), and
    comes back if it is listed again. A new EvidenceSource is written only
    when something changed; an unchanged endpoint or price is re-confirmed
    (last_verified_at)."""
    evidence_id: uuid.UUID | None = None

    def _evidence() -> uuid.UUID:
        nonlocal evidence_id
        if evidence_id is None:
            source = EvidenceSource(
                type=EvidenceType.OFFICIAL_DOC.value, uri=source_uri, collected_at=now,
                method="per-provider endpoints of one listing, as the host publishes them",
            )
            db.add(source)
            db.flush()
            evidence_id = source.id
        return evidence_id

    on_file = {
        d.route: d for d in db.execute(
            select(Deployment).where(Deployment.offering_id == offering.id, Deployment.route.is_not(None))
        ).scalars()
    }
    listed: set[str] = set()
    for raw in endpoints:
        summary.endpoints_seen += 1
        listed.add(raw.route)
        state = _endpoint_state(raw)
        deployment = on_file.get(raw.route)
        if deployment is None:
            deployment = Deployment(offering_id=offering.id, route=raw.route, source_evidence_id=_evidence(), **state)
            db.add(deployment)
            db.flush()
            summary.endpoints_created += 1
        elif deployment.retired_at is not None or any(getattr(deployment, k) != v for k, v in state.items()):
            for key, value in state.items():
                setattr(deployment, key, value)
            deployment.retired_at = None
            deployment.source_evidence_id = _evidence()
        deployment.last_verified_at = now
        deployment.uptime_1d = raw.uptime_1d  # an operating statistic: refreshed, no new evidence
        for price_type, per_token in (
            (PriceType.INPUT_TOKEN.value, raw.price_input_per_token_usd),
            (PriceType.OUTPUT_TOKEN.value, raw.price_output_per_token_usd),
        ):
            if per_token is not None:
                summary.endpoint_prices_written += int(
                    upsert_price(db, offering.id, price_type, per_token * 1_000_000, _evidence, now, deployment.id)
                )
        if raw.extra_prices is not None or raw.price_tiers is not None:
            summary.endpoint_prices_written += upsert_extra_prices(
                db, offering.id, raw.extra_prices or {}, raw.price_tiers or {}, _evidence, now, summary, deployment.id,
            )
    for route, deployment in on_file.items():
        if route not in listed and deployment.retired_at is None:
            deployment.retired_at = now
            summary.endpoints_retired += 1


def ingest(db: Session, host_provider_name: str, host_provider_type: str, items: list[RawOffering], evidence: EvidenceSource) -> IngestSummary:
    now = dt.datetime.now(dt.timezone.utc)
    summary = IngestSummary(host_provider=host_provider_name)

    host_provider = _get_or_create_provider(db, host_provider_name, host_provider_type)
    db.flush()
    seen_offering_ids: set[uuid.UUID] = set()
    published_benchmarks = published_model_scores(db, evidence.uri)
    # Per model: its scores from every listing of it in this run (a model can
    # be listed more than once, e.g. with a :free copy).
    model_scores: dict[uuid.UUID, dict[str, float]] = {}

    # Lazily created only if at least one item actually carries a benchmark
    # score, or lost one - a separate THIRD_PARTY evidence row, since Artificial
    # Analysis (not this connector's own host) produced these numbers.
    benchmark_evidence: EvidenceSource | None = None

    def _benchmark_evidence() -> EvidenceSource:
        nonlocal benchmark_evidence
        if benchmark_evidence is None:
            benchmark_evidence = EvidenceSource(
                type=EvidenceType.THIRD_PARTY.value,
                uri=evidence.uri,
                method=(
                    f"{host_provider_name} catalog: bundled Artificial Analysis benchmark indexes. "
                    "Source: Artificial Analysis (artificialanalysis.ai) via OpenRouter (openrouter.ai/rankings)"
                ),
                collected_at=now,
            )
            db.add(benchmark_evidence)
            db.flush()
        return benchmark_evidence

    for raw in items:
        summary.offerings_seen += 1

        existing_dev = db.execute(select(Provider).where(Provider.name == raw.developer_name)).scalar_one_or_none()
        developer = existing_dev or _get_or_create_provider(db, raw.developer_name, ProviderType.DEVELOPER.value)
        if existing_dev is None:
            summary.providers_created += 1

        model, model_created = _get_or_create_model(db, developer.id, raw.model_family, raw.model_version, raw.modalities)
        if model_created:
            summary.models_created += 1

        offering, offering_created = _get_or_create_offering(db, model.id, host_provider.id, raw.provider_model_name)
        if offering_created:
            summary.offerings_created += 1
        if offering.lifecycle == OfferingLifecycle.DEPRECATED.value:
            offering.lifecycle = OfferingLifecycle.GENERALLY_AVAILABLE.value
            summary.offerings_reactivated += 1
        elif offering_created:
            offering.lifecycle = OfferingLifecycle.GENERALLY_AVAILABLE.value

        if raw.context_length is not None:
            offering.limits = {**(offering.limits or {}), "max_context_tokens": raw.context_length}
        features = dict(offering.api_features or {})
        if raw.supports_tool_calling is not None:
            features["tool_calling"] = raw.supports_tool_calling
        if raw.supports_json_schema_output is not None:
            features["json_schema_output"] = raw.supports_json_schema_output
        if raw.output_modalities:
            features["output_modalities"] = sorted(raw.output_modalities)
        offering.api_features = features

        seen_offering_ids.add(offering.id)

        if raw.price_input_per_token_usd is not None:
            changed = upsert_price(db, offering.id, PriceType.INPUT_TOKEN.value, raw.price_input_per_token_usd * 1_000_000, evidence.id, now)
            summary.price_points_written += int(changed)
        if raw.price_output_per_token_usd is not None:
            changed = upsert_price(db, offering.id, PriceType.OUTPUT_TOKEN.value, raw.price_output_per_token_usd * 1_000_000, evidence.id, now)
            summary.price_points_written += int(changed)
        if raw.extra_prices is not None or raw.price_tiers is not None:
            summary.price_points_written += upsert_extra_prices(
                db, offering.id, raw.extra_prices or {}, raw.price_tiers or {}, evidence.id, now, summary,
            )

        written = 0
        written += write_feature_measurement(db, offering.id, "supports_tool_calling", raw.supports_tool_calling, evidence.id, now)
        written += write_feature_measurement(db, offering.id, "supports_json_schema_output", raw.supports_json_schema_output, evidence.id, now)
        written += write_feature_measurement(db, offering.id, "supports_vision_input", raw.supports_vision_input, evidence.id, now)
        written += write_feature_measurement(db, offering.id, "supports_audio_input", raw.supports_audio_input, evidence.id, now)
        written += write_feature_measurement(db, offering.id, "supports_audio_output", raw.supports_audio_output, evidence.id, now)
        written += write_feature_measurement(db, offering.id, "supports_video_input", raw.supports_video_input, evidence.id, now)
        if raw.context_length is not None:
            written += write_measurement_if_changed(
                db, offering.id, "max_context_tokens", raw.context_length,
                MeasurementStatus.SUPPORTED.value, evidence.id, now,
            )

        scores = model_scores.setdefault(model.id, {})
        for attr_key, value in _index_values(raw).items():
            scores.setdefault(attr_key, value)

        if raw.endpoints is None:
            if raw.endpoints_source_uri:  # asked for but not read; a listing never asked about isn't counted
                summary.endpoint_reads_failed += 1
        else:
            ingest_endpoints(db, offering, raw.endpoints, raw.endpoints_source_uri, now, summary)

        summary.measurements_written += written

    for model_id, scores in model_scores.items():
        for attr_key in _ALL_INDEX_KEYS:
            if attr_key in scores:
                summary.measurements_written += write_measurement_if_changed(
                    db, model_id, attr_key, scores[attr_key], MeasurementStatus.SUPPORTED.value,
                    _benchmark_evidence().id, now, subject_type=SubjectType.MODEL.value,
                )
            elif (model_id, attr_key) in published_benchmarks:
                # Without this, a discontinued score would be ranked on forever.
                db.add(
                    Measurement(
                        subject_type=SubjectType.MODEL.value, subject_id=model_id, attribute_key=attr_key,
                        value=None, status=MeasurementStatus.UNKNOWN.value, context={},
                        missing_reason="its source no longer publishes this score",
                        evidence_id=_benchmark_evidence().id, observed_at=now, last_verified_at=now,
                    )
                )
                summary.measurements_withdrawn += 1

    # Change detection: anything this host previously listed that did not
    # show up in this run is presumed withdrawn, not deleted (v0.2 Section
    # 12.3: projections are corrected, never silently dropped).
    stale = db.execute(
        select(Offering).where(Offering.provider_id == host_provider.id, Offering.lifecycle != OfferingLifecycle.RETIRED.value)
    ).scalars().all()
    for off in stale:
        if off.id not in seen_offering_ids and off.lifecycle != OfferingLifecycle.DEPRECATED.value:
            off.lifecycle = OfferingLifecycle.DEPRECATED.value
            summary.offerings_deprecated += 1

    db.commit()
    return summary
