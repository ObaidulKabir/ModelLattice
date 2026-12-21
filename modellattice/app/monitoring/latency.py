"""p95 latency from the calls ModelLattice makes itself.

Every evaluation call records how long the answer took (eval_result.latency_ms),
but nothing turned those into the `p95_latency_ms` the latency limit and the
latency objective read, so every latency limit came back "not checked". This
writes them, on the offering:

- one per task profile, and one over all of the offering's calls (for a
  request that names no task profile, such as /v1/select);
- only with at least MIN_CALLS calls that got a response in the last 30
  days. Fewer is unknown, never a guess: a value on file is withdrawn (a
  new row with status unknown) once its calls have aged out.

Not included: calls clients report through /v1/feedback. Their `consent`
field has no defined meaning yet, so they can't go into a figure everyone
sees. Calls go through the host's default routing, so an OpenRouter
offering's figure mixes whichever endpoints served them.
"""
import collections
import dataclasses
import datetime as dt
import math
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.attribute_registry import ensure_attribute_definitions
from app.models.evaluation import EvalResult, EvalRun
from app.models.measurement import EvidenceSource, Measurement
from app.models.types import EvidenceType, MeasurementStatus, SubjectType

ATTRIBUTE = "p95_latency_ms"
WINDOW = dt.timedelta(days=30)
MIN_CALLS = 20
SOURCE_URI = "modellattice:evaluation-call-latency"
METHOD = (
    "95th percentile latency of ModelLattice's own evaluation calls that got a response, over the last 30 days "
    f"(at least {MIN_CALLS} calls), through the host's default routing"
)


@dataclasses.dataclass
class LatencySummary:
    written: int = 0  # a new or changed value
    reconfirmed: int = 0
    withdrawn: int = 0
    too_few_calls: int = 0  # series with some calls, but fewer than MIN_CALLS and nothing on file


def p95(values: list[int]) -> float:
    """Nearest-rank 95th percentile."""
    ordered = sorted(values)
    return float(ordered[math.ceil(0.95 * len(ordered)) - 1])


def _utc(value: dt.datetime) -> dt.datetime:
    return value if value.tzinfo else value.replace(tzinfo=dt.timezone.utc)


def _calls(db: Session, since: dt.datetime) -> dict[tuple[uuid.UUID, str | None], list[int]]:
    rows = db.execute(
        select(EvalRun.offering_id, EvalRun.task_profile_key, EvalRun.task_profile_version,
               EvalResult.latency_ms, EvalResult.raw, EvalResult.created_at)
        .join(EvalRun, EvalRun.id == EvalResult.eval_run_id)
        .where(EvalResult.latency_ms.is_not(None))
    ).all()
    calls: dict[tuple[uuid.UUID, str | None], list[int]] = collections.defaultdict(list)
    for offering_id, key, version, latency_ms, raw, created_at in rows:
        # A call that got no response says nothing about how long an answer takes.
        if (raw or {}).get("infrastructure_failure") or created_at is None or _utc(created_at) < since:
            continue
        calls[(offering_id, f"{key}@{version}")].append(latency_ms)
        calls[(offering_id, None)].append(latency_ms)
    return calls


def _on_file(db: Session) -> dict[tuple[uuid.UUID, str | None], Measurement]:
    rows = db.execute(
        select(Measurement)
        .join(EvidenceSource, EvidenceSource.id == Measurement.evidence_id)
        .where(Measurement.attribute_key == ATTRIBUTE, EvidenceSource.uri == SOURCE_URI)
        .order_by(Measurement.observed_at.desc())
    ).scalars()
    latest: dict[tuple[uuid.UUID, str | None], Measurement] = {}
    for m in rows:
        latest.setdefault((m.subject_id, (m.context or {}).get("task_profile")), m)
    return latest


def refresh_latency(db: Session, now: dt.datetime | None = None) -> LatencySummary:
    now = now or dt.datetime.now(dt.timezone.utc)
    ensure_attribute_definitions(db)
    summary = LatencySummary()
    calls = _calls(db, now - WINDOW)
    on_file = _on_file(db)
    evidence_id: uuid.UUID | None = None

    def _evidence() -> uuid.UUID:
        nonlocal evidence_id
        if evidence_id is None:
            source = EvidenceSource(type=EvidenceType.PLATFORM_EVAL.value, uri=SOURCE_URI, method=METHOD, collected_at=now)
            db.add(source)
            db.flush()
            evidence_id = source.id
        return evidence_id

    def _write(offering_id, profile, **fields) -> None:
        db.add(Measurement(
            subject_type=SubjectType.OFFERING.value, subject_id=offering_id, attribute_key=ATTRIBUTE, unit="ms",
            context={"task_profile": profile} if profile else {}, evidence_id=_evidence(),
            observed_at=now, last_verified_at=now, **fields,
        ))

    for key in sorted(set(calls) | set(on_file), key=str):
        offering_id, profile = key
        latencies = calls.get(key, [])
        latest = on_file.get(key)
        current = latest is not None and latest.status == MeasurementStatus.SUPPORTED.value
        if len(latencies) >= MIN_CALLS:
            value = round(p95(latencies))
            if current and (latest.value or {}).get("raw") == value and latest.sample_size == len(latencies):
                latest.last_verified_at = now
                summary.reconfirmed += 1
            else:
                _write(offering_id, profile, value={"raw": value}, status=MeasurementStatus.SUPPORTED.value,
                       sample_size=len(latencies))
                summary.written += 1
        elif current:
            _write(offering_id, profile, value=None, status=MeasurementStatus.UNKNOWN.value, sample_size=len(latencies),
                   missing_reason=f"{len(latencies)} evaluation calls with a response in the last 30 days, fewer than {MIN_CALLS}")
            summary.withdrawn += 1
        elif latencies:
            summary.too_few_calls += 1
    db.commit()
    return summary
