"""Epoch AI's Benchmarking Hub: benchmark runs Epoch AI did itself, read from
https://epoch.ai/data/benchmark_data.zip (CC BY 4.0: free to use with credit
to Epoch AI). Two of them back knowledge domains (app/capabilities.py):

- GPQA Diamond: 198 multiple-choice questions written by experts in
  physics, chemistry and biology, scored together. Guessing scores 0.25.
- OTIS Mock AIME 2024-2025: competition mathematics with exact answers.

A score is the share answered correctly (0-1), Epoch's "Best score (across
scorers)".

**Identity.** Epoch names a run by the model's API id plus the setting it ran
at: "claude-fable-5-2_xhigh", "gpt-5-2025-08-07_high". This never creates a
Model; a run attaches to one already in the catalog only when:

1. its id without the setting equals, ignoring case, hyphens, dots and
   underscores, the id of an offering of exactly one Model: an OpenRouter
   listing without its "developer/" prefix, or a provider's own API id. A
   ":variant" listing (":free", ":tee") counts only when no plain listing
   has that id: OpenRouter's ":tee" listings are separate Models of the
   same name, and Epoch ran the plain one;
2. or, failing that, its id without a trailing snapshot date does, and Epoch
   ran no other dated snapshot of that model - otherwise which snapshot an
   undated listing serves isn't known;
3. and Epoch's organization and the Model's developer overlap, as in
   app/connectors/epoch_ai.py.

Anything else is skipped and counted, never guessed. Self-hosted, quantized
or third-party-hosted runs ("-gguf", "-together", "-self-hosted") don't
match by design: they aren't the model as its developer serves it.

**Settings.** Epoch runs a model at several reasoning settings. The score
kept is the model's best, the same rule as Artificial Analysis's indexes,
and the run it came from is recorded in the measurement's context: at its
default setting the model may score lower.
"""
import collections
import csv
import dataclasses
import datetime as dt
import hashlib
import io
import re
import uuid
import zipfile

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.connectors.base import published_model_scores, write_measurement_if_changed
from app.connectors.epoch_ai import _developer_names_overlap
from app.models.catalog import Model, Offering, Provider
from app.models.measurement import EvidenceSource, Measurement
from app.models.types import MeasurementStatus, SubjectType

DATASET_URL = "https://epoch.ai/data/benchmark_data.zip"
# File in the archive -> (attribute key, benchmark name).
BENCHMARKS = {
    "gpqa_diamond.csv": ("gpqa_diamond_score", "GPQA Diamond"),
    "otis_mock_aime_2024_2025.csv": ("otis_mock_aime_score", "OTIS Mock AIME 2024-2025"),
}
SCORE_KEYS = tuple(key for key, _ in BENCHMARKS.values())
_SCORE_COLUMN = "Best score (across scorers)"
_REQUIRED_COLUMNS = {"Model version", "Organization", _SCORE_COLUMN}

_SETTING = re.compile(r"_(none|minimal|low|medium|high|xhigh|max|\d+K)$", re.IGNORECASE)
_SNAPSHOT_DATE = re.compile(r"[-_]20\d\d-?\d\d-?\d\d$")


@dataclasses.dataclass
class EpochRun:
    attribute_key: str
    benchmark: str
    model_version: str  # Epoch's id: the API model id, then "_setting" when one was set
    organization: str
    score: float  # share answered correctly, 0-1
    stderr: float | None = None
    run_id: str | None = None
    started_at: str | None = None


def _float(raw: str | None) -> float | None:
    try:
        return float(raw) if raw and raw.strip() else None
    except ValueError:
        return None


def parse_archive(content: bytes) -> list[EpochRun]:
    """Every run of the benchmarks above. A missing file or column raises:
    the archive changed, and reading part of it would withdraw scores that
    are still published."""
    runs: list[EpochRun] = []
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        names = set(archive.namelist())
        for filename, (key, benchmark) in BENCHMARKS.items():
            if filename not in names:
                raise ValueError(f"{filename} is missing from {DATASET_URL}")
            reader = csv.DictReader(io.StringIO(archive.read(filename).decode("utf-8-sig")))
            missing = _REQUIRED_COLUMNS - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{filename} has no column {', '.join(sorted(missing))}")
            for row in reader:
                version, score = (row.get("Model version") or "").strip(), _float(row.get(_SCORE_COLUMN))
                if not version or score is None or not 0 <= score <= 1:
                    continue
                runs.append(EpochRun(
                    attribute_key=key, benchmark=benchmark, model_version=version,
                    organization=(row.get("Organization") or "").strip(), score=score,
                    stderr=_float(row.get("stderr")), run_id=(row.get("id") or "").strip() or None,
                    started_at=(row.get("Started at") or "").strip() or None,
                ))
    return runs


def fetch_raw(timeout: float = 60.0) -> tuple[list[EpochRun], str, str]:
    resp = httpx.get(DATASET_URL, timeout=timeout, follow_redirects=True, headers={"User-Agent": "modellattice-connector/0.1"})
    resp.raise_for_status()
    return parse_archive(resp.content), "", hashlib.sha256(resp.content).hexdigest()


def _key(model_id: str) -> str:
    return re.sub(r"[\s._\-]+", " ", model_id.lower()).strip()


def split_version(version: str) -> tuple[str, str | None]:
    """("claude-fable-5-2_xhigh") -> ("claude-fable-5-2", "xhigh")."""
    m = _SETTING.search(version)
    return (version[:m.start()], m.group(1)) if m else (version, None)


def _catalog(db: Session) -> tuple[dict[str, set[uuid.UUID]], dict[uuid.UUID, str]]:
    """Offering id key -> the Models it belongs to, and each Model's developer."""
    plain: dict[str, set[uuid.UUID]] = collections.defaultdict(set)
    variants: dict[str, set[uuid.UUID]] = collections.defaultdict(set)
    developers: dict[uuid.UUID, str] = {}
    rows = db.execute(
        select(Offering.provider_model_name, Model.id, Provider.name)
        .join(Model, Model.id == Offering.model_id).join(Provider, Provider.id == Model.developer_id)
    )
    for listing, model_id, developer in rows:
        name, variant, _ = listing.split("/", 1)[-1].partition(":")
        (variants if variant else plain)[_key(name)].add(model_id)
        developers[model_id] = developer
    return {key: plain.get(key) or variants[key] for key in plain.keys() | variants.keys()}, developers


@dataclasses.dataclass
class EpochBenchmarkSummary:
    runs_read: int = 0
    runs_matched: int = 0
    models_scored: int = 0
    not_in_catalog: int = 0
    ambiguous_snapshot: int = 0  # an undated listing, and Epoch ran several dated snapshots
    several_models: int = 0  # the id belongs to offerings of more than one Model
    developer_differs: int = 0
    measurements_written: int = 0
    measurements_withdrawn: int = 0


def match_runs(
    runs: list[EpochRun], index: dict[str, set[uuid.UUID]], developers: dict[uuid.UUID, str], summary: EpochBenchmarkSummary,
) -> dict[tuple[uuid.UUID, str], EpochRun]:
    """The best run per (Model, benchmark), by the rules in the module docstring."""
    snapshots: dict[str, set[str]] = collections.defaultdict(set)
    for run in runs:
        model_id, _ = split_version(run.model_version)
        undated = _SNAPSHOT_DATE.sub("", model_id)
        if undated != model_id:
            snapshots[_key(undated)].add(_key(model_id))

    best: dict[tuple[uuid.UUID, str], EpochRun] = {}
    for run in runs:
        model_id, _ = split_version(run.model_version)
        models = index.get(_key(model_id))
        undated = _key(_SNAPSHOT_DATE.sub("", model_id))
        if not models and undated != _key(model_id):
            if len(snapshots[undated]) > 1:
                summary.ambiguous_snapshot += 1
                continue
            models = index.get(undated)
        if not models:
            summary.not_in_catalog += 1
            continue
        if len(models) > 1:
            summary.several_models += 1
            continue
        model = next(iter(models))
        if not any(_developer_names_overlap(org.strip(), developers.get(model, "")) for org in run.organization.split(",")):
            summary.developer_differs += 1
            continue
        summary.runs_matched += 1
        current = best.get((model, run.attribute_key))
        if current is None or run.score > current.score:
            best[(model, run.attribute_key)] = run
    return best


def _context(run: EpochRun) -> dict:
    return {
        "benchmark": run.benchmark, "epoch_model_version": run.model_version, "setting": split_version(run.model_version)[1],
        "stderr": run.stderr, "epoch_run_id": run.run_id, "started_at": run.started_at,
    }


def ingest_epoch_benchmarks(db: Session, runs: list[EpochRun], evidence: EvidenceSource) -> dict:
    now = dt.datetime.now(dt.timezone.utc)
    summary = EpochBenchmarkSummary(runs_read=len(runs))
    published = published_model_scores(db, evidence.uri, SCORE_KEYS)
    best = match_runs(runs, *_catalog(db), summary)
    summary.models_scored = len({model for model, _ in best})
    for (model, key), run in best.items():
        summary.measurements_written += write_measurement_if_changed(
            db, model, key, round(run.score, 4), MeasurementStatus.SUPPORTED.value, evidence.id, now,
            subject_type=SubjectType.MODEL.value, context=_context(run),
        )
    for model, key in published - set(best):
        db.add(Measurement(
            subject_type=SubjectType.MODEL.value, subject_id=model, attribute_key=key, value=None,
            status=MeasurementStatus.UNKNOWN.value, context={},
            missing_reason="Epoch AI no longer publishes a result that matches this model",
            evidence_id=evidence.id, observed_at=now, last_verified_at=now,
        ))
        summary.measurements_withdrawn += 1
    db.commit()
    return dataclasses.asdict(summary)
