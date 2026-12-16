"""One-off correction of published task_quality_score measurements built
before the 2026-12-16 fixes (docs/reviews/2026-12-16-quality-measurement-
review.md, fixes 1, 2 and 6).

Before the fix, app/evals/runner.py averaged every failed provider call
(HTTP 402 out of credits, 429 rate limit, 404 no endpoint, timeouts) into
the published score as a 0.0, rated the result S3 from 3-5 tasks, and gave
it a normal-approximation interval that was zero-width whenever all tasks
scored alike. This script recomputes every platform-eval measurement from
its own EvalResult rows, with the current rules:

- Failed provider calls and judge failures are dropped from the sample
  (EvalResult.score/passed set to None, raw marked infrastructure_failure
  / judge_failure). Model failures - invalid JSON, failing tests, a wrong
  or missing tool call - still score 0: they are evidence about the model.
- Mean, 95% Wilson interval, pass rate and maturity are recomputed
  (app/evals/stats.py). Today's 3-5 task samples become S2.
- A measurement left with no scored task is WITHDRAWN: status becomes
  not_evaluated and raw becomes null - never a zero. The old value is kept
  under value.previous, so the correction is auditable.
- Substitution relationships inferred from a changed measurement
  (app/relationships/infer.py, evidence "measurement:<id>") are removed:
  they were derived from the wrong numbers. They are derived data -
  `infer_substitution_from_evidence` rebuilds them from corrected scores
  (--reinfer does that here).

Dry run by default; --apply writes.

    python -m scripts.recompute_eval_scores            # report only
    python -m scripts.recompute_eval_scores --apply --reinfer
"""
import argparse
import sys
import uuid
from collections import Counter

from sqlalchemy import select

from app.db import SessionLocal
from app.evals.runner import _quality_value
from app.evals.stats import MIN_SAMPLES_FOR_S3, confidence_interval, maturity_for
from app.models.evaluation import EvalResult
from app.models.measurement import EvidenceSource, Measurement
from app.models.relationship import Relationship
from app.models.types import MeasurementStatus, RelationshipType

# Scorer-produced errors that carry no extra keys but ARE model failures
# (the model was reached and answered wrongly) - see app/evals/scorers.py.
_MODEL_FAILURE_SINGLE_KEY_ERRORS = {"no_tool_call_emitted"}


def classify(raw: dict | None) -> str:
    """'infrastructure' | 'judge' | 'scored' for one legacy EvalResult."""
    raw = raw if isinstance(raw, dict) else {}
    if raw.get("infrastructure_failure"):
        return "infrastructure"
    if raw.get("judge_failure"):
        return "judge"
    err = raw.get("error")
    if not err:
        return "scored"
    err = str(err)
    if err.startswith("judge_error") or err == "invalid_judge_response":
        return "judge"
    # The pre-fix runner wrote a failed provider call as exactly
    # {"error": <message>}; every scorer error adds detail keys, except the
    # single-key model failures listed above.
    if set(raw) == {"error"} and err not in _MODEL_FAILURE_SINGLE_KEY_ERRORS:
        return "infrastructure"
    return "scored"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="write the corrections (default: dry run)")
    parser.add_argument("--reinfer", action="store_true", help="after --apply, rebuild substitution edges from corrected scores")
    args = parser.parse_args(argv)

    db = SessionLocal()
    try:
        evidence_uri = {e.id: e.uri for e in db.execute(select(EvidenceSource)).scalars()}
        measurements = db.execute(
            select(Measurement).where(Measurement.attribute_key == "task_quality_score")
        ).scalars().all()

        stats = Counter()
        changed_ids: set[uuid.UUID] = set()
        withdrawn_by_profile = Counter()

        for m in measurements:
            uri = evidence_uri.get(m.evidence_id) or ""
            if not uri.startswith("eval_run:"):
                stats["skipped_not_platform_eval"] += 1  # e.g. scripts/seed.py demo fixtures
                continue
            if (m.value or {}).get("ci_method") == "wilson" and "previous" not in (m.value or {}):
                stats["skipped_already_current"] += 1  # written by the fixed runner
                continue
            run_id = uuid.UUID(uri.removeprefix("eval_run:"))
            results = db.execute(select(EvalResult).where(EvalResult.eval_run_id == run_id)).scalars().all()

            scores, passes, failed = [], 0, 0
            for r in results:
                kind = classify(r.raw)
                if kind == "scored":
                    if r.score is not None:
                        scores.append(r.score)
                        passes += int(bool(r.passed))
                    continue
                failed += 1
                if args.apply and (r.score is not None or not (r.raw or {}).get(f"{kind}_failure")):
                    r.score, r.passed = None, None
                    r.raw = {**(r.raw or {}), f"{kind}_failure": True}

            interval = confidence_interval(scores)
            # The value as originally published - kept from the first
            # correction on, so re-running never overwrites the audit trail.
            previous = (m.value or {}).get("previous") or dict(m.value or {})
            if interval.n == 0:
                stats["withdrawn_all_calls_failed"] += 1
                withdrawn_by_profile[(m.context or {}).get("task_profile")] += 1
                changed_ids.add(m.id)
                if args.apply:
                    m.status = MeasurementStatus.NOT_EVALUATED.value
                    m.value = {
                        "raw": None, "previous": previous,
                        "withdrawn": f"every one of {failed} provider/judge calls failed; nothing about the model was measured",
                    }
                    m.maturity, m.sample_size, m.confidence = None, 0, 0.0
                continue

            new_value = {**_quality_value(interval, passes, failed), "previous": previous}
            if failed:
                stats["recomputed_without_failed_calls"] += 1
                changed_ids.add(m.id)
            else:
                stats["recomputed_interval_and_maturity_only"] += 1
            stats[f"maturity_{maturity_for(interval.n)}"] += 1
            if args.apply:
                m.value = new_value
                m.status = MeasurementStatus.SUPPORTED.value
                m.maturity = maturity_for(interval.n)
                m.sample_size = interval.n
                m.confidence = min(1.0, interval.n / MIN_SAMPLES_FOR_S3)

        refs = {f"measurement:{i}" for i in changed_ids}
        stale_edges = [
            rel for rel in db.execute(
                select(Relationship).where(Relationship.type == RelationshipType.SUBSTITUTION.value)
            ).scalars()
            if refs.intersection(rel.evidence_ids or [])
        ]
        stats["substitution_edges_from_changed_scores"] = len(stale_edges)

        print(("APPLYING" if args.apply else "DRY RUN (nothing written; pass --apply)") + f" - {len(measurements)} task_quality_score measurements")
        for k, v in sorted(stats.items()):
            print(f"  {k}: {v}")
        print("  withdrawn by profile:", dict(withdrawn_by_profile))

        if args.apply:
            for rel in stale_edges:
                db.delete(rel)
            db.commit()
            if args.reinfer:
                from app.relationships.infer import infer_substitution_from_evidence

                summary = infer_substitution_from_evidence(db)
                print(
                    f"  substitution edges rebuilt from corrected scores: {summary.substitution_edges_written} written, "
                    f"{summary.substitution_edges_retired} retired"
                )
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
