"""Confidence intervals and maturity for an aggregate score across N task
results (v0.1 Section 5.3, Measurement Confidence; Section 5.1 maturity;
Section 10.2 "Uncertainty").

Why Wilson, not a normal approximation (docs/reviews/2026-12-16-quality-
measurement-review.md, finding "Intervals overstate certainty"): the old
normal approximation over 3-5 task scores collapsed to a zero-width
interval whenever every task scored the same - a model passing 3 of 3
looked exactly as proven as one passing 300 of 300. The 95% Wilson score
interval never does that: 3/3 gives a lower bound of ~0.44, 30/30 ~0.89.

Graded scores (an F1 of 0.8, a judge's 0.7) use the same Wilson formula
applied to the mean score. That is deliberately conservative, not a
shortcut: for any variable bounded in [0, 1] with mean p, the variance is
at most p(1-p) - the Bernoulli case - so the Wilson width is an upper
bound on the honest width. The review suggested a bootstrap for graded
scores; a bootstrap resamples only the observed values, so with 3 tasks
that all scored 1.0 it returns [1.0, 1.0] - the exact failure being fixed.
"""
import dataclasses
import math

Z_95 = 1.96

# Minimum number of scored tasks for each maturity level (v0.1 Section
# 5.1). S3 "evaluated" means a statistically meaningful platform
# evaluation; a 3-5 task smoke check is S2 "verified" - the model was
# really called and really scored, but on too few tasks to call it
# evaluated. 30 is the review's suggested threshold (an open decision -
# see the review doc), at which a perfect run's Wilson lower bound is ~0.89.
MIN_SAMPLES_FOR_S3 = 30
MIN_SAMPLES_FOR_S2 = 1


@dataclasses.dataclass
class Interval:
    mean: float
    lo: float
    hi: float
    n: int


def wilson_interval(p: float, n: int, z: float = Z_95) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (or a [0,1]-bounded mean,
    see module docstring) observed over n trials."""
    if n <= 0:
        return 0.0, 1.0
    p = min(1.0, max(0.0, p))
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def confidence_interval(scores: list[float], z: float = Z_95) -> Interval:
    """Mean score with a Wilson interval. n=0 means nothing was scored -
    callers must not publish a measurement for it (never a zero score)."""
    n = len(scores)
    if n == 0:
        return Interval(mean=0.0, lo=0.0, hi=1.0, n=0)
    mean = sum(scores) / n
    lo, hi = wilson_interval(mean, n, z)
    return Interval(mean=mean, lo=lo, hi=hi, n=n)


def maturity_for(n: int) -> str | None:
    if n >= MIN_SAMPLES_FOR_S3:
        return "S3"
    if n >= MIN_SAMPLES_FOR_S2:
        return "S2"
    return None
