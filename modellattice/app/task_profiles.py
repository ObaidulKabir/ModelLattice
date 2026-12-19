"""The task profiles this platform can actually measure - one per task
bank version (kept in sync with app/evals/banks.py::PROFILE_KINDS by
tests/test_quality_honesty.py).

A request naming any other profile is refused rather than answered with
another profile's score (docs/reviews/2026-12-16-quality-measurement-
review.md, finding "Another task type's score is returned": an unknown
profile such as no-such-profile@1 used to return 69 S3 scores measured on
structured-extraction).
"""
_KEYS = ("structured-extraction", "code-edit", "tool-use-agent", "rag-qa", "summarization", "translation-en-bn")

# @1: the small public sample banks (app/evals/tasks/). @2: the 30-50 task
# banks stored privately in the task_profile table (app/evals/banks.py).
# Scores from different versions are never mixed or compared.
KNOWN_TASK_PROFILES: tuple[str, ...] = tuple(f"{k}@{v}" for v in (1, 2) for k in _KEYS)


class UnknownTaskProfile(ValueError):
    pass


def validate_task_profile(task_profile: str | None, allow_none: bool = True) -> str | None:
    if task_profile is None:
        if allow_none:
            return None
        raise UnknownTaskProfile(f"task_profile is required; valid: {', '.join(KNOWN_TASK_PROFILES)}")
    if task_profile not in KNOWN_TASK_PROFILES:
        raise UnknownTaskProfile(
            f"unknown task_profile {task_profile!r}; valid: {', '.join(KNOWN_TASK_PROFILES)}"
        )
    return task_profile
