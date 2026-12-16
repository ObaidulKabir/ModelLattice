"""The task profiles this platform can actually measure - one per task
bank in app/evals/tasks/ (kept in sync with app/evals/runner.py::_PROFILES
by tests/test_task_profiles.py).

A request naming any other profile is refused rather than answered with
another profile's score (docs/reviews/2026-12-16-quality-measurement-
review.md, finding "Another task type's score is returned": an unknown
profile such as no-such-profile@1 used to return 69 S3 scores measured on
structured-extraction).
"""
KNOWN_TASK_PROFILES: tuple[str, ...] = (
    "structured-extraction@1",
    "code-edit@1",
    "tool-use-agent@1",
    "rag-qa@1",
    "summarization@1",
)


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
