"""Evaluation jobs and the evaluation schedule (admin page + scheduled runs).

The web app only creates and reads these rows; the long-running scheduler
service (app/scheduler.py -> app/evals/jobs.py) is the only thing that
executes a job. A paid, hours-long run never happens inside a web request,
where a redeploy would kill it halfway.
"""
import datetime as dt
import uuid

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base
from app.models.types import uuid_pk

JOB_QUEUED = "queued"
JOB_RUNNING = "running"
JOB_DONE = "done"
JOB_FAILED = "failed"
JOB_CANCELLED = "cancelled"
JOB_INTERRUPTED = "interrupted"  # the worker restarted mid-run (e.g. a redeploy)
ACTIVE_STATUSES = (JOB_QUEUED, JOB_RUNNING)


class EvalJob(Base):
    __tablename__ = "eval_job"

    id: Mapped[uuid.UUID] = uuid_pk()
    trigger: Mapped[str] = mapped_column(String(16), nullable=False)  # "manual" | "scheduled"
    requested_by: Mapped[str | None] = mapped_column(String(128))  # e.g. "admin@203.0.113.7" or "schedule"
    # priority_set, profiles, version, repeats, judge, max_run_budget_usd, max_total_budget_usd
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default=JOB_QUEUED)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    attempts_done: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    attempts_estimate: Mapped[int | None] = mapped_column(Integer)
    spent_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    summary: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text)
    requested_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))


class EvalSchedule(Base):
    """A single row (id=1). Off until an admin turns it on."""

    __tablename__ = "eval_schedule"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    every_days: Mapped[float] = mapped_column(Float, nullable=False, default=14.0)
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    last_enqueued_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
