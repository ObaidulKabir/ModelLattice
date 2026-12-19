"""Admin pages: start, watch, cancel and schedule evaluation jobs.

Everything here only reads state or writes eval_job / eval_schedule rows.
The scheduler service (app/evals/jobs.py::poll_once) is what actually runs
a job, so a paid, hours-long run never lives inside a web request.
Login and CSRF: app/admin_auth.py. With no ADMIN_PASSWORD set, every route
here returns 404.
"""
import datetime as dt
import uuid
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import admin_auth
from app.config import get_settings
from app.db import get_db
from app.evals.jobs import (
    ALL_PROFILES, DEFAULT_PARAMS, JUDGE_PROFILES, JobParamsError, enqueue_job, get_schedule, next_scheduled_run,
    normalize_params, openrouter_credit, preview_job,
)
from app.evals.priority import PRIORITY_SETS, SET_PARAMS
from app.evals.runner import get_weekly_spent
from app.models.catalog import Offering
from app.models.decision import TaskProfile
from app.models.eval_job import ACTIVE_STATUSES, JOB_CANCELLED, JOB_QUEUED, JOB_RUNNING, EvalJob
from app.models.measurement import Measurement
from app.services.ranking import latest_measurement
from app.services.recommender import STALE_EVAL_DAYS, quality_fields
from app.version import get_build_version

router = APIRouter(prefix="/admin", tags=["admin"], include_in_schema=False)
templates = Jinja2Templates(directory="app/templates")
templates.env.globals["build_version"] = get_build_version()


def _not_found_if_disabled() -> None:
    if not admin_auth.admin_enabled():
        raise HTTPException(status_code=404)


def _requester(request: Request) -> str:
    return f"admin@{request.client.host if request.client else 'unknown'}"


async def _form(request: Request, cookie: str) -> dict:
    form = await request.form()
    if not admin_auth.csrf_valid(cookie, form.get("csrf")):
        raise HTTPException(status_code=403, detail="invalid or missing CSRF token - reload the page and try again")
    data = {k: form.get(k) for k in form.keys() if k not in ("profiles", "offerings")}
    data["profiles"] = form.getlist("profiles")
    data["offerings"] = form.getlist("offerings")
    return data


def _redirect(msg: str | None = None, err: str | None = None) -> RedirectResponse:
    q = f"?msg={quote(msg)}" if msg else (f"?err={quote(err)}" if err else "")
    return RedirectResponse(f"/admin/evals{q}", status_code=303)


# --- login -------------------------------------------------------------------------


@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    _not_found_if_disabled()
    return templates.TemplateResponse(request, "admin_login.html", {"error": None})


@router.post("/login")
async def login(request: Request):
    _not_found_if_disabled()
    form = await request.form()
    if not admin_auth.check_password(str(form.get("password") or "")):
        return templates.TemplateResponse(request, "admin_login.html", {"error": "Wrong password."}, status_code=401)
    resp = RedirectResponse("/admin/evals", status_code=303)
    resp.set_cookie(admin_auth.COOKIE, admin_auth.new_session(), **admin_auth.cookie_kwargs())
    return resp


@router.post("/logout")
def logout(cookie: str = Depends(admin_auth.require_admin)):
    resp = RedirectResponse("/admin/login", status_code=303)
    resp.delete_cookie(admin_auth.COOKIE, path="/admin")
    return resp


# --- page --------------------------------------------------------------------------


def _bank_status(db: Session, version: int) -> list[dict]:
    rows = []
    for profile in ALL_PROFILES:
        tp = db.get(TaskProfile, (profile, version))
        tasks = (tp.definition or {}).get("tasks") if tp else None
        rows.append({
            "profile": profile, "loaded": bool(tasks), "n": len(tasks) if tasks else 0,
            "hash": (tp.metrics or {}).get("content_hash") if tp else None,
            "hard": sum(1 for t in tasks or [] if t.get("difficulty") == "hard"),
        })
    return rows


def _coverage(db: Session, priority_set: str, version: int) -> list[dict]:
    names = PRIORITY_SETS.get(priority_set, [])
    offerings = {o.provider_model_name: o for o in db.execute(
        select(Offering).where(Offering.provider_model_name.in_(names))).scalars()}
    out = []
    for name in names:
        o = offerings.get(name)
        cells = []
        measurements = db.execute(select(Measurement).where(
            Measurement.subject_id == o.id, Measurement.attribute_key == "task_quality_score")).scalars().all() if o else []
        for profile in ALL_PROFILES:
            q = quality_fields(latest_measurement(measurements, "task_quality_score", f"{profile}@{version}"))
            cells.append(q)
        out.append({"name": name, "found": o is not None, "cells": cells})
    return out


def _page(
    request: Request, db: Session, cookie: str, form_params: dict | None = None, preview=None, error: str | None = None,
    confirm: bool = False, credit: dict | None = None,
):
    sched = get_schedule(db)
    params = form_params or dict(DEFAULT_PARAMS)
    jobs = db.execute(select(EvalJob).order_by(EvalJob.requested_at.desc()).limit(25)).scalars().all()
    running = next((j for j in jobs if j.status == JOB_RUNNING), None)
    ctx = {
        "csrf": admin_auth.csrf_token(cookie),
        "credit": credit if credit is not None else openrouter_credit(),
        "weekly_spent": get_weekly_spent(db), "weekly_cap": get_settings().eval_weekly_budget_usd,
        "schedule": sched, "next_run": next_scheduled_run(sched),
        "running": running, "jobs": jobs,
        "banks": _bank_status(db, int(params.get("version") or 2)),
        "coverage": _coverage(db, params.get("priority_set") or "agent-os", int(params.get("version") or 2)),
        "profiles": ALL_PROFILES, "judge_profiles": JUDGE_PROFILES, "priority_sets": sorted(PRIORITY_SETS),
        "params": params, "preview": preview, "confirm": confirm, "stale_days": STALE_EVAL_DAYS,
        "priority_members": PRIORITY_SETS.get(params.get("priority_set") or "agent-os", []),
        "msg": request.query_params.get("msg"), "err": error or request.query_params.get("err"),
        "now": dt.datetime.now(dt.timezone.utc),
    }
    return templates.TemplateResponse(request, "admin_evals.html", ctx)


@router.get("/evals", response_class=HTMLResponse)
def evals_page(request: Request, db: Session = Depends(get_db), cookie: str = Depends(admin_auth.require_admin)):
    # ?set=NAME fills the form for that model list. Reading it changes nothing.
    chosen = request.query_params.get("set")
    if chosen in PRIORITY_SETS:
        return _page(request, db, cookie, form_params={**DEFAULT_PARAMS, "priority_set": chosen, **SET_PARAMS.get(chosen, {})})
    return _page(request, db, cookie)


@router.post("/evals/preview", response_class=HTMLResponse)
async def evals_preview(request: Request, db: Session = Depends(get_db), cookie: str = Depends(admin_auth.require_admin)):
    data = await _form(request, cookie)
    try:
        params = normalize_params(data)
    except JobParamsError as e:
        return _page(request, db, cookie, form_params=data, error=str(e))
    return _page(request, db, cookie, form_params=params, preview=preview_job(db, params))


@router.post("/evals/run", response_class=HTMLResponse)
async def evals_run(request: Request, db: Session = Depends(get_db), cookie: str = Depends(admin_auth.require_admin)):
    """Two steps, both server-side. Queue job -> a confirmation panel showing
    exactly what will run, its estimated cost and the cap against remaining
    credit, with the form values kept. Confirm and queue -> the job row.
    A refusal re-renders the page with everything the admin entered."""
    data = await _form(request, cookie)
    confirmed = data.pop("confirmed", None) == "yes"
    try:
        params = normalize_params(data)
    except JobParamsError as e:
        return _page(request, db, cookie, form_params=data, error=str(e))
    credit = openrouter_credit()
    remaining = (credit or {}).get("limit_remaining")
    over_credit = remaining is not None and remaining < params["max_total_budget_usd"]
    if not confirmed or over_credit:
        error = (
            f"Total cap ${params['max_total_budget_usd']:.2f} is more than the ${remaining:.2f} OpenRouter credit left - "
            "lower Max total (or add credit) and queue again."
        ) if over_credit else None
        return _page(request, db, cookie, form_params=params, preview=preview_job(db, params),
                     confirm=not over_credit, error=error, credit=credit)
    job = enqueue_job(db, params, trigger="manual", requested_by=_requester(request))
    return _redirect(msg=f"Job {str(job.id)[:8]} queued. The scheduler service picks it up within a minute.")


@router.post("/evals/jobs/{job_id}/cancel")
async def evals_cancel(job_id: uuid.UUID, request: Request, db: Session = Depends(get_db), cookie: str = Depends(admin_auth.require_admin)):
    await _form(request, cookie)
    job = db.get(EvalJob, job_id)
    if job is None or job.status not in ACTIVE_STATUSES:
        return _redirect(err="That job isn't queued or running.")
    if job.status == JOB_QUEUED:
        job.status, job.finished_at = JOB_CANCELLED, dt.datetime.now(dt.timezone.utc)
        msg = "Queued job cancelled."
    else:
        job.cancel_requested = True
        msg = "Cancel requested - the job stops after its current attempt; completed runs are kept."
    db.commit()
    return _redirect(msg=msg)


@router.post("/evals/jobs/{job_id}/rerun")
async def evals_rerun(job_id: uuid.UUID, request: Request, db: Session = Depends(get_db), cookie: str = Depends(admin_auth.require_admin)):
    await _form(request, cookie)
    old = db.get(EvalJob, job_id)
    if old is None:
        return _redirect(err="Job not found.")
    try:
        job = enqueue_job(db, dict(old.params), trigger="manual", requested_by=_requester(request))
    except JobParamsError as e:
        return _redirect(err=str(e))
    return _redirect(msg=f"Re-run queued as job {str(job.id)[:8]}. Targets with a fresh S3 score are skipped.")


@router.post("/evals/schedule")
async def evals_schedule(request: Request, db: Session = Depends(get_db), cookie: str = Depends(admin_auth.require_admin)):
    data = await _form(request, cookie)
    sched = get_schedule(db)
    try:
        params = normalize_params(data)
        every = float(data.get("every_days") or 14)
        if not 1 <= every <= 90:
            raise JobParamsError("run every 1 to 90 days")
    except (JobParamsError, ValueError) as e:
        return _redirect(err=f"Schedule not saved: {e}")
    sched.enabled = data.get("enabled") == "on"
    sched.every_days = every
    sched.params = params
    sched.updated_at = dt.datetime.now(dt.timezone.utc)
    db.commit()
    state = f"ON - every {every:g} days" if sched.enabled else "OFF"
    return _redirect(msg=f"Schedule saved: {state}.")
