"""POST /v1/select and GET /v1/capabilities: the agent selection contract,
version 1 (docs/specs/agent-selection-contract-v1.md).

Every selection is written to recommendation_log before it is returned, like
/v1/recommend, so POST /v1/recommend/{id}/accept works with a selection_id
too.
"""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.capabilities import capability_list
from app.db import get_db
from app.schemas.select import SelectRequest, SelectResponse
from app.services.selector import run_selection

router = APIRouter(prefix="/v1", tags=["select"])


@router.post("/select", response_model=SelectResponse)
def select(req: SelectRequest, db: Session = Depends(get_db)):
    return run_selection(db, req, channel="rest")


@router.get("/capabilities")
def capabilities():
    """The capability list: what `requirements.capabilities` and
    `requirements.domains` accept, the evidence behind each, and the origins
    evidence can have."""
    return capability_list()
