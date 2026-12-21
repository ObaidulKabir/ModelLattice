"""endpoint uptime

Revision ID: c8e1a4f7d203
Revises: b5d2f8a3c917
Create Date: 2026-12-21 18:00:00

An endpoint's share of successful requests over the last day, in percent,
as the host last published it (OpenRouter's uptime_last_1d). It is read
again on every connector run, at deployment.last_verified_at; it is an
operating statistic, so a change writes no new evidence row.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'c8e1a4f7d203'
down_revision: Union[str, None] = 'b5d2f8a3c917'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('deployment', sa.Column('uptime_1d', sa.Float(), nullable=True))


def downgrade() -> None:
    op.drop_column('deployment', 'uptime_1d')
