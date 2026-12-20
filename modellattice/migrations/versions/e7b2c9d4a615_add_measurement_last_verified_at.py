"""add measurement.last_verified_at

Revision ID: e7b2c9d4a615
Revises: d4e8a1b6c3f2
Create Date: 2026-12-21 00:00:00

The same distinction price_point already makes: when a source last
CONFIRMED a value, not when the value last CHANGED. Existing rows stay
NULL and readers fall back to observed_at, so no verification is claimed
that wasn't recorded.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'e7b2c9d4a615'
down_revision: Union[str, None] = 'd4e8a1b6c3f2'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('measurement', sa.Column('last_verified_at', sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.drop_column('measurement', 'last_verified_at')
