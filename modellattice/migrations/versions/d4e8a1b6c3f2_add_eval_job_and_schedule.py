"""add eval_job and eval_schedule

Revision ID: d4e8a1b6c3f2
Revises: c2a7e4f91d08
Create Date: 2026-12-17 00:00:00

Evaluation jobs started from the admin page (or by the schedule) and run by
the scheduler service - see app/models/eval_job.py. The schedule is a
single row and starts disabled.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'd4e8a1b6c3f2'
down_revision: Union[str, None] = 'c2a7e4f91d08'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'eval_job',
        sa.Column('id', sa.Uuid(), primary_key=True),
        sa.Column('trigger', sa.String(16), nullable=False),
        sa.Column('requested_by', sa.String(128)),
        sa.Column('params', sa.JSON()),
        sa.Column('status', sa.String(16), nullable=False),
        sa.Column('cancel_requested', sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column('attempts_done', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('attempts_estimate', sa.Integer()),
        sa.Column('spent_usd', sa.Float(), nullable=False, server_default='0'),
        sa.Column('summary', sa.JSON()),
        sa.Column('error', sa.Text()),
        sa.Column('requested_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column('started_at', sa.DateTime(timezone=True)),
        sa.Column('finished_at', sa.DateTime(timezone=True)),
    )
    op.create_index('ix_eval_job_status', 'eval_job', ['status'])
    op.create_table(
        'eval_schedule',
        sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('enabled', sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column('every_days', sa.Float(), nullable=False, server_default='14'),
        sa.Column('params', sa.JSON()),
        sa.Column('last_enqueued_at', sa.DateTime(timezone=True)),
        sa.Column('updated_at', sa.DateTime(timezone=True)),
    )


def downgrade() -> None:
    op.drop_table('eval_schedule')
    op.drop_index('ix_eval_job_status', table_name='eval_job')
    op.drop_table('eval_job')
