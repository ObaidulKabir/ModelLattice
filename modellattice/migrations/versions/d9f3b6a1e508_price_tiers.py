"""long-context price tiers

Revision ID: d9f3b6a1e508
Revises: c8e1a4f7d203
Create Date: 2026-12-21 21:00:00

A price can be a long-context tier (price_point.min_prompt_tokens): it
replaces the base price of its type for a request whose prompt is strictly
over that many tokens, as OpenRouter's pricing overrides do. Existing rows
are base prices (NULL). New price types (cache writes, audio tokens, per
request, per web search) are values of the existing price_type column.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'd9f3b6a1e508'
down_revision: Union[str, None] = 'c8e1a4f7d203'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('price_point', sa.Column('min_prompt_tokens', sa.Integer(), nullable=True))


def downgrade() -> None:
    # Tier rows can't be told apart from base prices without the column.
    op.execute("DELETE FROM price_point WHERE min_prompt_tokens IS NOT NULL")
    op.drop_column('price_point', 'min_prompt_tokens')
