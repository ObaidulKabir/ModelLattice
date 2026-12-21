"""per-provider endpoints, and third-party scores on the model

Revision ID: b5d2f8a3c917
Revises: e7b2c9d4a615
Create Date: 2026-12-21 12:00:00

1. A deployment can now be one of a host's endpoints for an offering: the
   company that serves it (host_name), the routing tag that selects it
   (route), its service tier, status, limits and features, when a source
   last confirmed it, and when it stopped being listed (retired_at). Google
   region rows leave all of these empty.
2. A price can belong to one endpoint (price_point.deployment_id). Rows
   without one stay the offering's own price, as before.
3. Scores a third party publishes about a model (Artificial Analysis'
   indexes, read from OpenRouter's catalog) were stored on each OpenRouter
   offering. They describe the model, whoever serves it, so they move to
   the model. The rows keep their ids, values, dates and evidence.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'b5d2f8a3c917'
down_revision: Union[str, None] = 'e7b2c9d4a615'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_BENCHMARK_KEYS = "('intelligence_index', 'coding_index', 'agentic_index')"


def upgrade() -> None:
    op.add_column('deployment', sa.Column('host_name', sa.String(length=128), nullable=True))
    op.add_column('deployment', sa.Column('route', sa.String(length=128), nullable=True))
    op.add_column('deployment', sa.Column('service_tier', sa.String(length=32), nullable=True))
    op.add_column('deployment', sa.Column('status', sa.Integer(), nullable=True))
    op.add_column('deployment', sa.Column('context_tokens', sa.Integer(), nullable=True))
    op.add_column('deployment', sa.Column('max_output_tokens', sa.Integer(), nullable=True))
    op.add_column('deployment', sa.Column('features', sa.JSON(), nullable=True))
    op.add_column('deployment', sa.Column('last_verified_at', sa.DateTime(timezone=True), nullable=True))
    op.add_column('deployment', sa.Column('retired_at', sa.DateTime(timezone=True), nullable=True))
    op.create_index('uq_deployment_offering_route', 'deployment', ['offering_id', 'route'], unique=True)

    op.add_column('price_point', sa.Column('deployment_id', sa.Uuid(), nullable=True))
    op.create_foreign_key('fk_price_point_deployment_id', 'price_point', 'deployment', ['deployment_id'], ['id'])
    op.create_index('ix_price_point_deployment_id', 'price_point', ['deployment_id'])

    op.execute(f"""
        UPDATE measurement SET subject_type = 'model', subject_id = offering.model_id
        FROM offering
        WHERE measurement.subject_type = 'offering' AND measurement.subject_id = offering.id
          AND measurement.attribute_key IN {_BENCHMARK_KEYS}
    """)


def downgrade() -> None:
    # Back onto one OpenRouter offering of each model, preferring the plain
    # listing over its :free or :batch variants.
    op.execute(f"""
        UPDATE measurement SET subject_type = 'offering', subject_id = (
            SELECT o.id FROM offering o JOIN provider p ON p.id = o.provider_id
            WHERE o.model_id = measurement.subject_id AND p.name = 'OpenRouter'
            ORDER BY position(':' in o.provider_model_name) > 0, o.created_at LIMIT 1
        )
        WHERE measurement.subject_type = 'model' AND measurement.attribute_key IN {_BENCHMARK_KEYS}
          AND EXISTS (
            SELECT 1 FROM offering o JOIN provider p ON p.id = o.provider_id
            WHERE o.model_id = measurement.subject_id AND p.name = 'OpenRouter'
          )
    """)
    op.drop_index('ix_price_point_deployment_id', table_name='price_point')
    op.drop_constraint('fk_price_point_deployment_id', 'price_point', type_='foreignkey')
    op.drop_column('price_point', 'deployment_id')
    op.drop_index('uq_deployment_offering_route', table_name='deployment')
    for column in ('retired_at', 'last_verified_at', 'features', 'max_output_tokens', 'context_tokens', 'status',
                   'service_tier', 'route', 'host_name'):
        op.drop_column('deployment', column)
