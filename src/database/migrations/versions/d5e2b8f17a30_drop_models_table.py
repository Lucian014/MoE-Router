"""drop the models table

Revision ID: d5e2b8f17a30
Revises: a7d3c91e5b42
Create Date: 2026-12-07

The model catalog moved to a YAML file read by the router (src/moe_router/registry.py), so the
`models` table has no reader any more. Downgrading is not supported: the catalog in the database
belongs to the queue-based version (tag licenta-v1).
"""
from typing import Sequence, Union

from alembic import op

revision: str = "d5e2b8f17a30"
down_revision: Union[str, None] = "a7d3c91e5b42"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.drop_table("models")


def downgrade() -> None:
    raise NotImplementedError("the models table belongs to the queue-based version (tag licenta-v1)")
