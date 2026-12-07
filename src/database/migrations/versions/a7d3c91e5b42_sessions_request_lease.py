"""sessions.busy_request, sessions.busy_until

Revision ID: a7d3c91e5b42
Revises: f2b6d8a41c07
Create Date: 2026-11-23

One request at a time per conversation (docs/roadmap.md 5). The router claims the conversation
before reading its history and the worker releases it after storing the turn; a second prompt
sent meanwhile is refused (409), instead of both getting the same turn number and the second one
being lost. busy_until bounds the claim by the request's deadline, so a crashed pod can't keep
a conversation locked.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "a7d3c91e5b42"
down_revision: Union[str, None] = "f2b6d8a41c07"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("sessions", sa.Column("busy_request", sa.String(64), nullable=True))
    op.add_column("sessions", sa.Column("busy_until", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.drop_column("sessions", "busy_until")
    op.drop_column("sessions", "busy_request")
