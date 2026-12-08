"""initial schema: users and API keys, conversations with memory, the indexing queue

Revision ID: 0001
Revises:
Create Date: 2026-12-08

One migration for the whole schema of the portable router (the queue-based version's history,
with its `models` table, stays at the tag `licenta-v1`).

  extension vector   needs the pgvector/pgvector:pg16 image (or pgvector installed on the server)
  users              one row per person; identified by an API key
  api_keys           SHA-256 of each key, never the key
  sessions           one row per conversation of a user, with the effective routing state
  turns              one row per prompt + answer, written before the answer ends
  chunks             retrieval units of a turn (pgvector embedding + BM25 terms), by the indexer
  index_jobs         turns still to index: the indexer's queue (FOR UPDATE SKIP LOCKED)

Written by hand: autogenerate does not emit CREATE EXTENSION and gets vector(1024) wrong.
The unique constraints on turns (session_id, turn) and chunks (session_id, turn, ord) also serve
the "last N turns" and "chunks of the session" lookups, so those need no separate index.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

EMBEDDING_DIM = 1024  # bge-m3; a model with another size needs a migration and a reindex


def _timestamps(*names: str) -> list[sa.Column]:
    return [sa.Column(n, sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now())
            for n in names]


def _uuid(name: str, **kw) -> sa.Column:
    return sa.Column(name, postgresql.UUID(as_uuid=True), **kw)


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "users",
        _uuid("id", primary_key=True),
        sa.Column("name", sa.Text(), nullable=False, unique=True),
        *_timestamps("created_at"),
    )

    op.create_table(
        "api_keys",
        _uuid("id", primary_key=True),
        _uuid("user_id", nullable=False),
        sa.Column("name", sa.Text(), nullable=True),
        sa.Column("prefix", sa.String(length=16), nullable=False),
        sa.Column("key_hash", sa.String(length=64), nullable=False, unique=True),
        *_timestamps("created_at"),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE", name="fk_api_keys_user"),
    )
    op.create_index("ix_api_keys_user_id", "api_keys", ["user_id"])

    op.create_table(
        "sessions",
        _uuid("id", primary_key=True),
        _uuid("user_id", nullable=False),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("domain", sa.String(length=64), nullable=True),
        sa.Column("domain_confidence", sa.REAL(), nullable=True),
        sa.Column("complexity_score", sa.REAL(), nullable=True),
        *_timestamps("created_at", "last_activity_at"),
        sa.Column("busy_request", sa.String(length=64), nullable=True),
        sa.Column("busy_until", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE", name="fk_sessions_user"),
    )
    # a user's conversations, most recent first
    op.create_index("ix_sessions_user_activity", "sessions", ["user_id", "last_activity_at"])

    op.create_table(
        "turns",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        _uuid("session_id", nullable=False),
        sa.Column("turn", sa.Integer(), nullable=False),
        sa.Column("user_content", sa.Text(), nullable=False),
        sa.Column("assistant_content", sa.Text(), nullable=False),
        sa.Column("header", sa.Text(), nullable=True),
        sa.Column("header_from_answer", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("model_id", sa.String(length=255), nullable=True),
        sa.Column("predicted_domain", sa.String(length=64), nullable=True),
        sa.Column("predicted_complexity", sa.REAL(), nullable=True),
        sa.Column("effective_domain", sa.String(length=64), nullable=True),
        sa.Column("effective_complexity", sa.REAL(), nullable=True),
        sa.Column("inherited", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("rag_variant", sa.String(length=32), nullable=True),
        sa.Column("recent_turns", sa.Integer(), nullable=True),
        sa.Column("retrieved_chunk_ids", postgresql.ARRAY(sa.BigInteger()), nullable=True),
        sa.Column("prompt_tokens", sa.Integer(), nullable=True),
        sa.Column("completion_tokens", sa.Integer(), nullable=True),
        *_timestamps("created_at"),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"], ondelete="CASCADE", name="fk_turns_session"),
        sa.UniqueConstraint("session_id", "turn", name="ux_turns_session_turn"),
        sa.CheckConstraint("turn >= 1", name="ck_turns_turn_positive"),
    )

    op.create_table(
        "chunks",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("turn_id", sa.BigInteger(), nullable=False),
        _uuid("session_id", nullable=False),
        sa.Column("turn", sa.Integer(), nullable=False),
        sa.Column("ord", sa.Integer(), nullable=False),
        sa.Column("source", sa.String(length=16), nullable=False),
        sa.Column("kind", sa.String(length=16), nullable=False),
        sa.Column("lang", sa.String(length=32), nullable=True),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("tokens", sa.Integer(), nullable=False),
        sa.Column("terms", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=False),
        sa.Column("context", sa.Text(), nullable=True),
        sa.Column("terms_ctx", postgresql.ARRAY(sa.Text()), nullable=True),
        sa.Column("embedding_ctx", Vector(EMBEDDING_DIM), nullable=True),
        sa.Column("embedding_model", sa.String(length=128), nullable=False),
        sa.Column("context_model", sa.String(length=128), nullable=True),
        sa.Column("chunker_version", sa.String(length=32), nullable=False),
        *_timestamps("created_at"),
        sa.ForeignKeyConstraint(["turn_id"], ["turns.id"], ondelete="CASCADE", name="fk_chunks_turn"),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"], ondelete="CASCADE", name="fk_chunks_session"),
        sa.UniqueConstraint("session_id", "turn", "ord", name="ux_chunks_session_turn_ord"),
        sa.CheckConstraint("source IN ('prompt', 'response')", name="ck_chunks_source"),
        sa.CheckConstraint("kind IN ('prose', 'code', 'log', 'math', 'list', 'table')", name="ck_chunks_kind"),
        sa.CheckConstraint("ord >= 0", name="ck_chunks_ord"),
        sa.CheckConstraint("tokens > 0", name="ck_chunks_tokens"),
    )
    # the foreign key alone is not indexed: needed by the ON DELETE CASCADE from turns
    # and by the reindex query ("turns without chunks")
    op.create_index("ix_chunks_turn_id", "chunks", ["turn_id"])

    op.create_table(
        "index_jobs",
        sa.Column("turn_id", sa.BigInteger(), primary_key=True),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("run_after", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("last_error", sa.Text(), nullable=True),
        *_timestamps("created_at"),
        sa.ForeignKeyConstraint(["turn_id"], ["turns.id"], ondelete="CASCADE", name="fk_index_jobs_turn"),
    )
    op.create_index("ix_index_jobs_run_after", "index_jobs", ["run_after"])


def downgrade() -> None:
    for table in ("index_jobs", "chunks", "turns", "sessions", "api_keys", "users"):
        op.drop_table(table)
    op.execute("DROP EXTENSION IF EXISTS vector")
