from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import delete, literal, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from database.models.chunk.schema import Chunk
from database.models.turn.schema import Turn


@dataclass(frozen=True)
class ChunkCandidate:
    """Enough to rank (distance + BM25 terms), deduplicate and budget a chunk; no vector, no content."""

    id: int
    turn: int
    ord: int
    kind: str
    tokens: int
    content_hash: str
    terms: list[str]
    distance: float | None      # cosine distance to the query, None when dense search is off
    source: str = "response"    # prompt | response


@dataclass(frozen=True)
class ChunkFragment:
    """A chunk's text and its turn's header (the excerpt's title)."""

    id: int
    turn: int
    ord: int
    content: str
    header: str
    header_from_answer: bool


class ChunkRepository:
    """Only flushes; get_session() owns the transaction."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def insert_many(self, rows: Sequence[dict[str, Any]]) -> int:
        """Returns how many were new. Idempotent on (session_id, turn, ord): a job taken twice adds nothing."""
        if not rows:
            return 0
        stmt = (
            insert(Chunk)
            .values(list(rows))
            .on_conflict_do_nothing(constraint="ux_chunks_session_turn_ord")
            .returning(Chunk.id)
        )
        return len((await self._session.execute(stmt)).scalars().all())

    async def delete_for_turn(self, turn_id: int) -> None:
        await self._session.execute(delete(Chunk).where(Chunk.turn_id == turn_id))

    async def set_terms(self, chunk_id: int, terms: list[str], chunker_version: str) -> None:
        """For an analyzer change: new BM25 terms, same content and vectors."""
        stmt = update(Chunk).where(Chunk.id == chunk_id).values(terms=terms, chunker_version=chunker_version)
        await self._session.execute(stmt)

    async def list_candidates(
        self,
        session_id: uuid.UUID,
        before_turn: int,
        query_embedding: Sequence[float] | None,
        embedding_model: str | None = None,
    ) -> list[ChunkCandidate]:
        """Every chunk before `before_turn`, with its cosine distance computed in Postgres (ranking happens in
        Python). `embedding_model`: only chunks of the query's model; other vectors aren't comparable."""
        distance = (
            Chunk.embedding.cosine_distance(query_embedding) if query_embedding is not None else literal(None)
        )
        stmt = (
            select(Chunk.id, Chunk.turn, Chunk.ord, Chunk.kind, Chunk.tokens, Chunk.content_hash,
                   Chunk.terms, distance, Chunk.source)
            .where(Chunk.session_id == session_id, Chunk.turn < before_turn)
            .order_by(Chunk.turn, Chunk.ord)
        )
        if embedding_model is not None:
            stmt = stmt.where(Chunk.embedding_model == embedding_model)
        rows = (await self._session.execute(stmt)).all()
        return [
            ChunkCandidate(id=r[0], turn=r[1], ord=r[2], kind=r[3], tokens=r[4], content_hash=r[5],
                           terms=list(r[6] or []), distance=None if r[7] is None else float(r[7]), source=r[8])
            for r in rows
        ]

    async def get_fragments(self, chunk_ids: Sequence[int]) -> dict[int, ChunkFragment]:
        """By id; unknown ids are left out."""
        if not chunk_ids:
            return {}
        stmt = (
            select(Chunk.id, Chunk.turn, Chunk.ord, Chunk.content, Turn.header, Turn.header_from_answer)
            .join(Turn, Turn.id == Chunk.turn_id)
            .where(Chunk.id.in_(list(chunk_ids)))
        )
        return {r[0]: ChunkFragment(id=r[0], turn=r[1], ord=r[2], content=r[3], header=r[4] or "",
                                    header_from_answer=bool(r[5]))
                for r in (await self._session.execute(stmt)).all()}

    async def list_for_turn(self, turn_id: int) -> list[Chunk]:
        stmt = select(Chunk).where(Chunk.turn_id == turn_id).order_by(Chunk.ord)
        return list((await self._session.execute(stmt)).scalars().all())
