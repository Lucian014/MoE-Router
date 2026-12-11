from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import exists, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from database.models.chunk.schema import Chunk
from database.models.turn.schema import Turn


class TurnAlreadyExistsError(Exception):
    """Two prompts of the same session got the same turn number (sent in parallel)."""

    def __init__(self, session_id: uuid.UUID, turn: int):
        super().__init__(f"session {session_id} already has turn {turn}")
        self.session_id, self.turn = session_id, turn


class TurnRepository:
    """Only flushes; get_session() owns the transaction."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def get(self, turn_id: int) -> Turn | None:
        return await self._session.get(Turn, turn_id)

    async def list_recent(self, session_id: uuid.UUID, limit: int) -> list[Turn]:
        """The last `limit` turns, oldest first."""
        stmt = select(Turn).where(Turn.session_id == session_id).order_by(Turn.turn.desc()).limit(limit)
        rows = list((await self._session.execute(stmt)).scalars().all())
        rows.reverse()
        return rows

    async def list_ids(self) -> list[int]:
        """Oldest first."""
        return list((await self._session.execute(select(Turn.id).order_by(Turn.id))).scalars().all())

    async def list_to_index(self, chunker_version: str, embedding_model: str) -> list[Turn]:
        """Turns with no chunks, or with chunks from another chunker version or embedding model."""
        any_chunk = select(Chunk.id).where(Chunk.turn_id == Turn.id)
        stale_chunk = any_chunk.where(
            or_(Chunk.chunker_version != chunker_version, Chunk.embedding_model != embedding_model)
        )
        stmt = (
            select(Turn)
            .where(or_(~exists(any_chunk), exists(stale_chunk)))
            .order_by(Turn.id)
        )
        return list((await self._session.execute(stmt)).scalars().all())

    async def create(self, session_id: uuid.UUID, turn: int, user_content: str, assistant_content: str,
                     **fields: Any) -> int:
        """Returns the id. `fields`: other Turn columns. A duplicate (session_id, turn) raises
        TurnAlreadyExistsError without aborting the transaction."""
        unknown = set(fields) - set(Turn.__table__.columns.keys())
        if unknown:
            raise ValueError(f"unknown Turn column(s): {sorted(unknown)}")
        stmt = (
            insert(Turn)
            .values(session_id=session_id, turn=turn, user_content=user_content,
                    assistant_content=assistant_content, **fields)
            .on_conflict_do_nothing(constraint="ux_turns_session_turn")
            .returning(Turn.id)
        )
        turn_id = (await self._session.execute(stmt)).scalar_one_or_none()
        if turn_id is None:
            raise TurnAlreadyExistsError(session_id, turn)
        return turn_id

    async def set_header(self, turn_id: int, header: str, from_answer: bool = False) -> None:
        await self._session.execute(
            update(Turn).where(Turn.id == turn_id).values(header=header, header_from_answer=from_answer))
