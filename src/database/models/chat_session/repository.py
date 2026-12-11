from __future__ import annotations

import datetime
import uuid

from sqlalchemy import delete, func, or_, select, tuple_, update
from sqlalchemy.ext.asyncio import AsyncSession

from database.models.chat_session.schema import ChatSession

CLAIMED, BUSY, MISSING = "claimed", "busy", "missing"


class ChatSessionRepository:
    """Only flushes; get_session() owns the transaction."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(self, user_id: uuid.UUID, title: str | None = None) -> ChatSession:
        row = ChatSession(user_id=user_id, title=title)
        self._session.add(row)
        await self._session.flush()
        await self._session.refresh(row)        # server-side created_at, last_activity_at
        return row

    async def get(self, session_id: uuid.UUID) -> ChatSession | None:
        return await self._session.get(ChatSession, session_id)

    async def get_for_user(self, session_id: uuid.UUID, user_id: uuid.UUID) -> ChatSession | None:
        """None for someone else's conversation, exactly as for a missing one."""
        stmt = select(ChatSession).where(ChatSession.id == session_id, ChatSession.user_id == user_id)
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def list_for_user(self, user_id: uuid.UUID, limit: int,
                            after: uuid.UUID | None = None) -> list[ChatSession]:
        """Most recently active first. `after`: the last id of the previous page (a cursor on
        (last_activity_at, id), unique where a timestamp alone isn't)."""
        order = (ChatSession.last_activity_at, ChatSession.id)
        stmt = (select(ChatSession).where(ChatSession.user_id == user_id)
                .order_by(*(c.desc() for c in order)).limit(limit))
        if after is not None:
            cursor = select(*order).where(ChatSession.id == after, ChatSession.user_id == user_id)
            stmt = stmt.where(tuple_(*order) < cursor.scalar_subquery())
        return list((await self._session.execute(stmt)).scalars().all())

    async def claim(self, session_id: uuid.UUID, user_id: uuid.UUID, request_id: str, seconds: float) -> str:
        """Holds the conversation for `request_id` for at most `seconds`: CLAIMED, BUSY (held by another
        request, not expired) or MISSING (not this user's). One UPDATE, so two replicas can't both win:
        the second waits on the row lock, then no longer matches the WHERE."""
        stmt = (
            update(ChatSession)
            .where(ChatSession.id == session_id, ChatSession.user_id == user_id,
                   or_(ChatSession.busy_until.is_(None), ChatSession.busy_until < func.now()))
            .values(busy_request=request_id, busy_until=func.now() + datetime.timedelta(seconds=seconds))
            .returning(ChatSession.id)
        )
        if (await self._session.execute(stmt)).first() is not None:
            return CLAIMED
        return BUSY if await self.get_for_user(session_id, user_id) is not None else MISSING

    async def release(self, session_id: uuid.UUID, request_id: str) -> None:
        """A no-op when the claim already expired and another request took over."""
        stmt = (
            update(ChatSession)
            .where(ChatSession.id == session_id, ChatSession.busy_request == request_id)
            .values(busy_request=None, busy_until=None)
        )
        await self._session.execute(stmt)

    async def update_routing_state(
        self,
        session_id: uuid.UUID,
        domain: str | None,
        domain_confidence: float | None,
        complexity_score: float | None,
    ) -> None:
        """Also marks the session active."""
        stmt = (
            update(ChatSession)
            .where(ChatSession.id == session_id)
            .values(
                domain=domain,
                domain_confidence=domain_confidence,
                complexity_score=complexity_score,
                last_activity_at=func.now(),
            )
        )
        await self._session.execute(stmt)

    async def touch(self, session_id: uuid.UUID) -> None:
        """Marks the session active, routing state unchanged (a model asked by name)."""
        await self._session.execute(
            update(ChatSession).where(ChatSession.id == session_id).values(last_activity_at=func.now()))

    async def set_title_if_empty(self, session_id: uuid.UUID, title: str) -> None:
        await self._session.execute(
            update(ChatSession).where(ChatSession.id == session_id, ChatSession.title.is_(None)).values(title=title))

    async def delete(self, session_id: uuid.UUID, user_id: uuid.UUID | None = None) -> bool:
        """With its turns and chunks (ON DELETE CASCADE); with `user_id`, only that user's. True if deleted."""
        stmt = delete(ChatSession).where(ChatSession.id == session_id)
        if user_id is not None:
            stmt = stmt.where(ChatSession.user_id == user_id)
        return (await self._session.execute(stmt.returning(ChatSession.id))).first() is not None
