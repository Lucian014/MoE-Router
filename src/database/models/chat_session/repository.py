from __future__ import annotations

import datetime
import uuid

from sqlalchemy import delete, func, or_, select, tuple_, update
from sqlalchemy.ext.asyncio import AsyncSession

from database.models.chat_session.schema import ChatSession

CLAIMED, BUSY, MISSING = "claimed", "busy", "missing"


class ChatSessionRepository:
    """Data access for `sessions`. Like every repository here it only flushes; the surrounding
    get_session() owns the transaction."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(self, user_id: uuid.UUID, title: str | None = None) -> ChatSession:
        row = ChatSession(user_id=user_id, title=title)
        self._session.add(row)
        await self._session.flush()
        await self._session.refresh(row)        # created_at, last_activity_at from the server
        return row

    async def get(self, session_id: uuid.UUID) -> ChatSession | None:
        return await self._session.get(ChatSession, session_id)

    async def get_for_user(self, session_id: uuid.UUID, user_id: uuid.UUID) -> ChatSession | None:
        """The conversation if it is this user's: someone else's id looks the same as a missing one."""
        stmt = select(ChatSession).where(ChatSession.id == session_id, ChatSession.user_id == user_id)
        return (await self._session.execute(stmt)).scalar_one_or_none()

    async def list_for_user(self, user_id: uuid.UUID, limit: int,
                            after: uuid.UUID | None = None) -> list[ChatSession]:
        """The user's conversations, the most recently active first. `after`: the last one of the
        previous page (a cursor: (last activity, id) is unique, a timestamp alone isn't)."""
        order = (ChatSession.last_activity_at, ChatSession.id)
        stmt = (select(ChatSession).where(ChatSession.user_id == user_id)
                .order_by(*(c.desc() for c in order)).limit(limit))
        if after is not None:
            # (last_activity_at, id) < (SELECT last_activity_at, id FROM sessions WHERE id = :after)
            cursor = select(*order).where(ChatSession.id == after, ChatSession.user_id == user_id)
            stmt = stmt.where(tuple_(*order) < cursor.scalar_subquery())
        return list((await self._session.execute(stmt)).scalars().all())

    async def claim(self, session_id: uuid.UUID, user_id: uuid.UUID, request_id: str, seconds: float) -> str:
        """Marks the conversation as answering `request_id` for at most `seconds`: CLAIMED, BUSY
        (another request holds it and its time hasn't run out) or MISSING (no such conversation
        for this user).

        One UPDATE, so two requests (on two replicas) can't both win: the second waits for the
        first one's row lock and then no longer matches the WHERE."""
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
        """Ends `request_id`'s claim. A no-op when it already expired and another request took over."""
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
        """Store the effective routing of the turn just answered and mark the session active."""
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
        """Mark the session active without changing its routing state (a model asked by name)."""
        await self._session.execute(
            update(ChatSession).where(ChatSession.id == session_id).values(last_activity_at=func.now()))

    async def set_title_if_empty(self, session_id: uuid.UUID, title: str) -> None:
        await self._session.execute(
            update(ChatSession).where(ChatSession.id == session_id, ChatSession.title.is_(None)).values(title=title))

    async def delete(self, session_id: uuid.UUID, user_id: uuid.UUID | None = None) -> bool:
        """Deletes the session with its turns and chunks (ON DELETE CASCADE). With `user_id`: only
        if it is that user's. True when something was deleted."""
        stmt = delete(ChatSession).where(ChatSession.id == session_id)
        if user_id is not None:
            stmt = stmt.where(ChatSession.user_id == user_id)
        return (await self._session.execute(stmt.returning(ChatSession.id))).first() is not None
