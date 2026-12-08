from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from database.models.api_key.schema import ApiKey
from database.models.chat_session.schema import ChatSession
from database.models.user.schema import User


@dataclass(frozen=True)
class UserSummary:
    user: User
    active_keys: int
    conversations: int


class UserRepository:
    """Data access for `users`. Only flushes; get_session() owns the transaction."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def get_by_name(self, name: str) -> User | None:
        return (await self._session.execute(select(User).where(User.name == name))).scalar_one_or_none()

    async def get_or_create(self, name: str) -> User:
        await self._session.execute(insert(User).values(name=name).on_conflict_do_nothing(index_elements=[User.name]))
        return await self.get_by_name(name)

    async def list(self) -> list[UserSummary]:
        keys = (select(func.count()).where(ApiKey.user_id == User.id, ApiKey.revoked_at.is_(None))
                .correlate(User).scalar_subquery())
        conversations = select(func.count()).where(ChatSession.user_id == User.id).correlate(User).scalar_subquery()
        rows = (await self._session.execute(select(User, keys, conversations).order_by(User.name))).all()
        return [UserSummary(u, k, c) for u, k, c in rows]

    async def delete(self, name: str) -> bool:
        """Deletes the user with their keys and conversations (ON DELETE CASCADE)."""
        result = await self._session.execute(delete(User).where(User.name == name).returning(User.id))
        return result.first() is not None
