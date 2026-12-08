from __future__ import annotations

import uuid

from sqlalchemy import cast, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.types import Text

from database.models.api_key.schema import ApiKey
from database.models.user.schema import User


class ApiKeyRepository:
    """Data access for `api_keys`. Only flushes; get_session() owns the transaction."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def create(self, user_id: uuid.UUID, prefix: str, key_hash: str, name: str | None = None) -> ApiKey:
        key = ApiKey(user_id=user_id, prefix=prefix, key_hash=key_hash, name=name)
        self._session.add(key)
        await self._session.flush()
        return key

    async def authenticate(self, key_hash: str) -> tuple[ApiKey, User] | None:
        """The active key with this hash and its user; marks the key as used."""
        stmt = (select(ApiKey, User).join(User, User.id == ApiKey.user_id)
                .where(ApiKey.key_hash == key_hash, ApiKey.revoked_at.is_(None)))
        row = (await self._session.execute(stmt)).first()
        if row is None:
            return None
        await self._session.execute(update(ApiKey).where(ApiKey.id == row[0].id).values(last_used_at=func.now()))
        return row[0], row[1]

    async def authenticate_or_register(self, key_hash: str, user_name: str, prefix: str) -> tuple[ApiKey, User] | None:
        """For keys issued elsewhere (MOE_ROUTER_AUTH=trusted): the key's user, made with the key the
        first time it is seen. A revoked key stays refused (None): it is still there, so it is not
        made again. Two first requests with the same key at once end up with the same user: the
        second insert waits for the first one's row and then does nothing."""
        if (found := await self.authenticate(key_hash)) is not None:
            return found
        await self._session.execute(insert(User).values(name=user_name).on_conflict_do_nothing(
            index_elements=[User.name]))
        user_id = (await self._session.execute(select(User.id).where(User.name == user_name))).scalar_one()
        await self._session.execute(insert(ApiKey).values(
            user_id=user_id, prefix=prefix, key_hash=key_hash, name="auto").on_conflict_do_nothing(
            index_elements=[ApiKey.key_hash]))
        return await self.authenticate(key_hash)

    async def list(self, user_name: str | None = None, include_revoked: bool = False) -> list[tuple[ApiKey, str]]:
        stmt = select(ApiKey, User.name).join(User, User.id == ApiKey.user_id).order_by(User.name, ApiKey.created_at)
        if user_name is not None:
            stmt = stmt.where(User.name == user_name)
        if not include_revoked:
            stmt = stmt.where(ApiKey.revoked_at.is_(None))
        return [(k, n) for k, n in (await self._session.execute(stmt)).all()]

    async def find_active(self, ref: str, key_hash: str | None = None) -> list[ApiKey]:
        """Active keys whose id or prefix is `ref`, or whose hash is `key_hash` (`ref` is the key)."""
        match = or_(cast(ApiKey.id, Text) == ref, ApiKey.prefix == ref)
        if key_hash is not None:
            match = or_(match, ApiKey.key_hash == key_hash)
        stmt = select(ApiKey).where(ApiKey.revoked_at.is_(None), match)
        return list((await self._session.execute(stmt)).scalars().all())

    async def revoke(self, key_id: uuid.UUID) -> None:
        await self._session.execute(update(ApiKey).where(ApiKey.id == key_id).values(revoked_at=func.now()))
