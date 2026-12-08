from __future__ import annotations

import datetime
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from database.models.index_job.schema import IndexJob


@dataclass(frozen=True)
class QueueCounts:
    due: int            # can be taken now
    later: int          # being indexed (lease not over) or waiting for a retry
    failed: int         # out of attempts


class IndexJobRepository:
    """Data access for `index_jobs`. Only flushes; get_session() owns the transaction."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def enqueue(self, turn_ids: Sequence[int]) -> None:
        """Adds the turns to the queue; one already there starts over (attempts 0, due now)."""
        if not turn_ids:
            return
        stmt = insert(IndexJob).values([{"turn_id": t} for t in turn_ids])
        stmt = stmt.on_conflict_do_update(
            index_elements=[IndexJob.turn_id],
            set_={"attempts": 0, "run_after": func.now(), "last_error": None},
        )
        await self._session.execute(stmt)

    async def claim(self, lease_seconds: float, max_attempts: int) -> tuple[int, int] | None:
        """Takes the job due longest ago: (turn_id, attempt number), or None when none is due.
        The job is hidden for `lease_seconds`; done() or failed() ends it sooner."""
        due = (
            select(IndexJob.turn_id)
            .where(IndexJob.run_after <= func.now(), IndexJob.attempts < max_attempts)
            .order_by(IndexJob.run_after)
            .limit(1)
            .with_for_update(skip_locked=True)
            .scalar_subquery()
        )
        stmt = (
            update(IndexJob)
            .where(IndexJob.turn_id == due)
            .values(attempts=IndexJob.attempts + 1,
                    run_after=func.now() + datetime.timedelta(seconds=lease_seconds))
            .returning(IndexJob.turn_id, IndexJob.attempts)
        )
        row = (await self._session.execute(stmt)).first()
        return None if row is None else (row[0], row[1])

    async def done(self, turn_id: int) -> None:
        await self._session.execute(delete(IndexJob).where(IndexJob.turn_id == turn_id))

    async def failed(self, turn_id: int, error: str, retry_seconds: float) -> None:
        stmt = (
            update(IndexJob)
            .where(IndexJob.turn_id == turn_id)
            .values(last_error=error[:2000], run_after=func.now() + datetime.timedelta(seconds=retry_seconds))
        )
        await self._session.execute(stmt)

    async def counts(self, max_attempts: int) -> QueueCounts:
        left = IndexJob.attempts < max_attempts
        is_due = IndexJob.run_after <= func.now()
        stmt = select(func.count().filter(left & is_due), func.count().filter(left & ~is_due),
                      func.count().filter(~left))
        return QueueCounts(*(await self._session.execute(stmt)).one())

    async def list_failed(self, max_attempts: int, limit: int = 20) -> list[IndexJob]:
        stmt = (select(IndexJob).where(IndexJob.attempts >= max_attempts)
                .order_by(IndexJob.created_at).limit(limit))
        return list((await self._session.execute(stmt)).scalars().all())
