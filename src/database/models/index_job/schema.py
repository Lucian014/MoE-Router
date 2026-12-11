import datetime

from sqlalchemy import BigInteger, DateTime, ForeignKey, Index, Integer, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from database.base import Base


class IndexJob(Base):
    """A turn still to index. Enqueued in the transaction that stores the turn (none is lost), taken with
    FOR UPDATE SKIP LOCKED; a taken job's `run_after` moves by its lease (back if the indexer dies), a failed
    one retries after a backoff until MEMORY_MAX_ATTEMPTS, then waits for `moe-router index --reindex`."""

    __tablename__ = "index_jobs"
    __table_args__ = (Index("ix_index_jobs_run_after", "run_after"),)

    turn_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("turns.id", ondelete="CASCADE", name="fk_index_jobs_turn"), primary_key=True
    )
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    run_after: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    def __repr__(self) -> str:
        return f"<IndexJob turn_id={self.turn_id} attempts={self.attempts}>"
