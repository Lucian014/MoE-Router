import datetime

from sqlalchemy import BigInteger, DateTime, ForeignKey, Index, Integer, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from database.base import Base


class IndexJob(Base):
    """A stored turn that still has to be indexed (chunks + embeddings). The queue of the indexer,
    in Postgres instead of a message broker: written in the transaction that stores the turn, so
    no turn is ever left out, and taken with FOR UPDATE SKIP LOCKED, so any number of indexers
    can share it (IndexJobRepository.claim).

    A taken job gets `run_after` pushed forward by its lease: if the indexer dies, the job comes
    back once the lease ends. A failed one comes back after a backoff, until `attempts` reaches
    MEMORY_MAX_ATTEMPTS; then it stays, with its `last_error`, until `moe-router index --reindex`."""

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
