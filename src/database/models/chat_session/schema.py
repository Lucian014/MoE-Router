import datetime
import uuid

from sqlalchemy import REAL, DateTime, ForeignKey, Index, String, Text, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from database.base import Base


class ChatSession(Base):
    """One conversation of a user. Holds the effective routing state of its last turn, which the
    router inherits when a prompt is too short or too ambiguous to classify (docs/rag-planv2.md, 4.1).

    Named ChatSession, not Session, to stay clear of SQLAlchemy's own Session."""

    __tablename__ = "sessions"
    __table_args__ = (Index("ix_sessions_user_activity", "user_id", "last_activity_at"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("users.id", ondelete="CASCADE", name="fk_sessions_user"), nullable=False
    )
    # given at creation, else the start of the first prompt
    title: Mapped[str | None] = mapped_column(Text, nullable=True)

    domain: Mapped[str | None] = mapped_column(String(64), nullable=True)
    domain_confidence: Mapped[float | None] = mapped_column(REAL, nullable=True)
    complexity_score: Mapped[float | None] = mapped_column(REAL, nullable=True)

    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    last_activity_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    # the request in progress and until when it may hold the conversation:
    # one request at a time per conversation, see ChatSessionRepository.claim()
    busy_request: Mapped[str | None] = mapped_column(String(64), nullable=True)
    busy_until: Mapped[datetime.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def __repr__(self) -> str:
        return f"<ChatSession id={self.id} user_id={self.user_id} domain={self.domain!r}>"
