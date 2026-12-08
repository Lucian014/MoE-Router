import datetime
import uuid

from sqlalchemy import DateTime, ForeignKey, Index, String, Text, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from database.base import Base


class ApiKey(Base):
    """An API key of a user. Only its SHA-256 is stored: the key itself is shown once, when it is
    created (moe-router keys create). `prefix` (the key's first characters) is what lists show and
    what `keys revoke` accepts, so a key can be recognized without being stored.

    A plain hash, no salt or slow hash: the keys are 256 random bits, nothing to guess."""

    __tablename__ = "api_keys"
    __table_args__ = (Index("ix_api_keys_user_id", "user_id"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("users.id", ondelete="CASCADE", name="fk_api_keys_user"), nullable=False
    )
    name: Mapped[str | None] = mapped_column(Text, nullable=True)          # a label: "laptop", "ci"
    prefix: Mapped[str] = mapped_column(String(16), nullable=False)
    key_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)

    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    # updated when the router looks the key up in the database, i.e. at most once per cache period
    last_used_at: Mapped[datetime.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def __repr__(self) -> str:
        return f"<ApiKey id={self.id} prefix={self.prefix!r} user_id={self.user_id}>"
