from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """The one declarative base of every table (Alembic diffs against its metadata)."""
