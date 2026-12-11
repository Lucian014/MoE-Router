import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import create_engine, pool, text

# the directory that contains database/ (src/), so `import database` works when Alembic runs from database/
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# registers every table on Base.metadata; without it autogenerate would drop every table
import database.models  # noqa: E402,F401
from database.base import Base  # noqa: E402
from shared.config import get_postgres_settings  # noqa: E402

config = context.config

# any fixed number, the same in every process that migrates this database
MIGRATION_LOCK = 0x6D6F65  # "moe"

# The URL comes from shared.config (the app's POSTGRES_* vars) and goes straight to SQLAlchemy, not through
# config.set_main_option(): Alembic's configparser chokes on a '%' in the password.

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Emit SQL to stdout without a live DB connection (`alembic upgrade --sql`)."""
    url = get_postgres_settings().sync_url.render_as_string(hide_password=False)
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Safe to run concurrently (one init container per pod): the advisory lock serializes them."""
    connectable = create_engine(get_postgres_settings().sync_url, poolclass=pool.NullPool)

    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)

        with context.begin_transaction():
            connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": MIGRATION_LOCK})
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
