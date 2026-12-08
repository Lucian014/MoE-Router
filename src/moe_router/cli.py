"""
moe_router/cli.py -- the commands of the image.

    python -m moe_router serve [--registry PATH] [--host H] [--port P]
    python -m moe_router registry check [PATH] [--probe]
    python -m moe_router db upgrade | current                   the schema (Alembic)
    python -m moe_router keys create USER [--name LABEL]        prints the new key, once
    python -m moe_router keys list [--user USER] [--all]
    python -m moe_router keys revoke ID_OR_PREFIX
    python -m moe_router users list | delete USER               delete: with keys and conversations
    python -m moe_router index                                  the indexer, as its own process
    python -m moe_router index --reindex [--force] | --status

`registry check` validates a registry file and prints the routing table (exit 1 on errors), with
--probe it also asks every model's server and shows the table with the models that answer. Use it
before applying a ConfigMap, or in CI.

`db`, `keys`, `users` and `index` use the database (POSTGRES_*); `keys create` makes the user
when it doesn't exist yet. `index --reindex` queues every turn not indexed with the current rules
and embedding model (and those that ran out of attempts) for the indexers; with --force it
rebuilds every turn itself, here and now.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from moe_router.registry import RegistryError, load_registry
from moe_router.settings import Settings


def _settings(args) -> Settings:
    overrides = {k: v for k, v in {"registry": getattr(args, "registry", None),
                                   "host": getattr(args, "host", None),
                                   "port": getattr(args, "port", None)}.items() if v is not None}
    return Settings(**overrides)


def serve(args) -> int:
    import uvicorn

    from moe_router.app import create_app

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)      # not a line per health check
    settings = _settings(args)
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port,
                timeout_graceful_shutdown=settings.shutdown_grace_seconds)
    return 0


def check(args) -> int:
    settings = _settings(args)
    path = args.path or settings.registry
    try:
        registry = load_registry(path)
    except (RegistryError, OSError) as e:
        print(f"{path}: {e}", file=sys.stderr)
        return 1
    print(f"{path}: valid")
    if not args.probe:
        print("\n".join(registry.describe()))
        return 0

    from moe_router.health import HealthMonitor

    async def probe():
        monitor = HealthMonitor(settings.health_timeout_seconds)
        try:
            await monitor.check(registry)
        finally:
            await monitor.close()
        return monitor

    monitor = asyncio.run(probe())
    for m in registry.enabled:
        s = monitor.statuses[m.name]
        if s.up:
            print(f"  [up]   {m.name:24s} served as {s.served_name}, "
                  f"context {monitor.context_window(m, registry)}")
        else:
            print(f"  [down] {m.name:24s} {s.error}")
    print("\n".join(registry.describe(monitor.up(registry))))
    return 0


# ------------------------------------------------------------------ database
DATABASE_DIR = Path(__file__).resolve().parents[1] / "database"


def _alembic_config():
    from alembic.config import Config

    cfg = Config(str(DATABASE_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(DATABASE_DIR / "migrations"))
    return cfg


def db(args) -> int:
    from alembic import command

    if args.action == "current":
        command.current(_alembic_config(), verbose=False)
        return 0
    _wait_for_database(args.wait)
    command.upgrade(_alembic_config(), "head")
    return 0


def _wait_for_database(seconds: float) -> None:
    """Until Postgres accepts a connection, for at most `seconds` (a pod's init container starts
    together with the database). The last error is raised when the time is up."""
    import time

    from sqlalchemy import create_engine, text
    from sqlalchemy.exc import OperationalError

    from shared.config import get_postgres_settings

    engine = create_engine(get_postgres_settings().sync_url)
    deadline = time.monotonic() + seconds
    try:
        while True:
            try:
                with engine.connect() as connection:
                    connection.execute(text("SELECT 1"))
                return
            except OperationalError as e:
                if time.monotonic() >= deadline:
                    raise
                print(f"waiting for the database: {str(e.orig).strip().splitlines()[0]}", file=sys.stderr)
                time.sleep(2)
    finally:
        engine.dispose()


def _run(coro) -> int:
    """Runs a database command and closes the connection pool."""
    from database import dispose_engine

    async def go():
        try:
            return await coro
        finally:
            await dispose_engine()
    return asyncio.run(go())


def _when(t) -> str:
    return t.strftime("%Y-%m-%d %H:%M") if t else "-"


def keys(args) -> int:
    from database import ApiKeyRepository, UserRepository, get_session
    from moe_router.auth import hash_key, key_prefix, new_key

    async def create():
        key = new_key()
        async with get_session() as s:
            user = await UserRepository(s).get_or_create(args.user)
            await ApiKeyRepository(s).create(user.id, key_prefix(key), hash_key(key), args.name)
        print(key)
        print(f"API key for {args.user} (prefix {key_prefix(key)}). It is shown only now: store it, "
              f"the router keeps only its hash.", file=sys.stderr)
        return 0

    async def list_():
        async with get_session() as s:
            rows = await ApiKeyRepository(s).list(args.user, include_revoked=args.all)
        if not rows:
            print("no keys")
            return 0
        print(f"{'prefix':12s} {'user':20s} {'name':14s} {'created':16s} {'last used':16s} {'revoked':16s} id")
        for k, user in rows:
            print(f"{k.prefix:12s} {user:20s} {k.name or '-':14s} {_when(k.created_at):16s} "
                  f"{_when(k.last_used_at):16s} {_when(k.revoked_at):16s} {k.id}")
        return 0

    async def revoke():
        async with get_session() as s:
            repo = ApiKeyRepository(s)
            found = await repo.find_active(args.ref, key_hash=hash_key(args.ref))
            if len(found) != 1:
                print(f"{len(found)} active keys match {args.ref!r}" + ("; use the id" if found else ""),
                      file=sys.stderr)
                return 1
            await repo.revoke(found[0].id)
        print(f"revoked {found[0].prefix} ({found[0].id}); routers that cached it accept it for at most "
              f"MOE_ROUTER_KEY_CACHE_SECONDS more")
        return 0

    return _run({"create": create, "list": list_, "revoke": revoke}[args.action]())


def users(args) -> int:
    from database import UserRepository, get_session

    async def list_():
        async with get_session() as s:
            rows = await UserRepository(s).list()
        if not rows:
            print("no users")
            return 0
        print(f"{'user':24s} {'keys':>5s} {'conversations':>14s} created")
        for r in rows:
            print(f"{r.user.name:24s} {r.active_keys:5d} {r.conversations:14d} {_when(r.user.created_at)}")
        return 0

    async def delete():
        async with get_session() as s:
            deleted = await UserRepository(s).delete(args.user)
        print(f"deleted {args.user}, with their keys and conversations" if deleted else f"no user {args.user!r}")
        return 0 if deleted else 1

    return _run({"list": list_, "delete": delete}[args.action]())


def index(args) -> int:
    from moe_router.indexing import Indexer, enqueue_stale, make_embedder, reindex_all
    from shared.config import get_lifecycle_settings, get_memory_settings
    from shared.lifecycle import install_stop_signals, set_ready

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings()
    max_attempts = get_memory_settings().max_attempts

    async def status():
        from database import IndexJobRepository, get_session

        async with get_session() as s:
            repo = IndexJobRepository(s)
            counts = await repo.counts(max_attempts)
            failed = await repo.list_failed(max_attempts)
        print(f"queue: {counts.due} due, {counts.later} in progress or waiting to retry, {counts.failed} failed")
        for job in failed:
            print(f"  turn {job.turn_id}: {job.last_error}")
        return 0

    async def reindex():
        embedder = make_embedder()
        try:
            if args.force:
                done, failed = await reindex_all(embedder)
                print(f"{done} turn(s) reindexed, {failed} failed")
                return 1 if failed else 0
            print(f"{await enqueue_stale(embedder.model)} turn(s) queued for the indexers")
            return 0
        finally:
            await embedder.close()

    async def work():
        ready_file = get_lifecycle_settings().ready_file
        embedder = make_embedder()
        indexer = Indexer(embedder, max_attempts, settings.index_poll_seconds, settings.index_lease_seconds)
        stop = install_stop_signals()
        task = asyncio.create_task(indexer.run())
        set_ready(ready_file, True)
        await stop.wait()
        set_ready(ready_file, False)
        indexer.stop()
        await task
        await embedder.close()
        return 0

    if args.status:
        return _run(status())
    return _run(reindex() if args.reindex else work())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="moe-router")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("serve", help="run the HTTP API")
    p.add_argument("--registry", help="registry file (default: MOE_ROUTER_REGISTRY)")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.set_defaults(func=serve)

    p = commands.add_parser("registry", help="the model catalog")
    actions = p.add_subparsers(dest="action", required=True)
    p = actions.add_parser("check", help="validate a registry file and print the routing table")
    p.add_argument("path", nargs="?", help="registry file (default: MOE_ROUTER_REGISTRY)")
    p.add_argument("--probe", action="store_true", help="also ask every model's server (GET /models)")
    p.set_defaults(func=check)

    p = commands.add_parser("db", help="the database schema")
    p.add_argument("action", choices=["upgrade", "current"])
    p.add_argument("--wait", type=float, default=0, metavar="SECONDS",
                   help="upgrade: wait this long for the database to accept connections")
    p.set_defaults(func=db)

    p = commands.add_parser("keys", help="API keys")
    actions = p.add_subparsers(dest="action", required=True)
    a = actions.add_parser("create", help="a new key for USER (made if missing); prints it once")
    a.add_argument("user")
    a.add_argument("--name", help="a label: laptop, ci, ...")
    a = actions.add_parser("list", help="the keys (active only, unless --all)")
    a.add_argument("--user")
    a.add_argument("--all", action="store_true", help="also the revoked ones")
    a = actions.add_parser("revoke", help="refuse a key from now on: by its id, its prefix or the key itself")
    a.add_argument("ref", help="id, prefix (keys list) or the whole key (a trusted key: its prefix is its hash's)")
    p.set_defaults(func=keys)

    p = commands.add_parser("users", help="the users")
    actions = p.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    a = actions.add_parser("delete", help="the user, with their keys and conversations")
    a.add_argument("user")
    p.set_defaults(func=users)

    p = commands.add_parser("index", help="the indexer (memory): stored turns -> chunks")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--reindex", action="store_true", help="queue every turn that needs indexing, then exit")
    group.add_argument("--status", action="store_true", help="the queue: due, in progress, failed")
    p.add_argument("--force", action="store_true", help="with --reindex: rebuild every turn here and now")
    p.set_defaults(func=index)

    args = parser.parse_args(argv)
    if getattr(args, "force", False) and not args.reindex:
        parser.error("--force goes with --reindex")
    return args.func(args)
