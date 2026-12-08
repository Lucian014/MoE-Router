"""
moe_router/cli.py -- the commands of the image.

    python -m moe_router serve [--registry PATH] [--host H] [--port P]
    python -m moe_router registry check [PATH] [--probe]

`registry check` validates a registry file and prints the routing table (exit 1 on errors), with
--probe it also asks every model's server and shows the table with the models that answer. Use it
before applying a ConfigMap, or in CI.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys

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
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)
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

    args = parser.parse_args(argv)
    return args.func(args)
