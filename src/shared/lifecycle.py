"""Readiness file and graceful shutdown for a process without an HTTP server (`moe-router index`)."""
import asyncio
import signal
from pathlib import Path


def install_stop_signals() -> asyncio.Event:
    """An event set by SIGTERM (pod stopping) or SIGINT."""
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    return stop


def set_ready(path: str, ready: bool) -> None:
    """Create / remove the file the pod's exec readinessProbe checks."""
    p = Path(path)
    if ready:
        p.touch()
    else:
        p.unlink(missing_ok=True)
