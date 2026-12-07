"""The catalog's vLLM servers on the A100, from one file (values/values-a100.yaml).

One `vllm serve` per inference_host port: --served-model-name = the model_ids on that port (the
worker's health check looks them up in /v1/models), --max-model-len = their context_window,
--gpu-memory-utilization = gpu_memory, weights = hf_repo. Bound to 127.0.0.1 only (the machine is
shared); the workstation forwards the ports with `tunnel`.

On the A100, with the vLLM venv's python (it has pyyaml and huggingface_hub):
    python scripts/a100/vllm_models.py plan        # the servers and their GPU share, nothing started
    python scripts/a100/vllm_models.py download    # the weights, into HF_HOME
    python scripts/a100/vllm_models.py start       # one by one, each waits until it answers
    python scripts/a100/vllm_models.py status
    python scripts/a100/vllm_models.py stop        # when not in use: the GPU is shared
    (--only <model_id> ... limits download / start / stop to those models' servers)

On the workstation (VPN up):
    python scripts/a100/vllm_models.py tunnel --ssh <user>@<a100>
    python scripts/a100/vllm_models.py run --ssh <user>@<a100> -- bash scripts/load_test/scenarios.sh
`run` = start the servers on the A100 (over ssh), open the tunnel, run the command, then always
(the command failed, Ctrl-C) close the tunnel and stop the servers: the VRAM is freed.

The `a100:` section of the values file: gpuLimit (the enabled servers' gpu_memory must add up to
at most this), stopAfterHours (`start` arms a timer on the A100 that stops every server after
this long, in case nobody does -- a dropped VPN, a forgotten `stop`; 0 = none; `stop` disarms it).

Started servers: pid files and logs in scripts/a100/run/ (git-ignored), `vllm-<port>.log`.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VALUES = ROOT / "values" / "values-a100.yaml"
DEFAULT_RUN_DIR = Path(__file__).resolve().with_name("run")
DEFAULT_CONTEXT_WINDOW = 4096        # = shared.config.DEFAULT_CONTEXT_WINDOW (not imported: other venv)
SERVE_HOST = "127.0.0.1"
# skipped by `download`: original checkpoints, GGUF / ONNX exports -- vLLM loads the safetensors
IGNORE_PATTERNS = ["original/*", "*.pth", "*.gguf", "onnx/*", "*.onnx"]


@dataclass(frozen=True)
class Settings:
    gpu_limit: float = 1.0          # the enabled servers' gpu_memory adds up to at most this
    stop_after_hours: float = 0     # start: stop every server after this long; 0 = never


@dataclass(frozen=True)
class Server:
    port: int
    bind: str                  # the inference_host address the cluster calls (tunnel side)
    hf_repo: str
    names: tuple[str, ...]     # model_ids served under this port
    gpu_memory: float
    max_model_len: int
    vllm_args: tuple[str, ...] = ()


def read_values(values_path: Path) -> dict:
    with open(values_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_settings(values_path: Path) -> Settings:
    """The values file's `a100:` section."""
    section = read_values(values_path).get("a100") or {}
    settings = Settings(gpu_limit=float(section.get("gpuLimit", 1.0)),
                        stop_after_hours=float(section.get("stopAfterHours", 0)))
    if not 0 < settings.gpu_limit <= 1:
        raise ValueError(f"a100.gpuLimit is a fraction of the GPU, 0 < it <= 1, got {settings.gpu_limit}")
    if settings.stop_after_hours < 0:
        raise ValueError(f"a100.stopAfterHours must be >= 0 (0 = never), got {settings.stop_after_hours}")
    return settings


def load_servers(values_path: Path) -> list[Server]:
    """The enabled vLLM models of the values file's catalog, grouped by inference_host port."""
    models = (read_values(values_path).get("catalog") or {}).get("models") or []
    groups: dict[int, list[dict]] = {}
    hosts: dict[int, str] = {}
    for m in models:
        if m.get("engine") != "vllm" or str(m.get("enabled", True)).lower() == "false":
            continue
        url = urlparse(m.get("inference_host") or "")
        if not url.hostname or not url.port:
            raise ValueError(f"{m['model_id']}: inference_host needs a host and a port, got {m.get('inference_host')!r}")
        for key in ("hf_repo", "gpu_memory"):
            if not m.get(key):
                raise ValueError(f"{m['model_id']}: needs {key} (see the comment at the top of {values_path.name})")
        if not 0 < float(m["gpu_memory"]) < 1:
            raise ValueError(f"{m['model_id']}: gpu_memory is a fraction of the GPU, 0 < it < 1, got {m['gpu_memory']}")
        groups.setdefault(url.port, []).append(m)
        hosts.setdefault(url.port, url.hostname)
        if hosts[url.port] != url.hostname:
            raise ValueError(f"port {url.port}: two addresses ({hosts[url.port]}, {url.hostname})")

    servers = []
    for port, group in sorted(groups.items()):
        for key in ("hf_repo", "gpu_memory", "vllm_args"):
            if len({repr(m.get(key)) for m in group}) > 1:
                ids = [m["model_id"] for m in group]
                raise ValueError(f"port {port} serves {ids} from one server: they need the same {key}")
        first = group[0]
        servers.append(Server(
            port=port, bind=hosts[port], hf_repo=first["hf_repo"],
            names=tuple(m["model_id"] for m in group),
            gpu_memory=float(first["gpu_memory"]),
            max_model_len=max(int(m.get("context_window") or DEFAULT_CONTEXT_WINDOW) for m in group),
            vllm_args=tuple(str(a) for a in first.get("vllm_args") or ()),
        ))
    total = round(sum(s.gpu_memory for s in servers), 4)
    limit = load_settings(values_path).gpu_limit
    if total > limit:
        raise ValueError(f"the enabled servers need {total:.2f} of the GPU, more than a100.gpuLimit {limit}: "
                         f"disable a model (enabled: false) or lower a gpu_memory")
    return servers


def select(servers: list[Server], only: list[str] | None) -> list[Server]:
    if not only:
        return servers
    known = {n for s in servers for n in s.names}
    unknown = sorted(set(only) - known)
    if unknown:
        raise ValueError(f"not an enabled vLLM model: {unknown} (enabled: {sorted(known)})")
    return [s for s in servers if set(s.names) & set(only)]


def serve_command(server: Server, vllm_bin: str) -> list[str]:
    return [vllm_bin, "serve", server.hf_repo,
            "--served-model-name", *server.names,
            "--host", SERVE_HOST, "--port", str(server.port),
            "--gpu-memory-utilization", str(server.gpu_memory),
            "--max-model-len", str(server.max_model_len),
            *server.vllm_args]


def tunnel_command(servers: list[Server], ssh_host: str, autossh: bool) -> list[str]:
    """One SSH connection forwarding every server's port to the address the cluster calls."""
    cmd = ["autossh", "-M", "0"] if autossh else ["ssh"]
    cmd += ["-N", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3", "-o", "ExitOnForwardFailure=yes"]
    for s in servers:
        cmd += ["-L", f"{s.bind}:{s.port}:{SERVE_HOST}:{s.port}"]
    return cmd + [ssh_host]


def remote_command(remote_dir: str, command: str, only: list[str] | None) -> str:
    """This script on the A100, as one ssh command line. remote_dir in double quotes: its $USER
    expands on the A100."""
    only_args = (" --only " + " ".join(shlex.quote(m) for m in only)) if only else ""
    return (f'cd "{remote_dir}" && . ./env.sh && cd MoE-Router && '
            f"../.venv-vllm/bin/python scripts/a100/vllm_models.py {command}{only_args}")


def default_vllm_bin() -> str:
    """The `vllm` next to this python (the vLLM venv), else the one on PATH."""
    sibling = Path(sys.executable).with_name("vllm")
    return str(sibling) if sibling.exists() else "vllm"


# ------------------------------------------------------------------------ process / health

def served_names(port: int, timeout: float = 3.0, host: str = SERVE_HOST) -> set[str] | None:
    """The model ids the server on this port serves; None if nothing answers."""
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/v1/models", timeout=timeout) as r:
            return {m.get("id") for m in json.loads(r.read()).get("data", [])}
    except Exception:
        return None


def port_in_use(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex((SERVE_HOST, port)) == 0


def pid_file(run_dir: Path, server: Server) -> Path:
    return run_dir / f"vllm-{server.port}.pid"


def log_file(run_dir: Path, server: Server) -> Path:
    return run_dir / f"vllm-{server.port}.log"


def our_pid(run_dir: Path, server: Server) -> int | None:
    """The pid we started for this server, if it still runs and is still a vLLM process."""
    path = pid_file(run_dir, server)
    try:
        pid = int(path.read_text().strip())
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (OSError, ValueError):
        return None
    return pid if b"vllm" in cmdline else None


def alive(pid: int) -> bool:
    """Running: it exists and isn't a zombie (exited, not yet reaped by its parent)."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def log_line(run_dir: Path, server: Server, marker: str) -> str | None:
    """The last line of the server's log containing `marker`."""
    try:
        lines = log_file(run_dir, server).read_text(errors="replace").splitlines()
    except OSError:
        return None
    hits = [line for line in lines if marker in line]
    return hits[-1].strip() if hits else None


def tail(path: Path, n: int = 30) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return "(no log)"


def gpu_memory_mib() -> tuple[int, int] | None:
    """(used, total) MiB of the first GPU, from nvidia-smi; None without it."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        used, total = (int(x) for x in out.splitlines()[0].split(","))
        return used, total
    except (subprocess.SubprocessError, ValueError, IndexError):
        return None


# ------------------------------------------------------------------------ auto-stop timer

def timer_file(run_dir: Path) -> Path:
    return run_dir / "autostop.pid"


def timer(run_dir: Path) -> tuple[int, float] | None:
    """(pid, when it fires as epoch seconds) of the armed auto-stop timer, if it still waits."""
    try:
        pid_text, deadline = timer_file(run_dir).read_text().split()
        pid = int(pid_text)
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (OSError, ValueError):
        return None
    return (pid, float(deadline)) if b"vllm_models.py" in cmdline and alive(pid) else None


def disarm_timer(run_dir: Path) -> None:
    armed = timer(run_dir)
    if armed and armed[0] != os.getpid():       # the timer itself runs `stop` when it fires
        os.killpg(armed[0], signal.SIGTERM)
    timer_file(run_dir).unlink(missing_ok=True)


def arm_timer(args, hours: float) -> None:
    """A detached `sleep; stop` on this machine: every server stops after `hours`, even if the
    workstation never comes back to stop them."""
    disarm_timer(args.run_dir)
    seconds = round(hours * 3600)
    stop = [sys.executable, str(Path(__file__).resolve()), "stop",
            "--values", str(args.values.resolve()), "--run-dir", str(args.run_dir.resolve())]
    with open(args.run_dir / "autostop.log", "a", encoding="utf-8") as out:
        proc = subprocess.Popen(["sh", "-c", f'sleep {seconds} && exec "$0" "$@"', *stop],
                                stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    deadline = time.time() + seconds
    timer_file(args.run_dir).write_text(f"{proc.pid} {deadline}")
    print(f"[OK] every server stops by itself at {time.strftime('%H:%M', time.localtime(deadline))} "
          f"({hours:g} h; `stop` before that disarms it)")


# ------------------------------------------------------------------------------- commands

def cmd_plan(servers: list[Server], args) -> int:
    print(f"{'port':>5}  {'gpu':>5}  {'ctx':>6}  {'hf_repo':38}  served as")
    for s in servers:
        print(f"{s.port:>5}  {s.gpu_memory:>5.2f}  {s.max_model_len:>6}  {s.hf_repo:38}  {', '.join(s.names)}")
    print(f"total GPU share: {sum(s.gpu_memory for s in servers):.2f}")
    mem = gpu_memory_mib()
    if mem:
        print(f"GPU now: {mem[0]} / {mem[1]} MiB used")
    return 0


def cmd_download(servers: list[Server], args) -> int:
    from huggingface_hub import snapshot_download
    failed = []
    for repo in dict.fromkeys(s.hf_repo for s in servers):
        print(f"[..] {repo}", flush=True)
        try:
            path = snapshot_download(repo, ignore_patterns=IGNORE_PATTERNS)
            print(f"[OK] {repo} -> {path}")
        except Exception as e:      # gated without HF_TOKEN / license, typo, network
            print(f"[!] {repo}: {type(e).__name__}: {e}\n    gated model? accept its license on huggingface.co "
                  f"and export HF_TOKEN")
            failed.append(repo)
    return 1 if failed else 0


def start_one(server: Server, args) -> bool:
    names = set(server.names)
    served = served_names(server.port)
    if served is not None and names <= served:
        print(f"[OK] :{server.port} already serves {sorted(names)}")
        return True
    pid = our_pid(args.run_dir, server)
    if pid is not None:
        print(f"[!] :{server.port} was started before and doesn't answer yet (pid {pid}): `status`, or `stop` it")
        return False
    if served is not None or port_in_use(server.port):
        print(f"[!] :{server.port} is taken by something else (serving: {sorted(served or [])})")
        return False

    log = log_file(args.run_dir, server)
    cmd = serve_command(server, args.vllm)
    print(f"[..] :{server.port} {', '.join(server.names)}  (log: {log})", flush=True)
    with open(log, "a", encoding="utf-8") as out:
        out.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(cmd)}\n")
        out.flush()
        # its own session: `stop` signals the whole group (vLLM's engine core is a child process)
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    pid_file(args.run_dir, server).write_text(str(proc.pid))

    started = time.monotonic()
    while time.monotonic() - started < args.timeout:
        if proc.poll() is not None:
            print(f"[!] :{server.port} exited with {proc.returncode}; the end of its log:\n{tail(log)}")
            pid_file(args.run_dir, server).unlink(missing_ok=True)
            return False
        served = served_names(server.port)
        if served is not None and names <= served:
            concurrency = log_line(args.run_dir, server, "Maximum concurrency")
            print(f"[OK] :{server.port} up in {time.monotonic() - started:.0f} s"
                  + (f"\n     {concurrency}" if concurrency else ""))
            return True
        time.sleep(5)
    print(f"[!] :{server.port} not up after {args.timeout:.0f} s (still running, pid {proc.pid}); "
          f"the end of its log:\n{tail(log)}")
    return False


def cmd_start(servers: list[Server], args) -> int:
    args.run_dir.mkdir(parents=True, exist_ok=True)
    mem = gpu_memory_mib()
    if mem:
        missing = [s for s in servers if served_names(s.port) is None]
        need = sum(s.gpu_memory for s in missing) * mem[1]
        if need > mem[1] - mem[0]:
            print(f"[warn] the servers to start need ~{need:.0f} MiB, the GPU has {mem[1] - mem[0]} MiB free")
    hours = args.stop_after if args.stop_after is not None else args.settings.stop_after_hours
    if hours > 0:
        arm_timer(args, hours)       # first: a start that fails halfway is covered too
    # one at a time: each one measures the free memory when it starts
    for server in servers:
        if not start_one(server, args):
            print("[!] stopped here; `status` shows what runs, `stop` stops it")
            return 1
    return 0


def stop_one(server: Server, args) -> None:
    pid = our_pid(args.run_dir, server)
    if pid is None:
        pid_file(args.run_dir, server).unlink(missing_ok=True)
        note = " (something else answers on its port)" if served_names(server.port) is not None else ""
        print(f"[--] :{server.port} not started by this script{note}")
        return
    os.killpg(pid, signal.SIGTERM)
    deadline = time.monotonic() + args.grace
    while alive(pid) and time.monotonic() < deadline:
        time.sleep(1)
    if alive(pid):
        os.killpg(pid, signal.SIGKILL)
        print(f"[OK] :{server.port} killed (pid {pid}, no exit after {args.grace:.0f} s)")
    else:
        print(f"[OK] :{server.port} stopped (pid {pid})")
    pid_file(args.run_dir, server).unlink(missing_ok=True)


def cmd_stop(servers: list[Server], args) -> int:
    for server in servers:
        stop_one(server, args)
    if not args.only:                 # everything is stopped: nothing left for the timer
        disarm_timer(args.run_dir)
    mem = gpu_memory_mib()
    if mem:
        print(f"GPU now: {mem[0]} / {mem[1]} MiB used")
    return 0


def cmd_status(servers: list[Server], args) -> int:
    for s in servers:
        pid = our_pid(args.run_dir, s)
        served = served_names(s.port)
        state = "up" if served is not None and set(s.names) <= served else ("starting" if pid else "down")
        print(f":{s.port}  {state:8}  pid {pid or '-':<8}  {', '.join(s.names)}")
        if state == "up":
            concurrency = log_line(args.run_dir, s, "Maximum concurrency")
            if concurrency:
                print(f"         {concurrency}")
    armed = timer(args.run_dir)
    if armed:
        print(f"auto-stop at {time.strftime('%H:%M', time.localtime(armed[1]))}")
    mem = gpu_memory_mib()
    if mem:
        print(f"GPU: {mem[0]} / {mem[1]} MiB used")
    return 0


def cmd_tunnel(servers: list[Server], args) -> int:
    cmd = tunnel_command(servers, args.ssh, autossh=bool(shutil.which("autossh")) and not args.plain_ssh)
    print(" ".join(cmd), flush=True)
    if args.print:
        return 0
    os.execvp(cmd[0], cmd)


def wait_for_tunnel(servers: list[Server], tunnel: subprocess.Popen, timeout: float) -> bool:
    """Every server answers through the tunnel, at the address the cluster calls."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if tunnel.poll() is not None:
            return False
        if all((served_names(s.port, host=s.bind) or set()) >= set(s.names) for s in servers):
            return True
        time.sleep(2)
    return False


def cmd_run(servers: list[Server], args) -> int:
    """On the workstation: start on the A100, tunnel, run the command; then always tunnel down and
    servers stopped (the VRAM freed), whatever the command did."""
    def remote(command: str) -> int:
        return subprocess.run(["ssh", "-o", "ServerAliveInterval=30", args.ssh,
                               remote_command(args.remote_dir, command, args.only)]).returncode

    tunnel = None
    try:
        print(f"[..] starting the servers on {args.ssh}", flush=True)
        if remote("start") != 0:
            print("[!] the servers did not all start: not running the command")
            return 1
        cmd = tunnel_command(servers, args.ssh, autossh=False)
        print(f"[..] tunnel: {' '.join(cmd)}", flush=True)
        tunnel = subprocess.Popen(cmd, stdin=subprocess.DEVNULL)
        if not wait_for_tunnel(servers, tunnel, timeout=60):
            print("[!] the servers don't answer through the tunnel (firewall on the workstation? a port taken?)")
            return 1
        print(f"[OK] tunnel up; {args.settle:.0f} s for the worker to see the models", flush=True)
        time.sleep(args.settle)
        print(f"[..] {' '.join(args.cmd)}", flush=True)
        return subprocess.run(args.cmd).returncode
    except KeyboardInterrupt:
        print("\n[!] interrupted")
        return 130
    finally:
        if tunnel is not None and tunnel.poll() is None:
            tunnel.terminate()
            tunnel.wait(timeout=10)
        print(f"[..] stopping the servers on {args.ssh}", flush=True)
        if remote("stop") != 0:
            print("[!] stop failed: run it on the A100 (`stop`), or its auto-stop timer will")


COMMANDS = {"plan": cmd_plan, "download": cmd_download, "start": cmd_start, "stop": cmd_stop,
            "status": cmd_status, "tunnel": cmd_tunnel, "run": cmd_run}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--values", type=Path, default=DEFAULT_VALUES)
    parser.add_argument("--only", nargs="+", metavar="MODEL_ID", help="only the servers of these models")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR, help="pid files and logs")
    parser.add_argument("--vllm", default=default_vllm_bin(), help="the vllm executable")
    parser.add_argument("--timeout", type=float, default=900, help="start: seconds for one server to come up")
    parser.add_argument("--grace", type=float, default=60, help="stop: seconds before SIGKILL")
    parser.add_argument("--ssh", help="tunnel: the A100's SSH host (an alias from ~/.ssh/config)")
    parser.add_argument("--plain-ssh", action="store_true", help="tunnel: ssh instead of autossh")
    parser.add_argument("--print", action="store_true", help="tunnel: only print the command")
    parser.add_argument("--stop-after", type=float, metavar="HOURS",
                        help="start: auto-stop after this long (default: a100.stopAfterHours; 0 = never)")
    parser.add_argument("--remote-dir", default="/data/$USER/moe-eval",
                        help="run: the A100's dir with env.sh, .venv-vllm and the MoE-Router clone ($USER expands there)")
    parser.add_argument("--settle", type=float, default=30,
                        help="run: seconds between the tunnel and the command (the worker re-checks its models every 15 s)")
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[argv.index("--") + 1:] if "--" in argv else []      # run: the command after --
    args = parser.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    args.cmd = cmd
    if args.command in ("tunnel", "run") and not args.ssh:
        parser.error(f"{args.command} needs --ssh <host>")
    if args.command == "run" and not args.cmd:
        parser.error("run needs a command after --, e.g. -- bash scripts/load_test/scenarios.sh")
    try:
        args.settings = load_settings(args.values)
        servers = select(load_servers(args.values), args.only)
    except (OSError, ValueError) as e:
        parser.exit(2, f"[!] {e}\n")
    return COMMANDS[args.command](servers, args)


if __name__ == "__main__":
    sys.exit(main())
