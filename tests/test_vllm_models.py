"""scripts/a100/vllm_models.py: the servers read from the values file, the commands built from
them, and start / status / stop against a fake `vllm` (a small HTTP server answering /v1/models)."""
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "a100"))
import vllm_models  # noqa: E402

from shared.config import DEFAULT_CONTEXT_WINDOW  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def model(model_id, port, **extra):
    return {"model_id": model_id, "engine": "vllm", "category": "coding", "complexity_tier": "high",
            "inference_host": f"http://10.0.0.1:{port}", "hf_repo": f"org/{model_id}", "gpu_memory": 0.1, **extra}


def values(tmp_path, models):
    path = tmp_path / "values.yaml"
    path.write_text(yaml.safe_dump({"catalog": {"models": models}}))
    return path


def test_the_repo_values_file_is_valid():
    servers = vllm_models.load_servers(ROOT / "values" / "values-a100.yaml")
    assert servers and all(s.bind == "192.168.56.1" for s in servers)
    assert sum(s.gpu_memory for s in servers) < 1


def test_enabled_vllm_models_only_sorted_by_port(tmp_path):
    servers = vllm_models.load_servers(values(tmp_path, [
        model("b", 9002), model("a", 9001, context_window=8192),
        model("off", 9003, enabled=False),
        {"model_id": "ollama-one", "engine": "ollama", "category": "math", "complexity_tier": "low"},
    ]))
    assert [(s.port, s.names, s.max_model_len) for s in servers] == [
        (9001, ("a",), 8192), (9002, ("b",), DEFAULT_CONTEXT_WINDOW)]


def test_models_on_one_port_share_a_server(tmp_path):
    [server] = vllm_models.load_servers(values(tmp_path, [
        model("x", 9001, hf_repo="org/same", context_window=4096),
        model("x-alias", 9001, hf_repo="org/same", context_window=8192)]))
    assert server.names == ("x", "x-alias") and server.max_model_len == 8192


@pytest.mark.parametrize("models, error", [
    ([model("x", 9001, hf_repo="org/a"), model("y", 9001, hf_repo="org/b")], "same hf_repo"),
    ([model("x", 9001, gpu_memory=None)], "needs gpu_memory"),
    ([model("x", 9001, hf_repo="")], "needs hf_repo"),
    ([model("x", 9001, gpu_memory=1.5)], "0 < it < 1"),
    ([model("x", 9001, inference_host="http://10.0.0.1")], "host and a port"),
    ([model("x", 9001, gpu_memory=0.6), model("y", 9002, gpu_memory=0.5)], "disable a model"),
])
def test_invalid_values_are_refused(tmp_path, models, error):
    with pytest.raises(ValueError, match=error):
        vllm_models.load_servers(values(tmp_path, models))


def test_only_selects_the_servers_of_those_models(tmp_path):
    servers = vllm_models.load_servers(values(tmp_path, [model("a", 9001), model("b", 9002)]))
    assert [s.port for s in vllm_models.select(servers, ["b"])] == [9002]
    assert vllm_models.select(servers, None) == servers
    with pytest.raises(ValueError, match="not an enabled vLLM model"):
        vllm_models.select(servers, ["nope"])


def test_serve_command_binds_localhost_and_names_the_catalog_ids():
    server = vllm_models.Server(port=8101, bind="192.168.56.1", hf_repo="google/gemma-3-4b-it",
                                names=("gemma3:4b", "gemma3:4b-it-qat"), gpu_memory=0.16, max_model_len=4096,
                                vllm_args=("--enforce-eager",))
    assert vllm_models.serve_command(server, "vllm") == [
        "vllm", "serve", "google/gemma-3-4b-it", "--served-model-name", "gemma3:4b", "gemma3:4b-it-qat",
        "--host", "127.0.0.1", "--port", "8101", "--gpu-memory-utilization", "0.16", "--max-model-len", "4096",
        "--enforce-eager"]


def test_tunnel_forwards_every_port_to_the_address_the_cluster_calls(tmp_path):
    servers = vllm_models.load_servers(values(tmp_path, [model("a", 9001), model("b", 9002)]))
    cmd = vllm_models.tunnel_command(servers, "a100", autossh=True)
    assert cmd[:3] == ["autossh", "-M", "0"] and cmd[-1] == "a100"
    assert [cmd[i + 1] for i, a in enumerate(cmd) if a == "-L"] == [
        "10.0.0.1:9001:127.0.0.1:9001", "10.0.0.1:9002:127.0.0.1:9002"]
    assert vllm_models.tunnel_command(servers, "a100", autossh=False)[0] == "ssh"


# ------------------------------------------------------------------ start / status / stop

FAKE_VLLM = textwrap.dedent("""\
    import json, sys, time
    from http.server import BaseHTTPRequestHandler, HTTPServer
    args = sys.argv[1:]
    if "--fail" in args:
        print("CUDA out of memory (fake)", flush=True)
        sys.exit(3)
    port = int(args[args.index("--port") + 1])
    i = args.index("--served-model-name") + 1
    names = []
    while i < len(args) and not args[i].startswith("--"):
        names.append(args[i]); i += 1
    time.sleep(0.5)
    print("Maximum concurrency for 4096 tokens per request: 12.34x", flush=True)

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"data": [{"id": n} for n in names]}).encode()
            self.send_response(200); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a):
            pass
    HTTPServer(("127.0.0.1", port), H).serve_forever()
""")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def fake(tmp_path, monkeypatch):
    script = tmp_path / "fake_vllm.py"
    script.write_text(FAKE_VLLM)
    exe = tmp_path / "vllm"
    exe.write_text(f"#!/bin/sh\nexec {sys.executable} {script} \"$@\"\n")
    exe.chmod(0o755)
    monkeypatch.setattr(vllm_models, "gpu_memory_mib", lambda: None)
    real_sleep = vllm_models.time.sleep
    monkeypatch.setattr(vllm_models.time, "sleep", lambda s: real_sleep(min(s, 0.1)))
    return exe


def run(tmp_path, exe, command, *extra, models):
    path = values(tmp_path, models)
    return vllm_models.main([command, "--values", str(path), "--run-dir", str(tmp_path / "run"),
                             "--vllm", str(exe), "--timeout", "20", "--grace", "5", *extra])


def test_start_status_stop(tmp_path, fake, capsys):
    port = free_port()
    models = [model("m:1b", port, hf_repo="org/m"), model("m:alias", port, hf_repo="org/m")]
    try:
        assert run(tmp_path, fake, "start", models=models) == 0
        assert vllm_models.served_names(port) == {"m:1b", "m:alias"}
        out = capsys.readouterr().out
        assert "up in" in out and "Maximum concurrency for 4096 tokens" in out

        assert run(tmp_path, fake, "start", models=models) == 0          # idempotent
        assert "already serves" in capsys.readouterr().out

        run(tmp_path, fake, "status", models=models)
        assert f":{port}  up" in capsys.readouterr().out
    finally:
        run(tmp_path, fake, "stop", models=models)
    assert "stopped" in capsys.readouterr().out
    assert vllm_models.served_names(port, timeout=1) is None
    assert not (tmp_path / "run" / f"vllm-{port}.pid").exists()


def test_a_server_that_dies_stops_the_start_and_shows_its_log(tmp_path, fake, capsys):
    port, later = sorted([free_port(), free_port()])                    # started in port order
    models = [model("bad", port, vllm_args=["--fail"]), model("never", later)]
    assert run(tmp_path, fake, "start", models=models) == 1
    out = capsys.readouterr().out
    assert "exited with 3" in out and "CUDA out of memory (fake)" in out
    assert f":{later}" not in out                                         # the next one is not started
    assert not (tmp_path / "run" / f"vllm-{port}.pid").exists()


def test_a_port_taken_by_something_else_is_left_alone(tmp_path, fake, capsys):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        assert run(tmp_path, fake, "start", models=[model("m", port)]) == 1
        assert "taken by something else" in capsys.readouterr().out
        run(tmp_path, fake, "stop", models=[model("m", port)])
        assert "not started by this script" in capsys.readouterr().out


# ------------------------------------------------------------------ GPU limit / auto-stop / run

def test_the_gpu_limit_of_the_values_file_is_enforced(tmp_path):
    models = [model("a", 9001, gpu_memory=0.3), model("b", 9002, gpu_memory=0.25)]
    path = tmp_path / "values.yaml"
    path.write_text(yaml.safe_dump({"a100": {"gpuLimit": 0.5}, "catalog": {"models": models}}))
    with pytest.raises(ValueError, match="more than a100.gpuLimit 0.5"):
        vllm_models.load_servers(path)
    path.write_text(yaml.safe_dump({"a100": {"gpuLimit": 0.55}, "catalog": {"models": models}}))
    assert len(vllm_models.load_servers(path)) == 2                      # 0.3 + 0.25 is not > 0.55


def test_the_repo_values_file_stays_within_its_gpu_limit():
    path = ROOT / "values" / "values-a100.yaml"
    settings = vllm_models.load_settings(path)
    assert settings.stop_after_hours > 0
    assert sum(s.gpu_memory for s in vllm_models.load_servers(path)) <= settings.gpu_limit + 1e-9


@pytest.mark.parametrize("section, error", [({"gpuLimit": 0}, "gpuLimit"), ({"gpuLimit": 1.5}, "gpuLimit"),
                                            ({"stopAfterHours": -1}, "stopAfterHours")])
def test_invalid_settings_are_refused(tmp_path, section, error):
    path = tmp_path / "values.yaml"
    path.write_text(yaml.safe_dump({"a100": section}))
    with pytest.raises(ValueError, match=error):
        vllm_models.load_settings(path)


def test_remote_command_expands_user_on_the_a100_and_quotes_the_models():
    cmd = vllm_models.remote_command("/data/$USER/moe-eval", "start", ["qwen2.5:3b", "a b"])
    assert cmd.startswith('cd "/data/$USER/moe-eval" && . ./env.sh && cd MoE-Router && ')
    assert cmd.endswith("vllm_models.py start --only qwen2.5:3b 'a b'")
    assert vllm_models.remote_command("/x", "stop", None).endswith("vllm_models.py stop")


def wait_until(check, seconds=20.0):
    import time
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.2)
    return False


def test_the_auto_stop_timer_stops_every_server(tmp_path, fake, capsys):
    port = free_port()
    models = [model("m", port)]
    try:
        assert run(tmp_path, fake, "start", "--stop-after", str(2 / 3600), models=models) == 0   # 2 s
        assert "stops by itself at" in capsys.readouterr().out
        assert wait_until(lambda: vllm_models.served_names(port, timeout=1) is None)
        assert wait_until(lambda: vllm_models.timer(tmp_path / "run") is None)
        assert "stopped" in (tmp_path / "run" / "autostop.log").read_text()
    finally:
        run(tmp_path, fake, "stop", models=models)


def test_stop_disarms_the_timer(tmp_path, fake, capsys):
    port = free_port()
    models = [model("m", port)]
    try:
        assert run(tmp_path, fake, "start", "--stop-after", "1", models=models) == 0
        armed = vllm_models.timer(tmp_path / "run")
        assert armed is not None
        run(tmp_path, fake, "status", models=models)
        assert "auto-stop at" in capsys.readouterr().out
    finally:
        run(tmp_path, fake, "stop", models=models)
    assert vllm_models.timer(tmp_path / "run") is None
    assert wait_until(lambda: not vllm_models.alive(armed[0]))


class FakeRemote:
    """subprocess for cmd_run: ssh start / stop and the command return the given codes."""

    def __init__(self, monkeypatch, start=0, command=0):
        self.calls, self.codes = [], {"start": start, "command": command}
        monkeypatch.setattr(vllm_models.subprocess, "run", self.run)
        monkeypatch.setattr(vllm_models.subprocess, "Popen", lambda *a, **k: self.Tunnel())
        monkeypatch.setattr(vllm_models, "wait_for_tunnel", lambda *a, **k: True)

    class Tunnel:
        terminated = False

        def poll(self):
            return None if not self.terminated else 0

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

    def run(self, cmd, **kwargs):
        what = cmd[-1].rsplit(" ", 1)[-1] if cmd[0] == "ssh" else "command"
        self.calls.append(what)
        code = self.codes.get(what, 0)
        if isinstance(code, type) and issubclass(code, BaseException):
            raise code()
        return subprocess.CompletedProcess(cmd, code)


def run_cmd(tmp_path):
    path = values(tmp_path, [model("m", 9001)])
    return vllm_models.main(["run", "--values", str(path), "--ssh", "a100", "--settle", "0", "--", "true"])


@pytest.mark.parametrize("start, command, expected_calls, code", [
    (0, 0, ["start", "command", "stop"], 0),
    (0, 3, ["start", "command", "stop"], 3),            # the tests failed: the GPU is freed anyway
    (1, 0, ["start", "stop"], 1),                       # a server didn't start: no tests, the rest stopped
    (0, KeyboardInterrupt, ["start", "command", "stop"], 130),
])
def test_run_always_stops_the_servers(tmp_path, monkeypatch, start, command, expected_calls, code):
    remote = FakeRemote(monkeypatch, start=start, command=command)
    assert run_cmd(tmp_path) == code
    assert remote.calls == expected_calls
