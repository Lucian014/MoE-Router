# a100

Generation on the shared A100: one `vllm serve` per catalog model, run as your own processes on
`127.0.0.1` (no root, nothing installed globally), reached from the cluster through one SSH tunnel
from the workstation (the A100 is 172.30.6.116, over the VPN).

```
cluster worker ──> 192.168.56.1:810x (workstation) ══ ssh -L, over the VPN ══> A100 127.0.0.1:810x  vllm serve
```

Everything comes from `values/values-a100.yaml`: the chart seeds the catalog from it
(`engine: vllm`, `inference_host`), and `vllm_models.py` reads the same file to start the servers
(`hf_repo`, `gpu_memory`, the port of `inference_host`, `context_window` → `--max-model-len`) and to
build the tunnel. To add or move a model, edit only that file. Its `a100:` section:

- `gpuLimit` (0.5): the enabled servers' `gpu_memory` must add up to at most this; 4 models now.
- `stopAfterHours` (3): `start` arms a timer on the A100 that stops every server after this long,
  if nobody did (a dropped VPN, a forgotten `stop`). `stop` disarms it.

## 1. On the A100, once

```bash
cd /data/$USER/moe-eval && source env.sh && cd MoE-Router && git pull   # this code: commit + push first
PY=../.venv-vllm/bin/python
../.venv-vllm/bin/vllm --version    # recent enough for Gemma 3 / Phi-4-mini
nvidia-smi                          # free memory: gpuLimit must fit next to the other users
$PY scripts/a100/vllm_models.py plan        # ports, GPU share, context; nothing started
$PY scripts/a100/vllm_models.py download    # weights into HF_HOME (on /data, from env.sh)
```

- No Hugging Face token needed: every `hf_repo` is ungated (Gemma and Llama from the `unsloth/`
  copies). A gated repo (`google/`, `meta-llama/`) would need its license accepted and `HF_TOKEN`.
- The eval server (Qwen2.5-32B on :8100, 0.50 of the GPU) is not needed any more (judging runs on
  GLM): stop it while the catalog runs.

## 2. Tests, from the workstation (VPN up)

The cluster on the A100 catalog, once (until you go back to CPU with `skaffold run`):

```bash
skaffold run -p a100        # values-virtualbox.yaml + values-a100.yaml
```

Then everything in one command: start the servers on the A100, open the tunnel, run the load test
scenarios, and at the end **always** (the tests failed, Ctrl-C) close the tunnel and stop the
servers, so the VRAM is freed:

```bash
python scripts/a100/vllm_models.py run --ssh <user>@172.30.6.116 -- bash scripts/load_test/scenarios.sh
```

- `scenarios.sh`: scenario 1 (one model), scenario 2 (mixed), the 409 check; `USERS="1 2 4"` /
  `REQUESTS=` override the defaults (`1 2 4 8 16`, 3). Reports in `scripts/load_test/results/`.
- `--remote-dir` (default `/data/$USER/moe-eval`, `$USER` expanded on the A100); `--only <model_id>`
  for fewer servers; `--settle` (30 s) between the tunnel and the tests, for the worker to see the models.
- If the workstation can't stop them (VPN dropped), the A100's timer does after `stopAfterHours`.
- The tunnel listens on `192.168.56.1`: a firewall on the workstation (ufw) may block the VMs
  (`sudo ufw allow in on vboxnet0 to any port 8101:8110 proto tcp`).

## 3. By hand

On the A100:

```bash
$PY scripts/a100/vllm_models.py start --only qwen2.5:3b     # one model, to check the whole path
$PY scripts/a100/vllm_models.py start                       # the rest, one by one
$PY scripts/a100/vllm_models.py status                      # up / down, KV-cache concurrency, auto-stop, GPU memory
curl -s 127.0.0.1:8105/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model": "qwen2.5:3b", "messages": [{"role": "user", "content": "hi"}]}'
$PY scripts/a100/vllm_models.py stop                        # frees the VRAM, shows the GPU memory after
```

On the workstation, the tunnel (one `autossh`, plain `ssh` without it; `--print` only prints it):

```bash
python scripts/a100/vllm_models.py tunnel --ssh <user>@172.30.6.116
curl -s 192.168.56.1:8105/v1/models      # from a node, e.g. k8s-compute
```

- The servers start one at a time (each measures the free GPU memory when it starts) and run in
  their own session: they survive logging out, no tmux needed. Logs and pid files:
  `scripts/a100/run/vllm-<port>.log`, `autostop.log` (git-ignored).
- A server that fails stops `start` and prints the end of its log. Typical: not enough free
  memory (lower its `gpu_memory`, or another user took the GPU).
- `status` shows vLLM's "Maximum concurrency for N tokens per request": how many full-context
  requests it batches with its `gpu_memory`. Real prompts are shorter, so more fit; below
  `worker.prefetch` (16) the rest wait in vLLM.
- `stop` touches only the servers it started (else `pkill -u $USER -f "vllm serve"`).

## 4. The cluster

The setup Job seeds the vLLM catalog (the VirtualBox routing, text-rewrite on the default model
while llama3.2:3b is disabled), the worker takes 16 requests per model at once (`worker.prefetch`),
Ollama keeps only bge-m3 for the memory service. The worker checks each model's server
(`/v1/models` must list its `model_id`) every 15 s: while the servers are stopped, those models
are unavailable. Back to CPU: `skaffold run` (re-seeds the Ollama catalog).

Second measurement: `context_window: 8192` in `values-a100.yaml`, `skaffold run -p a100`, `run` again
(the servers restart with the new `--max-model-len`).
