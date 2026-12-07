# load_test

N simultaneous users through the gateway (`load_test.py`, details in its docstring). Run each
scenario before and after a change (prefetch, `OLLAMA_NUM_PARALLEL`, replicas) and compare the
`report.md` files in `results/<timestamp>/`.

On CPU, Ollama (0.32.15, 0.40.15) leaves the old `llama-server` running when it swaps a model,
so a run over many models used to end in OOMKilled (`ollama ps`: 3 models; the pod: 10 processes,
~20 GB). The VirtualBox cluster therefore keeps every enabled model loaded
(`ollama.residentModels`): the catalog in `values/values-virtualbox.yaml` is sized to Ollama's
20Gi, and helm refuses one that doesn't fit. No model is ever loaded during a run.

## Scenario 1: one model (`prompts-summarization.txt`)

Every prompt goes to `qwen2.5:3b` (the only `summarization` model), which stays loaded. Measures
what the router costs (the *wait* column: queues, classifiers, RAG) and what parallelism brings,
without model reloads.

```bash
python scripts/load_test/load_test.py --prompts scripts/load_test/prompts-summarization.txt \
    --warmup 1 --users 1 2 4 --requests 3 --fresh
```

`--fresh` = a new conversation for every request: every request has the same cost (no history
growing, no RAG). Without it each user continues its own conversation, the more realistic case.
The report's "Models that answered" line must show only `qwen2.5:3b`.

## Scenario 2: mixed domains (`prompts.txt`, the default)

The prompts reach different models (coding, math, ...), all of them already loaded. Measures the
router over several models at once: requests for different models run in parallel (one channel
per model in the worker), requests for the same model wait for each other.

```bash
python scripts/load_test/load_test.py --warmup 3 --users 1 2 4 --requests 3 --fresh
```

## 409 check

```bash
python scripts/load_test/load_test.py --users 4 --requests 1 --same-conversation
```

Expect one 200 and three 409s: one request at a time per conversation.
