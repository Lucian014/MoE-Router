# moe_router

The portable router: one OpenAI-compatible service in front of the company's model servers. A client
sends `model: "auto"`, the router classifies the request (domain + complexity) and forwards it to the
model the registry gives for that category and tier. Replaces the queue-based version (gateway +
RabbitMQ + router + worker, tag `licenta-v1`).

| stage | what | state |
|---|---|---|
| 1 | YAML registry (several categories per model, defaults, hot reload), model checks, `/v1/models`, `/v1/route` | done |
| 2 | proxy: `/v1/chat/completions` with `model: "auto"` (+ streaming), per-model concurrency, fallback | done |
| 3 | API keys per user, `/v1/conversations` with memory (Postgres + pgvector), indexer | |
| 4 | one image, Helm chart for OpenShift, docker-compose quickstart | |

## Run

```bash
cd src
python -m moe_router registry check moe_router/registry.example.yaml            # validate + routing table
python -m moe_router registry check moe_router/registry.example.yaml --probe    # + ask every model's server
python -m moe_router serve --registry moe_router/registry.example.yaml --port 8080
```

```bash
curl localhost:8080/v1/chat/completions -H 'content-type: application/json' \
     -d '{"model": "auto", "messages": [{"role": "user", "content": "Scrie o funcție Python care inversează o listă"}]}'
# the model's answer, with the decision in the headers:
#   x-moe-router-model: qwen2.5-coder:3b   x-moe-router-reason: match
#   x-moe-router-category: coding          x-moe-router-complexity: low
curl localhost:8080/v1/route -d '{"prompt": "..."}' -H 'content-type: application/json'   # the decision only
curl localhost:8080/v1/models                                                             # the models + their state
```

Any OpenAI client works: `OpenAI(base_url="http://moe-router:8080/v1", api_key="-")`, `model="auto"`.

## The proxy

- `model: "auto"`: routed; when the chosen model can't answer (unreachable, 5xx, timeout, no free
  slot), `default_model` gets the request (`x-moe-router-reason: fallback:<why>`)
- `model: "<name>"` (one of `/v1/models`): that model, no classification, no fallback
- the body goes as it came, with `model` = the name at the server and `max_tokens` = the model's
  `max_output_tokens` when the client sets no limit; the answer (JSON or SSE stream) comes back as
  the server gave it. A 4xx from the server is returned as it is
- per model at most `max_concurrency` requests at once (per replica); a request waits up to
  `MOE_ROUTER_QUEUE_TIMEOUT_SECONDS` for a slot, then 429 (or the fallback)
- a server found unreachable is skipped until the next check finds it up
- errors in OpenAI's format: `{"error": {"message", "type", "code"}}`
- stateless: the client sends the whole conversation (memory: stage 3)

## The registry

One YAML file: `defaults`, `default_model`, `models`. The format, with comments: `registry.example.yaml`.
Adding a model = a `name`, a `url` (OpenAI-compatible, `.../v1`) and its `categories`; the rest has a
default or comes from the server (`GET {url}/models`: the served name when the server serves one
model, `max_model_len` from vLLM as the context window).

- per category and tier at most one enabled model; a model with no `tier` serves both
- selection: the model of the category and tier -> another model of the category -> `default_model`;
  models whose server doesn't answer are skipped (`fallback:unavailable`)
- the file is re-read every `MOE_ROUTER_RELOAD_SECONDS`; an invalid edit is logged, shown in
  `/ready` (`registry_error`) and the previous version kept. Invalid at start-up: the router doesn't start
- API keys for the model servers: `api_key_env` names an env var (from a Secret), never the key itself

Settings: `settings.py` (`MOE_ROUTER_*`); the classifiers keep theirs (`shared/config.py`).

| file | |
|---|---|
| `registry.py` | parsing, validation, selection |
| `health.py` | the model checks (`GET /models`) |
| `proxy.py` | forwarding to a model's server: slots, timeouts, streaming |
| `app.py` | the HTTP API, routing, fallback; registry reload and checks in the background |
| `cli.py` | `serve`, `registry check` |

The classifiers are still imported from `src/router/` (`classifier.py`, `*_schema.py`); they move here
when the old router is removed.
