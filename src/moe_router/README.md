# moe_router

The portable router: one OpenAI-compatible service in front of the company's model servers. A client
sends `model: "auto"`, the router classifies the request (domain + complexity) and forwards it to the
model the registry gives for that category and tier. Replaces the queue-based version (gateway +
RabbitMQ + router + worker, tag `licenta-v1`).

| stage | what | state |
|---|---|---|
| 1 | YAML registry (several categories per model, defaults, hot reload), model checks, `/v1/models`, `/v1/route` | done |
| 2 | proxy: `/v1/chat/completions` with `model: "auto"` (+ streaming), per-model concurrency, fallback | done |
| 3 | API keys per user, `/v1/conversations` with memory (Postgres + pgvector), indexer | done |
| 4 | one image (`Dockerfile`), Helm chart for OpenShift (`charts/moe-router`), `compose.yaml`, CI builds and installs it | done |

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

Any OpenAI client works: `OpenAI(base_url="http://moe-router:8080/v1", api_key="<key>")`, `model="auto"`.

With keys and memory (Postgres with pgvector + an OpenAI-compatible embedding server, here Ollama):

```bash
export POSTGRES_HOST=localhost POSTGRES_USER=... POSTGRES_PASSWORD=... POSTGRES_DB=moe_router
export EMBEDDING_URL=http://localhost:11434/v1 EMBEDDING_MODEL=bge-m3
export MOE_ROUTER_AUTH=keys MOE_ROUTER_MEMORY=true
python -m moe_router db upgrade                   # the schema (once, and after every upgrade)
python -m moe_router keys create ana --name laptop   # prints the key, once
python -m moe_router serve --registry moe_router/registry.example.yaml
```

```bash
K="authorization: Bearer mr-..."
curl localhost:8080/v1/conversations -H "$K" -X POST                       # {"id": "<cid>", ...}
curl localhost:8080/v1/conversations/<cid>/messages -H "$K" -H 'content-type: application/json' \
     -d '{"content": "Scrie o funcție Python care verifică dacă un număr e prim"}'
curl localhost:8080/v1/conversations/<cid>/messages -H "$K" -H 'content-type: application/json' \
     -d '{"content": "acum fă-o recursivă", "stream": true}'                # knows the first turn
# x-moe-router-turn: 2   x-moe-router-routing: short-prompt (kept the conversation's category)
```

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
- stateless: the client sends the whole conversation (for a remembered one: `/v1/conversations`)
- with keys (`MOE_ROUTER_AUTH=keys` or `trusted`), the key's user is in the log line of each request

## API keys

Every `/v1` request sends `Authorization: Bearer <key>` (an OpenAI client's `api_key`); `/health`
and `/ready` need none. A key identifies its user. Two modes:

| `MOE_ROUTER_AUTH` | who issues and checks the keys | users |
|---|---|---|
| `keys` | the router: `keys create` prints a key (`mr-...`) once; an unknown key is 401 | made by `keys create`; one may have several keys (laptop, CI) |
| `trusted` | a gateway in front of the router (OpenShift): an invalid key never reaches the router, so any key that arrives is accepted | made by a key's first request: `key-<first 16 hex digits of its SHA-256>`; one key = one user |

Either way only the key's SHA-256 is stored. With `trusted`:
- the router must only be reachable through the gateway (a NetworkPolicy allowing only the
  gateway's pods), else anyone reaching it directly can make up keys, and the gateway must pass
  the `Authorization` header on unchanged;
- a new key (rotation) is a new user: the conversations stay with the old key;
- `keys list` shows `sha256:<8 hex digits>` as the prefix (of the hash: the key itself never is);
  `keys revoke <the key>` still refuses a key, `users delete key-...` forgets a user.

```bash
python -m moe_router keys create ana [--name laptop]   # makes the user ana if she doesn't exist
python -m moe_router keys list [--user ana] [--all]    # prefix, user, label, created, last used, revoked
python -m moe_router keys revoke mr-AQ3bzFol            # by prefix, id or the whole key
python -m moe_router users list                         # keys and conversations per user
python -m moe_router users delete ana                   # with her keys and conversations
```

A valid key is cached for `MOE_ROUTER_KEY_CACHE_SECONDS` (60): a revoked key works at most that much
longer. 401 = no key or an invalid / revoked one; 503 = the database can't be asked.

## Conversations (memory)

`MOE_ROUTER_MEMORY=true` (needs keys or trusted): the router remembers conversations, the client sends only the
new message. Design of the memory: `docs/rag-planv2.md`.

| | |
|---|---|
| `POST /v1/conversations` | `{"title"?}` -> `{"id", "title", "created_at", "last_activity_at"}` |
| `GET /v1/conversations?limit=20&after=<id>` | the user's, most recently active first; `has_more`, `last_id` for the next page |
| `GET /v1/conversations/{id}?limit=50` | + its last turns (`turn`, `user`, `assistant`, `model`, `created_at`) |
| `DELETE /v1/conversations/{id}` | with its turns and memory |
| `POST /v1/conversations/{id}/messages` | `{"content", "model"?, "stream"?, + any chat-completions parameter}` -> the answer as `/v1/chat/completions` gives it |

A message:
1. the conversation is claimed: one message at a time (another one meanwhile: 409 `conversation_busy`)
2. routing: `model: "auto"` classifies the message, except that a short follow-up ("și recursiv?")
   or one the domain classifier is unsure of keeps the conversation's category
   (`SHORT_PROMPT_MAX_WORDS`, `DOMAIN_MIN_CONFIDENCE`, `DOMAIN_MIN_MARGIN`); a model by name skips it
3. at the same time, retrieval over the conversation's indexed turns: dense (the embedding model)
   + BM25, fused, deduplicated (`RAG_*`, default `RAG_VARIANT=V2`)
4. the context, in the chosen model's budget (`context_window` - the answer's reserve): the last
   turns whole, then excerpts of older ones; if the model fails and `default_model` answers, the
   context is rebuilt for its budget. A message too long for every model: 400 `context_length_exceeded`
5. the turn is stored, with an index job, before the answer ends (a stream's `data: [DONE]` waits
   for it), so the next message always has it. A 4xx from the model, or a stream cut midway,
   stores nothing

Headers, besides the proxy's: `x-moe-router-conversation`, `x-moe-router-turn`,
`x-moe-router-routing` (`first-turn` | `classified` | `short-prompt` | `ambiguous-domain`).

A conversation is its user's: someone else's id gets the same 404 as a missing one. Memory is per
conversation: retrieval never reads another conversation, not even the same user's.

**Indexing**: each stored turn is split into chunks, embedded (`EMBEDDING_URL`, OpenAI-compatible
`/embeddings`, 1024 dimensions: bge-m3) and stored for retrieval. The queue is a Postgres table
(`index_jobs`), so there is no broker: by default the indexer runs inside `serve`
(`MOE_ROUTER_INDEXER=true`); with `false`, run `python -m moe_router index` as its own Deployment,
any number of replicas. A failed turn is retried (10 s, 20 s, 40 s, ...) up to `MEMORY_MAX_ATTEMPTS`.

```bash
python -m moe_router index --status            # due / in progress / failed, with the errors
python -m moe_router index --reindex           # queue every turn not indexed with the current rules or model
python -m moe_router index --reindex --force   # rebuild every turn, here and now
```

Without the embedding model, conversations still work from the recent turns (logged as a retrieval
failure); the turns are indexed once it is back.

## Deploy

One image for every process (`Dockerfile`: `serve`, `index`, `db upgrade`, `keys`, the checkpoint
download). Kubernetes / OpenShift: `charts/moe-router/README.md`. One machine, with Postgres and
the machine's Ollama:

```bash
docker compose up --build          # compose.yaml; the models: compose/registry.yaml
```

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
- API keys for the model servers: `api_key_env` names an env var (from a Secret), never the key itself;
  or `api_key_file`, a file re-read when it changes (a pod's ServiceAccount token). `headers`: extra
  headers for the servers. A server with an internal CA: `EXTRA_CA_FILE` (added to the default CAs)

Settings: `settings.py` (`MOE_ROUTER_*`); the classifiers, Postgres, the embedding model and the
memory's knobs keep theirs (`shared/config.py`: `POSTGRES_*`, `EMBEDDING_*`, `RAG_*`, ...).

| file | |
|---|---|
| `registry.py` | parsing, validation, selection |
| `health.py` | the model checks (`GET /models`) |
| `proxy.py` | forwarding to a model's server: slots, timeouts, streaming |
| `app.py` | the HTTP API, routing, fallback; registry reload and checks in the background |
| `auth.py` | API keys: format, hash, the cached lookup |
| `conversations.py` | `/v1/conversations`: claim, routing on the conversation, retrieval, context, storing the turn |
| `indexing.py` | the indexer: `index_turn` (one stored turn -> chunks, idempotent) and the `index_jobs` queue around it; `--reindex` |
| `errors.py` | errors in OpenAI's format |
| `cli.py` | `serve`, `registry check`, `db`, `keys`, `users`, `index` |

The classifiers are still imported from `src/router/` (`classifier.py`, `*_schema.py`); they move here
when the old router is removed.
