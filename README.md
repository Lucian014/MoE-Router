# MoE-Router

An OpenAI-compatible router in front of a set of specialised models. A client sends
`model: "auto"`; two classifiers (domain + complexity) read the request and a YAML registry gives the
model for that category and tier. The models run on their own servers (vLLM, TGI, Ollama, ...); the
router only calls them. Target: OpenShift, one image, per-user API keys and conversation memory.

```
client --/v1/chat/completions--> moe-router --(classify, pick)--> model server (OpenAI API)
           model: "auto"            |  registry.yaml (ConfigMap, hot reload)
                                    |  checks every server: GET /models
```

The queue-based version this grew from (gateway + RabbitMQ + router + worker, Helm chart, UI) is the
thesis version: tag `licenta-v1`.

| folder | what it is |
|---|---|
| `src/moe_router/` | the router: registry, model checks, proxy, HTTP API, CLI; stages and usage in its README |
| `src/router/` | the classifiers (Laya: domain, complexity) and the conversation routing rules |
| `src/shared/` | settings of the classifiers / memory, the memory library (`shared/memory/`) |
| `src/memory/` | indexing stored turns into chunks (conversations, stage 3) |
| `src/database/` | Postgres + pgvector tables for the conversations, Alembic migrations |
| `research/` | classifier training, RAG and classifier evaluation; never in an image |
| `tests/` | pytest; the Postgres ones skip without one |
| `docs/rag-planv2.md` | the design of the conversation memory |

```bash
cd src && python -m moe_router registry check moe_router/registry.example.yaml --probe
cd src && python -m moe_router serve --registry moe_router/registry.example.yaml
pytest && ruff check src tests research
```
