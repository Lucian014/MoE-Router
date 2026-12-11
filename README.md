# MoE-Router

An OpenAI-compatible router in front of a set of specialised models. A client sends
`model: "auto"`; two classifiers (domain + complexity) read the request and a YAML registry gives the
model for that category and tier. The models run on their own servers (vLLM, TGI, Ollama, ...); the
router only calls them. Per-user API keys; conversations the router remembers (Postgres + pgvector).
Target: OpenShift, one image (`Dockerfile`, Helm chart `charts/moe-router`).

```
client --/v1/chat/completions--> moe-router --(classify, pick)--> model server (OpenAI API)
       --/v1/conversations/...-->    |  registry.yaml (ConfigMap, hot reload)
         Bearer <user's key>         |  checks every server: GET /models
                                     |  Postgres: keys, conversations, memory  <-- indexer --> embedding server
```

The queue-based version this grew from (gateway + RabbitMQ + router + worker, Helm chart, UI) is the
thesis version: tag `licenta-v1`.

| folder | what it is |
|---|---|
| `src/moe_router/` | the router: registry, model checks, proxy, HTTP API, CLI; stages and usage in its README |
| `charts/moe-router/` | the Helm chart (OpenShift / Kubernetes): install, models, users, classifiers |
| `compose.yaml`, `compose/` | the router + Postgres on one machine, with its Ollama |
| `src/router/` | the classifiers (Laya: domain, complexity) and the conversation routing rules |
| `src/shared/` | settings of the classifiers / memory, the memory library (`shared/memory/`) |
| `src/database/` | Postgres + pgvector: users, keys, conversations, memory, the index queue; Alembic |
| `research/` | classifier training, RAG and classifier evaluation; never in an image |
| `tests/` | pytest; the Postgres ones skip without one |
| `docs/architecture.drawio`, `.md` | the module diagram (draw.io); one conversation message, the pods |
| `docs/rag-planv2.md` | the design of the conversation memory |
| `docs/roadmap.md` | what comes next: gateway, monitoring, the classifier training harness |

```bash
cd src && python -m moe_router registry check moe_router/registry.example.yaml --probe
cd src && python -m moe_router serve --registry moe_router/registry.example.yaml
pytest && ruff check src tests research
docker compose up --build                                   # the image + Postgres, models from Ollama
helm install moe charts/moe-router -f my-values.yaml        # OpenShift: charts/moe-router/README.md
```

Dependencies: `requirements.txt` (the router), `requirements-classifiers.txt` (laya + torch; the
image installs the CPU-only torch), `requirements-dev.txt` (tests, without the classifiers).
