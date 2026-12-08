# shared

Code shared by the router, the indexer and the research tools. Depends on no other package.

| file | role |
|---|---|
| `config.py` | the classifier, memory and Postgres variables (pydantic-settings; the router's own are in `moe_router/settings.py`), one lazy getter per group; the env table is at the top; the defaults other code needs too (`DEFAULT_CONTEXT_WINDOW`, `DEFAULT_EMBEDDING_MODEL`, `EMBEDDING_DIM`, checkpoint names, ...) |
| `lifecycle.py` | start-up `retry`, SIGTERM -> stop event, readiness file (the indexer) |
| `prompts.py` | `SYSTEM_PROMPT` |
| `utils.py` | `model_is_listed`: Ollama's `:latest` rule (the embedding model) |
| `memory/` | the conversation-memory library, see `memory/README.md` |
