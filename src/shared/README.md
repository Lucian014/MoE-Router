# shared

Code shared by the router, the indexer and the research tools. Depends on no other package.

| file | role |
|---|---|
| `config.py` | the classifier, memory and Postgres variables (pydantic-settings; the router's own are in `moe_router/settings.py`), one lazy getter per group (each field's env var is its `validation_alias`); the defaults other code needs too (`DEFAULT_CONTEXT_WINDOW`, `DEFAULT_EMBEDDING_MODEL`, `EMBEDDING_DIM`, checkpoint names, ...) |
| `lifecycle.py` | SIGTERM -> stop event, readiness file (`moe-router index`) |
| `prompts.py` | `SYSTEM_PROMPT` |
| `memory/` | the conversation-memory library, see `memory/README.md` |
