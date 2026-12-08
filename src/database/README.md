# database

Postgres + pgvector: the users and their API keys, the conversations with their memory, the
indexing queue. The router runs without a database when keys and memory are off.

```
database/
├── __init__.py        # re-exports every table's public API + get_session()
├── session.py         # async engine + get_session(), shared by every repository
├── base.py            # the one declarative Base
├── alembic.ini, migrations/
└── models/            # one folder per table: schema.py (ORM) + repository.py (queries)
    ├── user/          # "users":      User, UserRepository
    ├── api_key/       # "api_keys":   ApiKey, ApiKeyRepository
    ├── chat_session/  # "sessions":   ChatSession, ChatSessionRepository (claim = one request at a time)
    ├── turn/          # "turns":      Turn, TurnRepository
    ├── chunk/         # "chunks":     Chunk, ChunkRepository (dense + BM25 candidates, fragments)
    └── index_job/     # "index_jobs": IndexJob, IndexJobRepository (the indexer's queue)
```

| table | one row per | notes |
|---|---|---|
| `users` | person | `name` unique; deleting one deletes everything below it |
| `api_keys` | key | SHA-256 of the key + its prefix, never the key; `revoked_at` |
| `sessions` | conversation | its user, title, routing state of the last turn; `busy_*` = one request at a time |
| `turns` | prompt + answer | `user_content` is the user's prompt, never the assembled context |
| `chunks` | retrieval unit | `embedding` (pgvector) + `terms` (BM25); `ON DELETE CASCADE` from the session |
| `index_jobs` | turn to index | taken with `FOR UPDATE SKIP LOCKED`; `attempts`, `run_after`, `last_error` |

One migration, `0001_initial` (the queue-based version's history stays at the tag `licenta-v1`).

The design is in `docs/rag-planv2.md`. A new table: a folder under `models/`, its import in
`models/__init__.py` (Alembic only sees imported schemas), then
`alembic revision --autogenerate -m "..."`.

Settings: `POSTGRES_*` in `src/shared/config.py` (user and password have no default on purpose).

```bash
cd src && python -m moe_router db upgrade      # with POSTGRES_* set (or a .env); = alembic upgrade head
```

Tests: `tests/test_database_memory.py`, `tests/test_moe_conversations.py` (need a pgvector Postgres,
see `tests/README.md`).
