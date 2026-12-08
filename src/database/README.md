# database

Postgres + pgvector for the conversations' memory (stage 3 of `src/moe_router/README.md`). The
router runs without a database when memory is off.

```
database/
├── __init__.py        # re-exports every table's public API + get_session()
├── session.py         # async engine + get_session(), shared by every repository
├── base.py            # the one declarative Base
├── alembic.ini, migrations/
└── models/            # one folder per table: schema.py (ORM) + repository.py (queries)
    ├── chat_session/  # "sessions": ChatSession, ChatSessionRepository
    ├── turn/          # "turns":    Turn, TurnRepository
    └── chunk/         # "chunks":   Chunk, ChunkRepository (dense + BM25 candidates, fragments)
```

| table | one row per | notes |
|---|---|---|
| `sessions` | conversation | routing state of the last turn; `busy_*` = one request at a time |
| `turns` | prompt + answer | `user_content` is the user's prompt, never the assembled context |
| `chunks` | retrieval unit | `embedding` (pgvector) + `terms` (BM25); `ON DELETE CASCADE` from the session |

The design is in `docs/rag-planv2.md`. A new table: a folder under `models/`, its import in
`models/__init__.py` (Alembic only sees imported schemas), then
`alembic revision --autogenerate -m "..."`.

Settings: `POSTGRES_*` in `src/shared/config.py` (user and password have no default on purpose).

```bash
cd src/database && alembic upgrade head        # with POSTGRES_* set (or a .env)
```

Tests: `tests/test_database_memory.py` (needs a pgvector Postgres, see its docstring).
