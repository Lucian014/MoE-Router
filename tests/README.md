# tests

`pytest` from the repository root (`pythonpath = src`). No cluster needed: the classifiers, the
model servers and the embedding model are faked; token counts are words where a test says so.

One group needs a live service and skips without it:

| marker | needs | example |
|---|---|---|
| `postgres` | Postgres with pgvector, `POSTGRES_TEST_PORT` | `test_database_memory.py`, `test_moe_conversations.py` |

```bash
podman run -d --rm --name memory-test-pg -p 55432:5432 -e POSTGRES_USER=test \
    -e POSTGRES_PASSWORD=test -e POSTGRES_DB=moe_router docker.io/pgvector/pgvector:pg16
POSTGRES_TEST_PORT=55432 pytest
```

One test file per module, named after it (`test_assembly.py` -> `shared/memory/assembly.py`;
`test_moe_*.py` -> `moe_router/`).
