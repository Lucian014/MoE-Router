# memory

Indexing: stored turns become searchable chunks. The process that runs it (a job queue in
Postgres, `moe-router index`) comes with the conversations (stage 3, `src/moe_router/README.md`).

```
{turn_id} -> index_turn():
    turn from Postgres -> header (extract_question) -> chunks (chunk_turn)
    -> embeddings (bge-m3 on Ollama) + BM25 terms (analyze)
    -> one transaction: old chunks deleted, header set, chunks inserted   (W2)
```

| file | role |
|---|---|
| `indexer.py` | `index_turn`: one turn, idempotent |

Idempotent: a turn whose chunks have the current `CHUNKER_VERSION` and `EMBEDDING_MODEL` is
skipped; one indexed with older rules is rebuilt.

The chunking / embedding / BM25 logic itself is in `src/shared/memory/` (the router and the
evaluation harness use the same code). Tests: `test_memory_indexing.py`, `test_database_memory.py`.
