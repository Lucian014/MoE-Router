# memory

Indexing: stored turns become searchable chunks. The queue and the process around it (the
`index_jobs` table, inside `moe-router serve` or as `moe-router index`) are in
`src/moe_router/indexing.py`.

```
{turn_id} -> index_turn():
    turn from Postgres -> header (extract_question) -> chunks (chunk_turn)
    -> embeddings (EMBEDDING_URL, bge-m3) + BM25 terms (analyze)        (the CPU parts in a thread)
    -> one transaction: old chunks deleted, header set, chunks inserted   (W2)
```

| file | role |
|---|---|
| `indexer.py` | `index_turn`: one turn, idempotent |

Idempotent: a turn whose chunks have the current `CHUNKER_VERSION` and `EMBEDDING_MODEL` is
skipped; one indexed with older rules is rebuilt.

The chunking / embedding / BM25 logic itself is in `src/shared/memory/` (the router and the
evaluation harness use the same code). Tests: `test_memory_indexing.py`, `test_database_memory.py`.
