# rag_eval

Does the information a question needs reach the model? Measured per RAG variant and model size.

| file | role |
|---|---|
| `data/sessions/*.yaml` | the dataset: conversations + questions about old turns, gold = (turn, quote) |
| `dataset.py` | loads and validates it |
| `generate.py` | grows the dataset: you write the user turns (`scenarios/`), a large model the answers |
| `harness.py` | offline: the same `shared/memory` code, cosine in Python instead of pgvector |
| `run.py` | runs the harness (variants x top-k x model profiles, `--ablations`) |
| `judge_retrieval.py` | an LLM judge (GLM, `.env`) grades every retrieved chunk 0/1/2: noise in the top-k, gold check |
| `threshold_eval.py` | the relevance thresholds (`RAG_GATE_SIMILARITY`, `RAG_MIN_SIMILARITY`) on prompts unrelated to the conversation |
| `ollama_embedding.py` | the embedding client of these scripts: Ollama's own `/api/embed` |
| `report.py` | `results/<run>/report.md` from `results.jsonl` |

```bash
ollama pull bge-m3                    # the embedding model, from a local Ollama (--embedding-host)
python research/rag_eval/run.py
```

`answer_eval.py` and `cluster_eval.py` (answers judged end to end, a run through the queue-based
cluster) are at the tag `licenta-v1`.

Embeddings are cached in `.cache/`; results in `results/` (both git-ignored).
