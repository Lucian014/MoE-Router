# research

How the router's parts were built and measured. Nothing here ships: `research/` is excluded from
every image build (`.dockerignore`). The tools import the product code from `src/`.

| path | what | when |
|---|---|---|
| `laya/` | building the classifier datasets, training and evaluating the Laya classifiers (git-ignored, local only) | retraining the classifiers, new categories |
| `classifier_training/finetune_domain.ipynb` | fine-tuning the domain classifier on a new category (or more examples): your prompts file, automatic split, old data replayed, before/after comparison, a new checkpoint + `domain_schema.py`. Inputs in `data/`, outputs in `runs/` (both git-ignored) | a new routing category |
| `resources/` | raw prompt datasets (git-ignored, local only) | |
| `classifier_eval/long_prompts.py` | the classifiers on long prompts (document + request at the start / end), input strategies x windows; `--catalog registry.yaml` adds the routed model | after changing `classifier_input.py` or a checkpoint |
| `rag_eval/` | RAG evaluation: dataset, offline harness, relevance thresholds, LLM judge, reports. See `rag_eval/README.md` | after changing chunking / retrieval / assembly |
| `tests/` | tests of these tools (run with the rest: `pytest`) | |

Results go to `*/results/<timestamp>/` (git-ignored).

```bash
python research/classifier_eval/long_prompts.py --max-lens 512 1024 --strategies raw edges --sizes 200 700 1500
python research/rag_eval/run.py
```
