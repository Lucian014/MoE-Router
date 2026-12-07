# scripts

Tools run by hand or by the setup Job; nothing here runs inside a service.

| path | what | when |
|---|---|---|
| `seed_models.py` | load a catalog YAML into the `models` table (validated with the router's rule) | setup Job; locally after editing the catalog |
| `manage_models/` | `manage_models.py --provision / --prune / --delete`: pull or remove Ollama models of the catalog; `wait_for.py`: wait for TCP services. Its own image (`tools`) | setup Job |
| `laya/` | building the classifier datasets, training and evaluating Laya (git-ignored, local only) | retraining the classifiers |
| `rag_eval/` | RAG evaluation: dataset, offline harness, cluster run, reports. See `rag_eval/README.md` | after changing chunking / retrieval / assembly |
| `load_test/scenarios.sh` | the load test scenarios one after the other (one model, mixed, 409) | with `a100/vllm_models.py run` |
| `load_test/load_test.py` | N simultaneous users through the gateway: throughput, latency p50 / p95, generation vs waiting, errors (409, 504) | before / after changing prefetch, `OLLAMA_NUM_PARALLEL`, replicas |
| `a100/vllm_models.py` | the catalog's vLLM servers on the A100 from `values/values-a100.yaml`: plan / download / start / status / stop there, `tunnel` / `run` (start, tunnel, tests, always stop) on the workstation. See `a100/README.md` | generation on the A100 (`skaffold run -p a100`) |
| `classifier_eval/long_prompts.py` | the classifiers on long prompts (document + request at the start / end), input strategies x windows | after changing `classifier_input.py` or a checkpoint |
| `resources/` | raw prompt datasets (git-ignored) | |

Results go to `*/results/<timestamp>/` (git-ignored).

```bash
python scripts/classifier_eval/long_prompts.py --max-lens 512 1024 --strategies raw edges --sizes 200 700 1500
```
