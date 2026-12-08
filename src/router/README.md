# router

The classifiers the portable router (`src/moe_router/`) decides with. Moves into `moe_router` later;
the model choice itself is in `moe_router/registry.py`.

| file | role |
|---|---|
| `classifier.py` | the two Laya classifiers (domain, complexity) behind `predict_domain` / `predict_complexity` |
| `classifier_input.py` | pure: what a classifier reads of a long prompt (`edges`: the request + the document's start) |
| `session_routing.py` | pure: classify, or inherit the conversation's routing (short / ambiguous follow-up); used by the conversations (`moe_router/conversations.py`) |
| `domain_schema.py`, `complexity_schema.py` | the classifiers' questions and labels (must match training) |
| `download_checkpoints.py` | fetches the classifiers (public on Hugging Face, pinned commits) into `checkpoints/`; the image build runs it |
| `checkpoints/` | local copies of the checkpoints (git-ignored) |

Tests: `test_session_routing.py`, `test_classifier_input.py`.
