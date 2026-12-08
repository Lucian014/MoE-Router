# The MoE Router: one image for every process of a deployment (src/moe_router/cli.py).
#
#     python -m moe_router serve           the HTTP API (the default command)
#     python -m moe_router index           the indexer on its own (MOE_ROUTER_INDEXER=false)
#     python -m moe_router db upgrade      the database schema (the chart's init container)
#     python -m moe_router keys / users    administration (MOE_ROUTER_AUTH=keys)
#
# Everything is inside, the classifiers' weights too (public on Hugging Face, ~1.3 GB, at the
# commits pinned in src/shared/config.py): a pod downloads nothing and needs no internet. Other
# weights without a new image: a volume at /checkpoints (looked at first; charts/moe-router).
#
# Runs as any UID (OpenShift's restricted SCC picks a random one, group 0): nothing here is
# written at run time except /tmp.

# ---- the classifiers' weights. Its own stage, which depends only on the download script and
# shared/config.py (the pinned commits): a code change doesn't download them again
FROM python:3.11-slim AS classifiers
RUN pip install --no-cache-dir --disable-pip-version-check "huggingface_hub>=0.20" "pydantic-settings>=2.2,<3"
COPY src/shared/config.py /src/shared/config.py
COPY src/router/download_checkpoints.py /src/router/download_checkpoints.py
RUN CHECKPOINT_DIR=/checkpoints python /src/router/download_checkpoints.py \
 && rm -rf /checkpoints/*/.cache

# ---- the image
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/tmp/huggingface

# CPU-only torch first: laya would otherwise pull the default wheel and ~2 GB of CUDA libraries
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt requirements-classifiers.txt ./
RUN pip install -r requirements.txt -r requirements-classifiers.txt

# the reference tokenizer for token budgets (shared/memory/tokens.py), public, ~7 MB. Only
# tokens.py is copied for it, so this layer is rebuilt only when that file changes
ENV TOKENIZER_FILE=/app/tokenizer/tokenizer.json
COPY src/shared/memory/tokens.py /tmp/tokens.py
RUN python /tmp/tokens.py /app/tokenizer && rm /tmp/tokens.py

# router/classifier.py finds them here (after CHECKPOINT_DIR, empty unless a volume is mounted)
COPY --from=classifiers /checkpoints /app/router/checkpoints

COPY src/ ./

# fails the build when an import is broken, the tokenizer doesn't load or a classifier's folder
# lacks a file laya reads; then the bytecode, compiled once here since the running user can't
# write next to the sources
RUN python -c "import laya, moe_router.app, moe_router.cli, router.classifier; \
from shared.memory.tokens import _tokenizer; assert _tokenizer(); \
from pathlib import Path; from shared.config import DOMAIN_CHECKPOINT_NAME as d, COMPLEXITY_CHECKPOINT_NAME as c; \
assert all((Path('router/checkpoints') / n / f).is_file() for n in (d, c) \
           for f in ('rl_agent_config.json', 'model.safetensors', 'tokenizer/tokenizer.json', 'encoder/config.json'))" \
 && python -m compileall -q /app

# at run time nothing is downloaded
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    MOE_ROUTER_REGISTRY=/etc/moe-router/registry.yaml \
    CHECKPOINT_DIR=/checkpoints

USER 1001
EXPOSE 8080
CMD ["python", "-m", "moe_router", "serve"]
