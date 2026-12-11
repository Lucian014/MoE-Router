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

RUN python -c "import laya, moe_router.app, moe_router.cli, router.classifier; \
from shared.memory.tokens import _tokenizer; assert _tokenizer(); \
from pathlib import Path; from shared.config import DOMAIN_CHECKPOINT_NAME as d, COMPLEXITY_CHECKPOINT_NAME as c; \
assert all((Path('router/checkpoints') / n / f).is_file() for n in (d, c) \
           for f in ('rl_agent_config.json', 'model.safetensors', 'tokenizer/tokenizer.json', 'encoder/config.json'))" \
 && python -m compileall -q /app

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    MOE_ROUTER_REGISTRY=/etc/moe-router/registry.yaml \
    CHECKPOINT_DIR=/checkpoints

USER 1001
EXPOSE 8080
CMD ["python", "-m", "moe_router", "serve"]
