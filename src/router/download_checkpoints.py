"""
download_checkpoints.py -- fetch the Laya classifiers from Hugging Face (public repos).

    CHECKPOINT_DIR/<DOMAIN_CHECKPOINT_NAME>/       (shared/config.py: laya-domain-v4)
    CHECKPOINT_DIR/<COMPLEXITY_CHECKPOINT_NAME>/   (laya-complexity-v2)

The folders router/classifier.py looks for. Only what the classifier loads (laya.Agent): the
config, the weights, the tokenizer and the encoder's config (~650 MB each), at the commits pinned
in shared/config.py (DOMAIN_REVISION, COMPLEXITY_REVISION), so every image gets the same weights.

The image build runs it (Dockerfile, stage `classifiers`); locally:

    python src/router/download_checkpoints.py             # -> src/router/checkpoints/

Settings (shared/config.py, CheckpointSettings): CHECKPOINT_DIR, DOMAIN_REPO / DOMAIN_REVISION,
COMPLEXITY_REPO / COMPLEXITY_REVISION, HF_TOKEN (only for a private fork). A second run only
re-checks the files: huggingface_hub keeps its metadata in <dir>/.cache.
"""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src/ (or the build stage's copy)
from shared.config import (  # noqa: E402
    COMPLEXITY_CHECKPOINT_NAME,
    DOMAIN_CHECKPOINT_NAME,
    get_checkpoint_settings,
)

# what laya.Agent reads from a checkpoint folder
FILES = ["rl_agent_config.json", "model.safetensors", "tokenizer/*", "encoder/*"]


def main() -> None:
    cfg = get_checkpoint_settings()
    out = Path(cfg.checkpoint_dir) if cfg.checkpoint_dir else Path(__file__).resolve().parent / "checkpoints"
    token = cfg.hf_token.get_secret_value() if cfg.hf_token else None
    for repo, revision, name in [
        (cfg.domain_repo, cfg.domain_revision, DOMAIN_CHECKPOINT_NAME),
        (cfg.complexity_repo, cfg.complexity_revision, COMPLEXITY_CHECKPOINT_NAME),
    ]:
        print(f"[*] {repo}@{revision[:12]} -> {out / name}")
        path = Path(snapshot_download(repo_id=repo, revision=revision, local_dir=str(out / name),
                                      token=token, allow_patterns=FILES))
        print(f"[OK] {sorted(p.name for p in path.iterdir() if not p.name.startswith('.'))}")


if __name__ == "__main__":
    main()
