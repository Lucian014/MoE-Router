"""Downloads the two Laya checkpoints from Hugging Face into CHECKPOINT_DIR (default src/router/checkpoints/),
only the files laya.Agent loads, at the revisions pinned in shared/config.py so every image gets the same weights."""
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
