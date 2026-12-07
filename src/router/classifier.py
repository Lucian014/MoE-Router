"""
router/classifier.py -- the router's two INDEPENDENT Laya classifiers behind one interface.

    load_classifiers()                        once, at router start-up
    predict_domain(prompt)     -> DomainPrediction       (8 categories, all probabilities)
    predict_complexity(prompt) -> ComplexityPrediction   (low / high, score = P(high))

The router talks to these functions, never to Laya directly (CLAUDE.md: classifiers are
interchangeable). The question text lives in domain_schema.py / complexity_schema.py and must be
byte-identical to the one used in training -- copy those files from research/laya/, never edit them here.

Settings (shared/config.py, ClassifierSettings), read when load_classifiers() runs:
  DOMAIN_CHECKPOINT      local folder or HF repo  (default: the first of <CHECKPOINT_DIR>/<name>,
  COMPLEXITY_CHECKPOINT                             router/checkpoints/<name> that exists, else the
                                                    HF repo; names: DOMAIN_ / COMPLEXITY_CHECKPOINT_NAME)
  CLASSIFIER_DEVICE      cpu | cuda               (default: cpu)
  COMPLEXITY_THRESHOLD   "high" when P(high) >= this (default 0.5; 0.3-0.6 give the same routing)
  CLASSIFIER_INPUT       edges | raw: what a classifier is given when the prompt is longer than it
                         reads (default edges: the request + the start of the document;
                         classifier_input.py)
  HF_TOKEN               only when loading the private repos from the Hub (read by huggingface_hub)
"""
from dataclasses import dataclass
from pathlib import Path

from router import complexity_schema, domain_schema
from router.classifier_input import classifier_text
from shared.config import (
    COMPLEXITY_CHECKPOINT_NAME,
    DOMAIN_CHECKPOINT_NAME,
    HF_NAMESPACE,
    get_classifier_settings,
)

_HERE = Path(__file__).resolve().parent


def _checkpoint(explicit: str | None, checkpoint_dir: str | None, name: str) -> str:
    """The explicit path / repo, else the first local copy (the pod's volume, then
    src/router/checkpoints/), else the HF repo."""
    if explicit:
        return explicit
    for base in (checkpoint_dir, _HERE / "checkpoints"):
        if base and (Path(base) / name).is_dir():
            return str(Path(base) / name)
    return f"{HF_NAMESPACE}/{name}"


CATEGORIES = list(domain_schema.LABELS)
LEVELS = list(complexity_schema.LABELS)


@dataclass
class DomainPrediction:
    category: str
    confidence: float        # its probability (logged only: NOT used for routing)
    probabilities: dict      # {category: probability} for all 8 categories
    input: str = "full"      # full | edges | cut (classifier_input.classifier_text)


@dataclass
class ComplexityPrediction:
    level: str               # "low" | "high"
    score: float             # P(high), 0..1
    probabilities: dict      # {"low": p, "high": p}
    input: str = "full"


class _LayaClassifier:
    def __init__(self, checkpoint: str, schema, device: str, input_strategy: str = "edges"):
        import laya
        self.schema = schema
        self.input_strategy = input_strategy
        print(f"[*] Loading {schema.QID} classifier from '{checkpoint}' on {device}...")
        self.agent = laya.Agent(checkpoint, device=device)

    @property
    def budget(self) -> int:
        """Prompt tokens the classifier reads: its window minus the question and options (the
        state budget Laya itself uses for long inputs)."""
        cfg = self.agent.cfg
        return max(64, cfg.get("max_len", 512) - cfg.get("head_max_len", 256) - 8)

    def count(self, text: str) -> int:
        return len(self.agent.tok(text, add_special_tokens=False)["input_ids"])

    def answer(self, prompt: str) -> tuple[dict, str]:
        text, how = classifier_text(prompt, self.budget, self.count, self.input_strategy)
        return self.agent.predict(text, self.schema.QUESTIONS)["answers"][self.schema.QID], how


_DOMAIN: _LayaClassifier | None = None
_COMPLEXITY: _LayaClassifier | None = None
_COMPLEXITY_THRESHOLD: float | None = None      # COMPLEXITY_THRESHOLD, set by load_classifiers()


def load_classifiers() -> None:
    global _DOMAIN, _COMPLEXITY, _COMPLEXITY_THRESHOLD
    cfg = get_classifier_settings()
    domain_checkpoint = _checkpoint(cfg.domain_checkpoint, cfg.checkpoint_dir, DOMAIN_CHECKPOINT_NAME)
    complexity_checkpoint = _checkpoint(cfg.complexity_checkpoint, cfg.checkpoint_dir, COMPLEXITY_CHECKPOINT_NAME)
    _COMPLEXITY_THRESHOLD = cfg.complexity_threshold
    _DOMAIN = _LayaClassifier(domain_checkpoint, domain_schema, cfg.device, cfg.input_strategy)
    _COMPLEXITY = _LayaClassifier(complexity_checkpoint, complexity_schema, cfg.device, cfg.input_strategy)
    predict_domain("warm-up")
    predict_complexity("warm-up")
    print(f"[OK] classifiers ready: domain {CATEGORIES} | complexity {LEVELS} "
          f"(threshold {_COMPLEXITY_THRESHOLD}, long prompts: {cfg.input_strategy}, "
          f"~{_DOMAIN.budget} prompt tokens read)")


def predict_domain(prompt: str) -> DomainPrediction:
    if _DOMAIN is None:
        raise RuntimeError("Call load_classifiers() first.")
    answer, how = _DOMAIN.answer(prompt)
    probs = {c: float(p) for c, p in answer["probabilities"].items()}
    category = max(probs, key=probs.get)
    return DomainPrediction(category, probs[category], probs, how)


def predict_complexity(prompt: str) -> ComplexityPrediction:
    if _COMPLEXITY is None:
        raise RuntimeError("Call load_classifiers() first.")
    a, how = _COMPLEXITY.answer(prompt)
    probs = {LEVELS[int(k)]: float(v) for k, v in a["probabilities"].items()}
    score = float(a["score"])
    return ComplexityPrediction(LEVELS[int(score >= _COMPLEXITY_THRESHOLD)], score, probs, how)