def with_latest_tag(model_id: str) -> str:
    """Ollama lists a model pulled without a tag as '<name>:latest'."""
    return model_id if ":" in model_id else f"{model_id}:latest"


def model_is_listed(tags: dict, model: str) -> bool:
    """True if `model` is in an Ollama /api/tags response (the embedding model)."""
    names = {m.get("name") for m in tags.get("models", [])}
    return model in names or with_latest_tag(model) in names