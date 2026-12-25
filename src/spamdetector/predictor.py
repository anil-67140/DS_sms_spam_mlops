"""Load the trained models and classify messages."""

import os
from functools import cache
from importlib.util import find_spec
from pathlib import Path

import joblib

ARTIFACTS = Path(os.getenv("SPAM_ARTIFACTS", Path(__file__).resolve().parents[2] / "sms_spam_project_trained"))
CLASSICAL = {
    "Linear SVM": "linear_svm.joblib",
    "Logistic Regression": "logistic_regression.joblib",
    "Naive Bayes": "naive_bayes.joblib",
}
BERT = "DistilBERT"


def bert_source() -> str | None:
    """Return where DistilBERT can be loaded from, or None if it is not available.

    The weights are too large for git. Set SPAM_BERT_PATH to a local folder or a Hugging Face model id,
    or copy model.safetensors into the artifacts folder.
    """
    if not (find_spec("torch") and find_spec("transformers")):
      return None
    if custom := os.getenv("SPAM_BERT_PATH"):
        return custom
    local = ARTIFACTS / "models" / "distilbert"
    return str(local) if (local / "model.safetensors").exists() else None


def available_models() -> list[str]:
    """Models that can be used right now. The first one is the default."""
    return ([BERT] if bert_source() else []) + list(CLASSICAL)


@cache
def _load(name: str):
    if name == BERT:
        from transformers import pipeline  # optional dependency

        return pipeline("text-classification", model=bert_source())
    return joblib.load(ARTIFACTS / "models" / CLASSICAL[name])


def predict(texts: list[str], model: str | None = None) -> list[dict]:
    """Classify messages. Each result has the label, spam probability and model used."""
    name = model or available_models()[0]
    if name not in available_models():
        raise ValueError(f"Model '{name}' is not available. Choose from {available_models()}")
    loaded = _load(name)
    if name == BERT:
        outputs = loaded(texts, truncation=True, max_length=128)
        probs = [o["score"] if o["label"] == "spam" else 1 - o["score"] for o in outputs]
    else:
        probs = loaded.predict_proba(texts)[:, 1]
    return [
        {"label": "spam" if p >= 0.5 else "ham", "spam_probability": round(float(p), 4), "model": name}
        for p in probs
    ]
