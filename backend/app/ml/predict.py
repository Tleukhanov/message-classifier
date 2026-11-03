"""Инференс: загрузка обученного Pipeline и предсказание класса."""

from __future__ import annotations

from pathlib import Path

import joblib

from app.config import settings

#: `backend/` directory: this file is `backend/app/ml/predict.py`.
BACKEND_DIR = Path(__file__).resolve().parents[2]

#: `model_v1.joblib` uses integer classes 0/1; the public API exposes strings.
_LABELS = {0: "ham", 1: "spam"}


class ModelNotFoundError(RuntimeError):
    """Raised when the model artifact is missing or cannot be loaded."""


def _resolve_model_dir(raw: str | Path) -> Path:
    """Resolve a relative model dir against backend/, not the caller's CWD.

    Both ``data/models`` (docs default) and ``backend/data/models`` (env example)
    work, whether the app is started from the repo root or from ``backend/``.
    """

    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "backend":
        return BACKEND_DIR.parent / path
    return BACKEND_DIR / path


def model_dir() -> Path:
    """Directory that contains the model artifact and metadata."""

    return _resolve_model_dir(settings.model_dir)


def model_path() -> Path:
    """Path of the versioned joblib artifact."""

    return model_dir() / f"model_{settings.model_version}.joblib"


def metadata_path() -> Path:
    """Path of the training metadata written by ``train()``."""

    return model_dir() / "metadata.json"


def load_model():
    """Load the saved scikit-learn Pipeline or raise a typed error."""

    path = model_path()
    if not path.is_file():
        raise ModelNotFoundError("model file not found")
    try:
        return joblib.load(path)
    except Exception as exc:  # corrupt/incompatible joblib must become a 503
        raise ModelNotFoundError("model could not be loaded") from exc


def _top_tokens(model, text: str, limit: int = 8) -> list[dict]:
    """Return signed token contributions to the spam logit for this message.

    LogisticRegression is linear, so ``tfidf[token] * coef[token]`` is the
    model's own contribution: positive pushes towards ``spam`` (class 1),
    negative towards ``ham``. This is what the LLM explains; it does not invent
    reasons.
    """

    try:
        vectorizer = model.named_steps["vectorizer"]
        classifier = model.named_steps["classifier"]
    except (AttributeError, KeyError):
        return []

    matrix = vectorizer.transform([text])
    if matrix.nnz == 0:
        return []
    coefficients = getattr(classifier, "coef_", None)
    if coefficients is None or len(coefficients.shape) != 2:
        return []

    names = vectorizer.get_feature_names_out()
    row = matrix.toarray()[0]
    contributions: list[dict] = []
    for index in matrix.nonzero()[1]:
        value = float(row[index] * coefficients[0][index])
        if abs(value) < 1e-9:
            continue
        contributions.append(
            {
                "token": str(names[index]),
                "contribution": round(value, 6),
                "direction": "spam" if value > 0 else "ham",
            }
        )
    contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    return contributions[:limit]


def predict(text: str) -> dict:
    """Return label, confidence, and the model's own top token contributions."""

    model = load_model()
    probabilities = model.predict_proba([text])[0]
    index = int(probabilities.argmax())
    raw_label = model.classes_[index]
    if isinstance(raw_label, str):
        label = raw_label.casefold()
    else:
        label = _LABELS.get(int(raw_label), str(raw_label))
    return {
        "label": label,
        "confidence": float(probabilities[index]),
        "top_tokens": _top_tokens(model, text),
        "model_version": settings.model_version,
    }
