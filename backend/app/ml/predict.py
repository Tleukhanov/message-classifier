"""Inference: load the v2 multi-label bundle or the legacy v1 pipeline."""

from __future__ import annotations

from pathlib import Path

import joblib

from app.config import settings

#: `backend/` directory: this file is `backend/app/ml/predict.py`.
BACKEND_DIR = Path(__file__).resolve().parents[2]

#: Categories trained by ``model_v2.joblib``. A category is reported only when
#: a head for it actually exists in the loaded artifact.
CATEGORIES: tuple[str, ...] = ("spam", "threat", "manipulation", "abuse")

#: ``model_v1.joblib`` is a single binary pipeline with integer classes 0/1.
LEGACY_CATEGORY = "spam"
LEGACY_VERSION = "v1"
DEFAULT_THRESHOLD = 0.5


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
    """Path of the artifact for the configured model version."""

    return model_dir() / f"model_{settings.model_version}.joblib"


def metadata_path() -> Path:
    """Path of the training metadata written by ``train()``."""

    return model_dir() / "metadata.json"


def _legacy_model_path() -> Path:
    return model_dir() / f"model_{LEGACY_VERSION}.joblib"


def available_model_path() -> Path | None:
    """Return the artifact that inference would use, if any.

    The configured version wins. When it is missing, the legacy v1 pipeline is
    still used so existing installs keep working after the v2 rollout.
    """

    configured = model_path()
    if configured.is_file():
        return configured
    legacy = _legacy_model_path()
    if legacy.is_file():
        return legacy
    return None


def is_bundle(artifact) -> bool:
    """True for the v2 ``{"heads": {...}, "thresholds": {...}}`` layout."""

    return isinstance(artifact, dict) and isinstance(artifact.get("heads"), dict) and bool(
        artifact["heads"]
    )


def _is_pipeline(artifact) -> bool:
    """True for the legacy single binary Pipeline artifact."""

    return hasattr(artifact, "predict_proba") and hasattr(artifact, "named_steps")


def _load_artifact(path: Path):
    if not path.is_file():
        return None
    try:
        return joblib.load(path)
    except Exception as exc:  # corrupt/incompatible joblib must become a 503
        raise ModelNotFoundError("model could not be loaded") from exc


def load_model_with_path():
    """Load the usable artifact and report the path that was actually loaded.

    Fallback happens when the configured artifact is missing, cannot be loaded,
    is a bare Pipeline (old layout), or is a dict without usable ``heads``.
    """

    configured_path = model_path()
    configured_error: ModelNotFoundError | None = None
    try:
        artifact = _load_artifact(configured_path)
    except ModelNotFoundError as exc:
        configured_error = exc
        artifact = None
    if is_bundle(artifact) or _is_pipeline(artifact):
        return artifact, configured_path

    legacy_path = _legacy_model_path()
    legacy_error: ModelNotFoundError | None = None
    if legacy_path != configured_path:
        try:
            legacy = _load_artifact(legacy_path)
        except ModelNotFoundError as exc:
            legacy_error = exc
            legacy = None
        if is_bundle(legacy) or _is_pipeline(legacy):
            return legacy, legacy_path

    if configured_error or legacy_error:
        raise ModelNotFoundError("model could not be loaded")
    raise ModelNotFoundError("model file not found")


def load_model():
    """Load the v2 bundle, or fall back to the legacy v1 Pipeline."""

    return load_model_with_path()[0]


def _artifact_version(artifact) -> str:
    """Report the artifact's real version, not just the configured one."""

    if is_bundle(artifact):
        return str(artifact.get("version") or settings.model_version)
    return LEGACY_VERSION


def artifact_version(artifact) -> str:
    """Public wrapper used by health checks and diagnostics."""

    return _artifact_version(artifact)


def artifact_categories(artifact) -> list[str]:
    """Categories actually available in the loaded artifact."""

    if is_bundle(artifact):
        return list(artifact["heads"].keys())
    return [LEGACY_CATEGORY]


def _positive_probability(pipeline, text: str) -> float:
    """Probability of class 1 (the category) from a binary head."""

    probabilities = pipeline.predict_proba([text])[0]
    classes = list(getattr(pipeline, "classes_", []))
    for index, value in enumerate(classes):
        if isinstance(value, str):
            if value.casefold() in {"1", "spam", "true"}:
                return float(probabilities[index])
        elif int(value) == 1:
            return float(probabilities[index])
    if len(classes) == 1:
        value = classes[0]
        if isinstance(value, str):
            return 1.0 if value.casefold() in {"1", "spam", "true"} else 0.0
        return 1.0 if int(value) == 1 else 0.0
    return float(probabilities[-1])


def _top_tokens(
    model, text: str, category: str = LEGACY_CATEGORY, limit: int = 8
) -> list[dict]:
    """Return signed token contributions for one category head.

    LogisticRegression is linear, so ``tfidf[token] * coef[token]`` is the
    head's own contribution: positive pushes towards ``category``, negative
    towards ham (the absence of the category). This is what the LLM explains;
    it does not invent reasons.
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
                "direction": category if value > 0 else "ham",
            }
        )
    contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    return contributions[:limit]


def _collect_tokens(heads: dict, text: str) -> dict[str, list[dict]]:
    """Full (limit 8) contributions per trained category."""

    return {
        category: _top_tokens(head, text, category=category)
        for category, head in heads.items()
    }


def _predict_bundle(bundle: dict, text: str) -> dict:
    heads = bundle["heads"]
    thresholds = bundle.get("thresholds") or {}

    categories: dict[str, dict] = {}
    probabilities: dict[str, float] = {}
    for category, head in heads.items():
        probability = _positive_probability(head, text)
        threshold = float(thresholds.get(category, DEFAULT_THRESHOLD))
        probabilities[category] = probability
        categories[category] = {
            "probability": probability,
            "detected": probability >= threshold,
            "threshold": threshold,
        }

    detected = [
        category for category in heads if categories[category]["detected"]
    ]
    if detected:
        label = max(detected, key=lambda category: probabilities[category])
        confidence = probabilities[label]
        token_category = label
    else:
        label = "ham"
        token_category = (
            max(heads, key=lambda category: probabilities[category]) if heads else None
        )
        # Documented: for ham this is confidence that no category applies.
        confidence = 1.0 - max(probabilities.values()) if probabilities else 1.0

    all_tokens = _collect_tokens(heads, text)
    # Keep the per-category map and top_tokens at the same limit; the LLM and
    # the tests rely on this invariant.
    top_tokens_by_category = {
        category: tokens for category, tokens in all_tokens.items()
    }

    return {
        "label": label,
        "confidence": float(confidence),
        "categories": categories,
        "top_tokens": all_tokens.get(token_category, []) if token_category else [],
        "top_tokens_category": token_category,
        "top_tokens_by_category": top_tokens_by_category,
        "model_version": _artifact_version(bundle),
    }


def _predict_legacy(pipeline, text: str) -> dict:
    """Keep the v1 API shape usable while adding the v2 fields."""

    probability = _positive_probability(pipeline, text)
    detected = probability >= DEFAULT_THRESHOLD
    label = LEGACY_CATEGORY if detected else "ham"
    confidence = probability if detected else 1.0 - probability
    tokens = _top_tokens(pipeline, text, category=LEGACY_CATEGORY)

    return {
        "label": label,
        "confidence": float(confidence),
        "categories": {
            LEGACY_CATEGORY: {
                "probability": probability,
                "detected": detected,
                "threshold": DEFAULT_THRESHOLD,
            }
        },
        "top_tokens": tokens,
        "top_tokens_category": LEGACY_CATEGORY,
        "top_tokens_by_category": {LEGACY_CATEGORY: tokens},
        "model_version": LEGACY_VERSION,
    }


def predict(text: str) -> dict:
    """Return the multi-label decision plus the model's own token evidence."""

    artifact = load_model()
    if is_bundle(artifact):
        return _predict_bundle(artifact, text)
    return _predict_legacy(artifact, text)
