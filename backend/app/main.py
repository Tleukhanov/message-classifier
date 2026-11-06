import json
import sqlite3
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import settings
from app.db.store import db_path, save_message
from app.llm import Explanation, explain_text
from app.ml.predict import (
    ModelNotFoundError,
    artifact_categories,
    artifact_version,
    load_model_with_path,
    metadata_path,
)
from app.ml.predict import (
    predict as ml_predict,
)


class PredictRequest(BaseModel):
    text: str


class MessageRequest(BaseModel):
    text: str
    label: str


#: The frontend is a sibling of `backend/`; the API serves it on the same origin
#: so relative `/predict` calls work locally and on Heroku.
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"

app = FastAPI(title=settings.app_name)


def _load_metadata() -> dict:
    """Read the metrics written by ``train()``; never fail health checks."""

    path = metadata_path()
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


@app.get("/healthz")
def healthz():
    metadata = _load_metadata()
    try:
        artifact, artifact_path = load_model_with_path()
    except ModelNotFoundError:
        artifact = None
        artifact_path = None

    loaded_version = artifact_version(artifact) if artifact is not None else None
    categories = artifact_categories(artifact) if artifact is not None else []
    metadata_matches = (
        artifact is not None and metadata.get("model_version") == loaded_version
    )
    all_metrics = metadata.get("metrics") if metadata_matches else {}
    per_category = {
        category: all_metrics[category]
        for category in categories
        if isinstance(all_metrics, dict) and category in all_metrics
    }
    thresholds = {
        category: value
        for category, value in (metadata.get("thresholds") or {}).items()
        if category in categories
    }

    return {
        "status": "ok",
        "model_version": loaded_version or settings.model_version,
        "configured_model_version": settings.model_version,
        "model_loaded": artifact is not None,
        "model_artifact": artifact_path.name if artifact_path is not None else None,
        "metrics": {
            "accuracy": metadata.get("accuracy") if metadata_matches else None,
            "f1_macro": metadata.get("f1_macro") if metadata_matches else None,
            "train_size": metadata.get("train_size") if metadata_matches else None,
            "test_size": metadata.get("test_size") if metadata_matches else None,
            "per_category": per_category,
        },
        "categories": categories,
        "thresholds": thresholds,
        "dataset": metadata.get("dataset") if metadata_matches else None,
        "llm": {
            "enabled": settings.llm_enabled and bool(settings.llm_api_key.strip()),
            "provider": settings.llm_provider,
            "model": settings.llm_model,
        },
    }


@app.post("/messages")
def store_message(request: MessageRequest):
    connection = sqlite3.connect(db_path())
    try:
        row_id = save_message(connection, request.text, request.label, source="api")
        connection.commit()
    finally:
        connection.close()
    return {"id": row_id, "status": "stored"}


@app.post("/predict")
def predict(request: PredictRequest):
    try:
        return ml_predict(request.text)
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=503, detail="model not found") from exc


@app.post("/explain", response_model=Explanation)
async def explain(request: PredictRequest):
    try:
        return await explain_text(request.text)
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=503, detail="model not found") from exc


if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
