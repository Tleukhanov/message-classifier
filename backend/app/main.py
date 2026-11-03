import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import settings
from app.llm import Explanation, explain_text
from app.ml.predict import (
    ModelNotFoundError,
    metadata_path,
    model_path,
)
from app.ml.predict import (
    predict as ml_predict,
)


class PredictRequest(BaseModel):
    text: str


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
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


@app.get("/healthz")
def healthz():
    metadata = _load_metadata()
    return {
        "status": "ok",
        "model_version": settings.model_version,
        "model_loaded": model_path().is_file(),
        "metrics": {
            "accuracy": metadata.get("accuracy"),
            "f1_macro": metadata.get("f1_macro"),
            "train_size": metadata.get("train_size"),
            "test_size": metadata.get("test_size"),
        },
        "dataset": metadata.get("dataset"),
        "llm": {
            "enabled": settings.llm_enabled and bool(settings.llm_api_key.strip()),
            "provider": settings.llm_provider,
            "model": settings.llm_model,
        },
    }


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
