from fastapi import FastAPI
from pydantic import BaseModel

from app.config import settings


class PredictRequest(BaseModel):
    text: str


app = FastAPI(title=settings.app_name)


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": settings.model_version}


@app.post("/predict")
def predict(request: PredictRequest):
    from app.ml.predict import predict as ml_predict

    return ml_predict(request.text)


@app.get("/")
def root():
    return {"message": "message-classifier API. See /docs for endpoints."}