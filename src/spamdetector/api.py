"""Small REST API: uvicorn spamdetector.api:app"""

from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StringConstraints

from spamdetector.predictor import available_models, predict

app = FastAPI(title="SMS Spam Detector")


class Message(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    model: str | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "models": available_models()}


@app.post("/predict")
def classify(message: Message) -> dict:
    try:
        return predict([message.text], message.model)[0]
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
