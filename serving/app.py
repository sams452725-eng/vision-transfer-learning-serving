"""FastAPI inference server backed by ONNX Runtime.

POST /predict  (multipart image) -> top-k labels with probabilities
GET  /health   -> liveness / model info
"""
from __future__ import annotations

import io
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image
from pydantic import BaseModel

MODEL_PATH = os.getenv("MODEL_PATH", "exported/model.onnx")
LABELS_PATH = os.getenv("LABELS_PATH", "exported/labels.txt")
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "224"))
MAX_BYTES = 10 * 1024 * 1024

app = FastAPI(title="Vision Transfer Learning Serving", version="0.1.0")


class Prediction(BaseModel):
    label: str
    score: float


class PredictResponse(BaseModel):
    predictions: list[Prediction]
    latency_ms: float


class Predictor:
    def __init__(self, model_path: str, labels_path: str) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.labels = Path(labels_path).read_text(encoding="utf-8").split()

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: batch})[0]


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    return Predictor(MODEL_PATH, LABELS_PATH)


def preprocess(raw: bytes, size: int = IMAGE_SIZE) -> np.ndarray:
    """Decode -> RGB -> resize. Model-specific normalisation is inside the exported graph."""
    img = Image.open(io.BytesIO(raw)).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)[None]


def top_k(probs: np.ndarray, labels: list[str], k: int) -> list[Prediction]:
    idx = np.argsort(probs)[::-1][:k]
    return [Prediction(label=labels[i], score=round(float(probs[i]), 6)) for i in idx]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": MODEL_PATH, "image_size": IMAGE_SIZE}


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...), k: int = Query(3, ge=1, le=20)) -> PredictResponse:
    if file.content_type not in {"image/jpeg", "image/png", "image/webp", "image/bmp"}:
        raise HTTPException(415, f"unsupported content type: {file.content_type}")
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "image too large")
    try:
        x = preprocess(raw)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"invalid image: {e}") from e
    predictor = get_predictor()
    t0 = time.perf_counter()
    probs = predictor(x)[0]
    latency = (time.perf_counter() - t0) * 1000
    return PredictResponse(predictions=top_k(probs, predictor.labels, min(k, len(predictor.labels))), latency_ms=round(latency, 2))
