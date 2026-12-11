import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import serving.app as app_module


class FakePredictor:
    labels = ["cat", "dog", "rabbit"]

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        assert batch.shape == (1, 224, 224, 3)
        return np.array([[0.1, 0.7, 0.2]], dtype=np.float32)


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color=(120, 30, 200)).save(buf, format="PNG")
    return buf.getvalue()


def make_client() -> TestClient:
    app_module.app.dependency_overrides = {}
    app_module.get_predictor = lambda: FakePredictor()  # type: ignore[assignment]
    return TestClient(app_module.app)


def test_health():
    assert make_client().get("/health").json()["status"] == "ok"


def test_predict_topk_sorted():
    r = make_client().post("/predict?k=2", files={"file": ("a.png", _png_bytes(), "image/png")})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert [p["label"] for p in preds] == ["dog", "rabbit"]


def test_rejects_non_image():
    r = make_client().post("/predict", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_preprocess_shape():
    assert app_module.preprocess(_png_bytes()).shape == (1, 224, 224, 3)
