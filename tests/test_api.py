from fastapi.testclient import TestClient

from spamdetector.api import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_predict():
    response = client.post("/predict", json={"text": "Free entry! Text WIN to 80086", "model": "Linear SVM"})
    assert response.status_code == 200
    assert response.json()["label"] == "spam"


def test_bad_input_is_rejected():
    assert client.post("/predict", json={"text": "   "}).status_code == 422
    assert client.post("/predict", json={"text": "hi", "model": "nope"}).status_code == 422
