"""Tes endpoint FastAPI `/health` dan `/predict` tanpa MLflow server (K4/K5)."""
import json

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("mlflow")

import api.main as api_main


class _DummyModel:
    def predict(self, df):
        return [2_500_000_000.0] * len(df)


def _valid_payload() -> dict:
    return {
        "district": "Tebet",
        "city": "Jakarta Selatan",
        "bed_rooms": 3,
        "bath_rooms": 2,
        "carport": 1,
        "land_area": 120.0,
        "building_area": 150.0,
    }


def test_health_endpoint(monkeypatch):
    monkeypatch.setattr(api_main, "model", _DummyModel())
    monkeypatch.setattr(api_main, "model_version", "2")
    client = TestClient(api_main.app)

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["model_version"] == "2"


def test_predict_valid_returns_200_and_logs(monkeypatch, tmp_path):
    log_path = tmp_path / "predictions.jsonl"
    monkeypatch.setattr(api_main, "model", _DummyModel())
    monkeypatch.setattr(api_main, "model_version", "2")
    monkeypatch.setattr(api_main, "LOG_PATH", log_path)
    client = TestClient(api_main.app)

    resp = client.post("/predict", json=_valid_payload())
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediksi_harga"] > 0
    assert body["model_version"] == "2"

    assert log_path.exists()
    logged = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert logged["model_version"] == "2"
    assert logged["output"]["prediksi_harga"] == body["prediksi_harga"]


def test_predict_negative_land_area_returns_422(monkeypatch):
    monkeypatch.setattr(api_main, "model", _DummyModel())
    monkeypatch.setattr(api_main, "model_version", "2")
    client = TestClient(api_main.app)

    payload = _valid_payload()
    payload["land_area"] = -5
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422
