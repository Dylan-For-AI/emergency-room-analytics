from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api import app  # noqa: E402


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.get_json()["status"] == "ok"


def test_model_route(client):
    r = client.get("/model")
    assert r.status_code == 200
    data = r.get_json()
    assert "weights" in data
    assert "metrics" in data
    assert "intercept" in data


def test_predict_ok(client):
    payload = {
        "age_group": "76+",
        "department": "Cardiology",
        "time_slot": "evening",
        "is_weekend": "True",
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    data = r.get_json()
    assert 0.0 <= data["probability"] <= 1.0
    assert data["tier"] in ("Low", "Moderate", "High")
    assert len(data["contributions"]) == 4


def test_predict_missing(client):
    r = client.post("/predict", json={"age_group": "0-17"})
    assert r.status_code == 400
    assert "missing fields" in r.get_json()["error"]
