import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fraud.api import create_app

SAMPLE = json.loads((Path(__file__).parents[1] / "examples" / "sample_transaction.json").read_text())


@pytest.fixture(scope="module")
def client(trained_artifacts):
    cfg = trained_artifacts["cfg"]
    app = create_app(cfg["artifacts_dir"], cfg["serving"]["prediction_log"])
    with TestClient(app) as c:
        yield c


def test_training_beats_baseline_rate(trained_artifacts):
    m = trained_artifacts["metrics"]
    best = m["models"][m["selected_model"]]["test"]
    assert best["pr_auc"] > 5 * best["fraud_rate"]  # far better than random


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict(client):
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert isinstance(body["is_fraud"], bool)
    assert body["transaction_id"] == "demo-001"


def test_predict_rejects_invalid(client):
    bad = {**SAMPLE, "amount": -10}
    assert client.post("/predict", json=bad).status_code == 422
    missing = {k: v for k, v in SAMPLE.items() if k != "user_id"}
    assert client.post("/predict", json=missing).status_code == 422


def test_batch_updates_online_store(client):
    """A burst from a brand-new user: every txn is scored and the store learns the user."""
    burst = [{**SAMPLE, "transaction_id": f"burst-{i}", "user_id": "U_BURST_TEST",
              "merchant": f"merchant_shopping_net_{40 + i}",
              "timestamp": f"2025-04-01T03:{10 + i:02d}:00"} for i in range(6)]
    r = client.post("/predict/batch", json={"transactions": burst})
    assert r.status_code == 200
    assert [p["transaction_id"] for p in r.json()] == [t["transaction_id"] for t in burst]
    store = client.app.state.predictor.store
    assert store.users["U_BURST_TEST"].total_count == 6


def test_prediction_log_written(client, trained_artifacts):
    log = Path(trained_artifacts["cfg"]["serving"]["prediction_log"])
    assert log.exists()
    first = json.loads(log.read_text().splitlines()[0])
    assert "score" in first and "amount" in first
