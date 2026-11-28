import pytest

from fraud.config import load_config
from fraud.data import generate_synthetic, prepare


@pytest.fixture(scope="session")
def small_df():
    return prepare(generate_synthetic(n_users=80, n_days=20, fraud_user_rate=0.2, seed=7))


@pytest.fixture(scope="session")
def trained_artifacts(tmp_path_factory):
    """Train a small model end-to-end into a temp dir (MLflow off)."""
    root = tmp_path_factory.mktemp("run")
    cfg = load_config(overrides={
        "data": {"source": "synthetic", "synthetic_path": str(root / "data.csv"),
                 "replay_path": str(root / "replay.csv")},
        "synthetic": {"n_users": 300, "n_days": 45, "fraud_user_rate": 0.15},
        "model": {"lightgbm": {"n_estimators": 150, "early_stopping_rounds": 30}},
        "mlflow": {"enabled": False},
        "artifacts_dir": str(root / "artifacts"),
        "serving": {"prediction_log": str(root / "predictions.jsonl")},
    })
    from fraud.train import run

    metrics = run(cfg)
    return {"cfg": cfg, "metrics": metrics, "root": root}
