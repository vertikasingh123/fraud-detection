"""Real-time scoring: raw transaction -> features (online store) -> model -> decision."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud.explain import top_reasons
from fraud.features import FeatureStore, to_model_frame, transaction_features

RAW_FIELDS = ["transaction_id", "user_id", "timestamp", "amount", "merchant", "category",
              "lat", "long", "merch_lat", "merch_long", "city_pop", "dob", "gender"]


class FraudPredictor:
    def __init__(self, artifacts_dir: str | Path = "artifacts", prediction_log: str | Path | None = None):
        artifacts_dir = Path(artifacts_dir)
        bundle = joblib.load(artifacts_dir / "model.joblib")
        self.model = bundle["model"]
        self.model_name = bundle["model_name"]
        self.model_version = bundle["model_version"]
        self.threshold = float(bundle["threshold"])
        self.columns = bundle["feature_columns"]
        self.categories = bundle["categories"]
        self.bundle_meta = {k: v for k, v in bundle.items() if k != "model"}
        store_path = artifacts_dir / "feature_store.joblib"
        self.store: FeatureStore = (joblib.load(store_path) if store_path.exists()
                                    else FeatureStore(bundle["windows"]))
        self.prediction_log = Path(prediction_log) if prediction_log else None
        if self.prediction_log:
            self.prediction_log.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def predict(self, transactions: list[dict], update_store: bool = True, explain: bool = True) -> list[dict]:
        """Score transactions in arrival order.

        Each transaction's history features are read *before* it is added to the
        store, exactly like the offline features (no leakage, no skew).
        """
        start = time.perf_counter()
        raw = pd.DataFrame([{k: t.get(k) for k in RAW_FIELDS} for t in transactions])
        raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True).dt.tz_localize(None)
        raw["dob"] = pd.to_datetime(raw["dob"])
        raw["user_id"] = raw["user_id"].astype(str)
        raw["amount"] = raw["amount"].astype(float)
        secs = (raw["timestamp"] - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy()

        hist_rows = []
        with self._lock:
            for i, r in enumerate(raw.itertuples(index=False)):
                args = (r.user_id, float(secs[i]), float(r.amount), str(r.merchant), str(r.category))
                hist_rows.append(self.store.history_features(*args))
                if update_store:
                    self.store.update(*args)

        feats = pd.concat([transaction_features(raw), pd.DataFrame(hist_rows, index=raw.index)], axis=1)
        X = to_model_frame(feats, self.columns, self.categories)
        proba = self.model.predict_proba(X)[:, 1]
        reasons = (top_reasons(self.model, X) if explain and self.model_name == "lightgbm"
                   else [[] for _ in range(len(X))])
        latency_ms = (time.perf_counter() - start) * 1000

        results = []
        for i, t in enumerate(transactions):
            results.append({
                "transaction_id": t.get("transaction_id"),
                "fraud_probability": round(float(proba[i]), 6),
                "is_fraud": bool(proba[i] >= self.threshold),
                "threshold": self.threshold,
                "model_version": self.model_version,
                "top_reasons": reasons[i],
            })
        if self.prediction_log:
            self._log(feats, proba, results)
        for r in results:
            r["latency_ms"] = round(latency_ms / len(results), 3)
        return results

    def _log(self, feats: pd.DataFrame, proba: np.ndarray, results: list[dict]) -> None:
        """Append features + score per request; this is what drift monitoring reads."""
        now = datetime.now(timezone.utc).isoformat()
        records = feats.replace({np.nan: None}).to_dict(orient="records")
        with self._lock, open(self.prediction_log, "a", encoding="utf-8") as f:
            for rec, p, res in zip(records, proba, results):
                rec.update(score=float(p), is_fraud=res["is_fraud"], transaction_id=res["transaction_id"],
                           model_version=self.model_version, logged_at=now)
                f.write(json.dumps(rec, default=str) + "\n")
