"""Replay unseen (test-period) transactions against the model, like live traffic.

    python scripts/simulate_traffic.py --n 5000                       # call the running API
    python scripts/simulate_traffic.py --n 5000 --local               # no server needed
    python scripts/simulate_traffic.py --n 5000 --local --drift       # inject drift to test monitoring

Because the replayed data has labels, we can also report "live" precision/recall,
which in real life would only arrive later (chargebacks).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud.config import load_config  # noqa: E402

FIELDS = ["transaction_id", "user_id", "timestamp", "amount", "merchant", "category",
          "lat", "long", "merch_lat", "merch_long", "city_pop", "dob", "gender"]


def load_replay(path: str, n: int, drift: bool, seed: int = 0) -> pd.DataFrame:
    df = pd.read_csv(path).head(n).copy()
    if drift:
        rng = np.random.default_rng(seed)
        # e.g. inflation / new customer segment: bigger amounts, more online, more night activity
        df["amount"] = (df["amount"] * rng.uniform(1.5, 3.0, len(df))).round(2)
        online = rng.random(len(df)) < 0.3
        df.loc[online, "category"] = "shopping_net"
        ts = pd.to_datetime(df["timestamp"])
        night = rng.random(len(df)) < 0.3
        df.loc[night, "timestamp"] = (ts[night].dt.normalize() + pd.Timedelta(hours=2)).astype(str)
        df = df.sort_values("timestamp", kind="mergesort")
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    df["dob"] = pd.to_datetime(df["dob"]).dt.strftime("%Y-%m-%d")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="Number of transactions to send")
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--local", action="store_true", help="Score in-process instead of via HTTP")
    ap.add_argument("--drift", action="store_true", help="Inject distribution shift")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    df = load_replay(cfg["data"]["replay_path"], args.n, args.drift)
    records = df[FIELDS].to_dict(orient="records")
    labels = df["is_fraud"].to_numpy()

    if args.local:
        from fraud.predictor import FraudPredictor
        predictor = FraudPredictor(cfg["artifacts_dir"], cfg["serving"]["prediction_log"])
        send = lambda chunk: predictor.predict(chunk)  # noqa: E731
    else:
        import httpx
        client = httpx.Client(base_url=args.url, timeout=60)
        client.get("/health").raise_for_status()

        def send(chunk):
            r = client.post("/predict/batch", json={"transactions": chunk})
            r.raise_for_status()
            return r.json()

    t0 = time.time()
    preds = {}
    for i in range(0, len(records), args.batch):
        for p in send(records[i:i + args.batch]):
            preds[p["transaction_id"]] = p
    elapsed = time.time() - t0

    flagged = np.array([preds[t]["is_fraud"] for t in df["transaction_id"]])
    tp = int((flagged & (labels == 1)).sum())
    fp = int((flagged & (labels == 0)).sum())
    fn = int((~flagged & (labels == 1)).sum())
    print(f"Scored {len(records):,} transactions in {elapsed:.1f}s ({len(records) / elapsed:,.0f} txn/s)")
    print(f"Flagged {flagged.sum():,} ({100 * flagged.mean():.2f}%) | actual frauds {labels.sum()}")
    print(f"Live precision {tp / max(tp + fp, 1):.3f} | live recall {tp / max(tp + fn, 1):.3f}")
    example = next((preds[t] for t in df["transaction_id"] if preds[t]["is_fraud"]), None)
    if example:
        print("\nExample flagged transaction:")
        print(f"  {example['transaction_id']}  p={example['fraud_probability']:.3f}")
        for r in example["top_reasons"]:
            print(f"    - {r['feature']} = {r['value']}  (+{r['contribution']:.2f})")


if __name__ == "__main__":
    main()
