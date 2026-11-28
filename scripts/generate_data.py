"""Generate the synthetic transaction dataset (training also does this automatically).

    python scripts/generate_data.py --users 1500 --days 90
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud.config import load_config  # noqa: E402
from fraud.data import generate_synthetic  # noqa: E402


def main() -> None:
    cfg = load_config()
    s = cfg["synthetic"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=s["n_users"])
    ap.add_argument("--days", type=int, default=s["n_days"])
    ap.add_argument("--fraud-user-rate", type=float, default=s["fraud_user_rate"])
    ap.add_argument("--seed", type=int, default=cfg["seed"])
    ap.add_argument("--out", default=cfg["data"]["synthetic_path"])
    args = ap.parse_args()

    df = generate_synthetic(n_users=args.users, n_days=args.days, start_date=s["start_date"],
                            avg_txn_per_day=s["avg_txn_per_day"], fraud_user_rate=args.fraud_user_rate,
                            seed=args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} transactions ({df['is_fraud'].sum():,} fraud, "
          f"{100 * df['is_fraud'].mean():.2f}%) to {args.out}")


if __name__ == "__main__":
    main()
