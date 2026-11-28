"""Data & prediction drift monitoring with the Population Stability Index (PSI).

    python -m fraud.monitoring                       # reference vs logs/predictions.jsonl

PSI = sum((cur% - ref%) * ln(cur% / ref%)) over bins.
Rule of thumb: < 0.1 stable, 0.1-0.2 moderate shift, > 0.2 significant shift.
Exit code 1 when any feature crosses the alert level, so this can gate a cron/CI job
(e.g. trigger retraining).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.config import load_config
from fraud.features import CATEGORICAL_FEATURES

EPS = 1e-4


def psi_numeric(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:  # constant feature
        return 0.0 if np.allclose(cur, edges[0]) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    levels = sorted(set(ref.astype(str)) | set(cur.astype(str)))
    r = ref.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    c = cur.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0).to_numpy()
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, warn: float = 0.1, alert: float = 0.2) -> pd.DataFrame:
    rows = []
    for col in reference.columns:
        if col not in current.columns:
            continue
        if col in CATEGORICAL_FEATURES:
            psi = psi_categorical(reference[col], current[col])
        else:
            cur_vals = pd.to_numeric(current[col], errors="coerce").to_numpy(float)
            psi = psi_numeric(reference[col].to_numpy(float), cur_vals)
        status = "ALERT" if psi > alert else "warn" if psi > warn else "ok"
        rows.append({"feature": col, "psi": round(psi, 4), "status": status})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def load_prediction_log(path: str | Path, last_n: int | None = None) -> pd.DataFrame:
    df = pd.read_json(path, lines=True)
    return df.tail(last_n) if last_n else df


def main() -> None:
    ap = argparse.ArgumentParser(description="Check feature/prediction drift")
    ap.add_argument("--config", default=None)
    ap.add_argument("--log", default=None, help="Prediction log (jsonl)")
    ap.add_argument("--last-n", type=int, default=None, help="Only use the most recent N predictions")
    args = ap.parse_args()

    cfg = load_config(args.config)
    mon = cfg["monitoring"]
    ref = pd.read_csv(Path(cfg["artifacts_dir"]) / "reference_features.csv")
    log_path = args.log or cfg["serving"]["prediction_log"]
    if not Path(log_path).exists():
        sys.exit(f"No prediction log at {log_path}. Send traffic to the API first (scripts/simulate_traffic.py).")
    cur = load_prediction_log(log_path, args.last_n)
    ref = ref.drop(columns=[c for c in mon.get("exclude_features", []) if c in ref.columns])

    report = drift_report(ref, cur, mon["psi_warn"], mon["psi_alert"])
    out_dir = Path(mon["report_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    n_alert = int((report["status"] == "ALERT").sum())
    summary = {
        "generated_at": stamp, "n_reference": len(ref), "n_current": len(cur),
        "n_alert": n_alert, "n_warn": int((report["status"] == "warn").sum()),
        "mean_score_reference": float(ref["score"].mean()) if "score" in ref else None,
        "mean_score_current": float(cur["score"].mean()) if "score" in cur else None,
        "features": report.to_dict(orient="records"),
    }
    (out_dir / f"drift_{stamp}.json").write_text(json.dumps(summary, indent=2))
    md = [f"# Drift report ({stamp} UTC)", "",
          f"Reference rows: {len(ref):,} | Current rows: {len(cur):,} | "
          f"Alerts: {n_alert} | Warnings: {summary['n_warn']}", "",
          "| feature | PSI | status |", "|---|---|---|"]
    md += [f"| {r.feature} | {r.psi:.4f} | {r.status} |" for r in report.itertuples()]
    (out_dir / f"drift_{stamp}.md").write_text("\n".join(md) + "\n")

    print(report.to_string(index=False))
    print(f"\nReport written to {out_dir}/drift_{stamp}.md")
    if n_alert:
        print(f"DRIFT ALERT: {n_alert} feature(s) above PSI {mon['psi_alert']}. Consider retraining.")
        sys.exit(1)
    print("No significant drift.")


if __name__ == "__main__":
    main()
