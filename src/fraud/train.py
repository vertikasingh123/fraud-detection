"""Training pipeline.

    python -m fraud.train                 # uses configs/config.yaml
    python -m fraud.train --config my.yaml

Steps: load + validate data -> features -> time split -> baseline + LightGBM ->
pick best on validation PR-AUC -> choose cost-optimal threshold on validation ->
final report on untouched test set -> plots + SHAP -> save artifacts -> MLflow.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud import __version__
from fraud.config import load_config
from fraud.data import load_transactions, time_split
from fraud.evaluate import choose_threshold, evaluate, plot_confusion, plot_cost_curve, plot_pr_curves
from fraud.explain import plot_shap_summary
from fraud.features import FeatureStore, build_features, feature_columns, fit_categories, to_model_frame
from fraud.models import build_baseline, fit_lightgbm, predict_proba

log = logging.getLogger("fraud.train")


def run(cfg: dict) -> dict:
    t0 = time.time()
    seed = cfg.get("seed", 42)
    windows = cfg["features"]["windows"]
    review_cost = cfg["threshold"]["review_cost"]
    out = Path(cfg["artifacts_dir"])
    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    # ---- data ----
    df = load_transactions(cfg)
    log.info("Loaded %s transactions, %s users, fraud rate %.3f%%",
             f"{len(df):,}", f"{df['user_id'].nunique():,}", 100 * df["is_fraud"].mean())

    # ---- features (computed on the full timeline; each row only sees its past) ----
    feats = build_features(df, windows)
    columns = feature_columns(windows)
    y = df["is_fraud"].to_numpy()
    amounts = df["amount"].to_numpy()

    tr, va, te = time_split(df, cfg["split"]["val_frac"], cfg["split"]["test_frac"])
    for name, idx in [("train", tr), ("val", va), ("test", te)]:
        log.info("%-5s %8s rows  %4d frauds  %s -> %s", name, f"{len(idx):,}", y[idx].sum(),
                 df["timestamp"].iloc[idx[0]].date(), df["timestamp"].iloc[idx[-1]].date())

    categories = fit_categories(feats.iloc[tr])
    X = to_model_frame(feats, columns, categories)
    X_tr, X_va, X_te = X.iloc[tr], X.iloc[va], X.iloc[te]

    # ---- models ----
    log.info("Training baseline (logistic regression)...")
    baseline = build_baseline(columns, cfg["model"]["baseline"], seed).fit(X_tr, y[tr])
    log.info("Training LightGBM...")
    lgbm = fit_lightgbm(X_tr, y[tr], X_va, y[va], cfg["model"]["lightgbm"], seed)
    log.info("LightGBM best iteration: %s", lgbm.best_iteration_)

    results = {}
    for name, model in [("logistic_regression", baseline), ("lightgbm", lgbm)]:
        p_va, p_te = predict_proba(model, X_va), predict_proba(model, X_te)
        thr, costs = choose_threshold(y[va], p_va, amounts[va], review_cost)
        results[name] = {
            "model": model, "threshold": thr, "costs": costs, "p_te": p_te,
            "val": evaluate(y[va], p_va, amounts[va], thr, review_cost),
            "test": evaluate(y[te], p_te, amounts[te], thr, review_cost),
        }
        log.info("%-20s val PR-AUC %.4f | test PR-AUC %.4f  recall %.3f  precision %.3f  @thr %.3f",
                 name, results[name]["val"]["pr_auc"], results[name]["test"]["pr_auc"],
                 results[name]["test"]["recall"], results[name]["test"]["precision"], thr)

    # Model selection uses VALIDATION only; the test set is just for reporting.
    best_name = max(results, key=lambda k: results[k]["val"]["pr_auc"])
    best = results[best_name]
    log.info("Selected model: %s", best_name)

    # ---- plots ----
    plot_pr_curves(y[te], {k: v["p_te"] for k, v in results.items()}, plots / "pr_curve.png")
    plot_cost_curve(best["costs"], best["threshold"], plots / "cost_vs_threshold.png")
    plot_confusion(best["test"], plots / "confusion_matrix.png")
    importance = None
    if best_name == "lightgbm":
        importance = plot_shap_summary(best["model"], X_te, plots, seed=seed)
        importance.to_csv(out / "feature_importance.csv", index=False)

    # ---- artifacts ----
    model_version = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    bundle = {
        "model": best["model"],
        "model_name": best_name,
        "model_version": model_version,
        "threshold": best["threshold"],
        "feature_columns": columns,
        "categories": categories,
        "windows": windows,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "package_version": __version__,
        "test_metrics": best["test"],
    }
    joblib.dump(bundle, out / "model.joblib")

    # Online feature store seeded with all history before the test period,
    # i.e. "what production would know on deployment day".
    store = FeatureStore.from_history(df.iloc[np.r_[tr, va]], windows)
    joblib.dump(store, out / "feature_store.joblib")

    # Reference data for drift monitoring (validation period + model scores)
    ref = feats.iloc[va].copy()
    ref["score"] = predict_proba(best["model"], X_va)
    ref.to_csv(out / "reference_features.csv", index=False)

    # Test-period raw transactions to replay against the API (simulates live traffic)
    replay_path = Path(cfg["data"]["replay_path"])
    replay_path.parent.mkdir(parents=True, exist_ok=True)
    df.iloc[te].to_csv(replay_path, index=False)

    metrics = {
        "selected_model": best_name,
        "model_version": model_version,
        "threshold": best["threshold"],
        "models": {k: {"val": v["val"], "test": v["test"]} for k, v in results.items()},
        "data": {"n_rows": int(len(df)), "n_users": int(df["user_id"].nunique()),
                 "fraud_rate": float(y.mean()), "source": cfg["data"]["source"]},
        "train_seconds": round(time.time() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    if cfg.get("mlflow", {}).get("enabled", False):
        _log_mlflow(cfg, results, best_name, bundle, out)

    _print_summary(metrics)
    return metrics


def _log_mlflow(cfg: dict, results: dict, best_name: str, bundle: dict, out: Path) -> None:
    import mlflow

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    with mlflow.start_run(run_name=f"{best_name}-{bundle['model_version']}"):
        mlflow.set_tags({"selected_model": best_name, "data_source": cfg["data"]["source"],
                         "model_version": bundle["model_version"]})
        mlflow.log_params({f"lgbm.{k}": v for k, v in cfg["model"]["lightgbm"].items()})
        mlflow.log_params({"review_cost": cfg["threshold"]["review_cost"],
                           "lgbm.best_iteration": results["lightgbm"]["model"].best_iteration_,
                           "threshold": bundle["threshold"],
                           "n_features": len(bundle["feature_columns"])})
        for name, r in results.items():
            for split in ("val", "test"):
                for metric in ("pr_auc", "roc_auc", "precision", "recall", "f1", "savings"):
                    mlflow.log_metric(f"{name}.{split}.{metric}", r[split][metric])
        mlflow.log_artifacts(str(out / "plots"), artifact_path="plots")
        mlflow.log_artifact(str(out / "metrics.json"))
        mlflow.log_artifact(str(out / "model.joblib"), artifact_path="model")
    log.info("Logged run to MLflow (%s)", cfg["mlflow"]["tracking_uri"])


def _print_summary(m: dict) -> None:
    best = m["models"][m["selected_model"]]["test"]
    print("\n" + "=" * 62)
    print(f" Selected model : {m['selected_model']}  (v{m['model_version']})")
    print(f" Threshold      : {m['threshold']:.3f}  (cost-optimal on validation)")
    print("-" * 62)
    print(f" {'model':<22}{'PR-AUC':>9}{'ROC-AUC':>9}{'Prec':>8}{'Recall':>8}")
    for name, r in m["models"].items():
        t = r["test"]
        print(f" {name:<22}{t['pr_auc']:>9.4f}{t['roc_auc']:>9.4f}{t['precision']:>8.3f}{t['recall']:>8.3f}")
    print("-" * 62)
    print(f" Test fraud $ caught : ${best['fraud_amount_caught']:,.0f} of ${best['fraud_amount']:,.0f}"
          f" ({100 * best['fraud_amount_caught_pct']:.1f}%)")
    print(f" Flag rate           : {100 * best['flag_rate']:.2f}% of transactions")
    print(f" Net savings vs none : ${best['savings']:,.0f}")
    print("=" * 62 + "\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="Train the fraud detection model")
    ap.add_argument("--config", default=None, help="Path to config YAML")
    ap.add_argument("--no-mlflow", action="store_true", help="Skip MLflow logging")
    ap.add_argument("--data-source", choices=["kaggle", "synthetic"], default=None,
                    help="Override data.source from the config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.data_source:
        cfg["data"]["source"] = args.data_source
    if args.no_mlflow:
        cfg["mlflow"]["enabled"] = False
    run(cfg)


if __name__ == "__main__":
    pd.set_option("display.width", 120)
    main()
