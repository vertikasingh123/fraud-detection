"""Explainability with SHAP values.

LightGBM computes exact TreeSHAP values natively (`pred_contrib=True`), so we use
that both for global plots and for per-transaction reasons in the API.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def shap_values(model, X: pd.DataFrame) -> np.ndarray:
    """SHAP values in log-odds space, shape (n, n_features). Bias column dropped."""
    contrib = model.booster_.predict(X, pred_contrib=True)
    return np.asarray(contrib)[:, :-1]


def top_reasons(model, X: pd.DataFrame, k: int = 3) -> list[list[dict]]:
    """Top-k features pushing each prediction towards fraud."""
    sv = shap_values(model, X)
    reasons = []
    for i in range(len(X)):
        idx = np.argsort(-sv[i])[:k]
        row = []
        for j in idx:
            if sv[i, j] <= 0:
                break
            val = X.iloc[i, j]
            row.append({
                "feature": X.columns[j],
                "value": None if pd.isna(val) else (val if isinstance(val, str) else round(float(val), 4)),
                "contribution": round(float(sv[i, j]), 4),
            })
        reasons.append(row)
    return reasons


def plot_shap_summary(model, X: pd.DataFrame, out_dir: Path, max_rows: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Save a SHAP beeswarm + bar chart; return mean |SHAP| per feature."""
    import shap

    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=seed)
    sv = shap_values(model, X)
    X_plot = X.copy()
    for c in X_plot.columns:
        if isinstance(X_plot[c].dtype, pd.CategoricalDtype):
            X_plot[c] = X_plot[c].cat.codes
    importance = (pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(sv).mean(axis=0)})
                  .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))

    shap.summary_plot(sv, X_plot, show=False, max_display=15)
    plt.title("SHAP summary (test sample)")
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png", dpi=130)
    plt.close("all")

    fig, ax = plt.subplots(figsize=(6, 5))
    top = importance.head(15)[::-1]
    ax.barh(top["feature"], top["mean_abs_shap"])
    ax.set(xlabel="mean |SHAP value| (log-odds)", title="Global feature importance")
    fig.tight_layout()
    fig.savefig(out_dir / "shap_importance.png", dpi=130)
    plt.close(fig)
    return importance
