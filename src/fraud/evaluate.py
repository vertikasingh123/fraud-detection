"""Evaluation: imbalance-aware metrics and business-cost threshold selection."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)

# Fine resolution at the low end too: with imbalance weighting the optimum can be small.
THRESHOLD_GRID = np.unique(np.r_[np.geomspace(1e-4, 0.01, 41), np.linspace(0.01, 0.99, 981)].round(6))


def cost_at_thresholds(y: np.ndarray, p: np.ndarray, amounts: np.ndarray, review_cost: float,
                       thresholds: np.ndarray = THRESHOLD_GRID) -> np.ndarray:
    """Total cost for each threshold.

    cost = amount of fraud we let through + review_cost * number of flagged txns
    Missing a $2,000 fraud costs far more than missing a $3 one, so the cost is
    amount-weighted - accuracy or F1 alone would ignore that.
    """
    y = np.asarray(y).astype(bool)
    order = np.argsort(-p)
    p_sorted, y_sorted, amt_sorted = p[order], y[order], amounts[order]
    total_fraud_amount = amounts[y].sum()
    caught_cum = np.r_[0.0, np.cumsum(np.where(y_sorted, amt_sorted, 0.0))]
    # number of txns with p >= threshold
    n_flagged = np.searchsorted(-p_sorted, -thresholds, side="right")
    return (total_fraud_amount - caught_cum[n_flagged]) + review_cost * n_flagged


def choose_threshold(y, p, amounts, review_cost: float) -> tuple[float, np.ndarray]:
    costs = cost_at_thresholds(y, p, amounts, review_cost)
    return float(THRESHOLD_GRID[int(np.argmin(costs))]), costs


def evaluate(y, p, amounts, threshold: float, review_cost: float) -> dict:
    y = np.asarray(y).astype(int)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fraud_amount = float(amounts[y == 1].sum())
    caught_amount = float(amounts[(y == 1) & (pred == 1)].sum())
    cost = (fraud_amount - caught_amount) + review_cost * int(pred.sum())
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "flag_rate": float(pred.mean()),
        "fraud_amount": fraud_amount,
        "fraud_amount_caught": caught_amount,
        "fraud_amount_caught_pct": caught_amount / fraud_amount if fraud_amount else 0.0,
        "total_cost": float(cost),
        "cost_without_model": fraud_amount,
        "savings": float(fraud_amount - cost),
        "n": int(len(y)),
        "fraud_rate": float(y.mean()),
    }


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_pr_curves(y, scores: dict[str, np.ndarray], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in scores.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, label=f"{name} (AP={average_precision_score(y, p):.3f})")
    ax.axhline(np.mean(y), ls="--", c="grey", label=f"random (AP={np.mean(y):.4f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (test set)", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_cost_curve(costs: np.ndarray, threshold: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogx(THRESHOLD_GRID, costs)  # log scale: the optimum is often a small threshold
    ax.axvline(threshold, ls="--", c="red", label=f"chosen threshold = {threshold:.4f}")
    ax.set(xlabel="Decision threshold (log scale)", ylabel="Total cost ($)",
           title="Business cost vs threshold (validation)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion(metrics: dict, path: Path) -> None:
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["legit", "fraud"], yticklabels=["legit", "fraud"],
           xlabel="Predicted", ylabel="Actual", title=f"Confusion matrix @ {metrics['threshold']:.3f}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
