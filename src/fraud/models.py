"""Model definitions: an interpretable baseline and a gradient-boosted model."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraud.features import CATEGORICAL_FEATURES


def build_baseline(columns: list[str], params: dict, seed: int = 42) -> Pipeline:
    """Logistic regression with class weights. Always train a simple baseline first:
    if the fancy model can't beat it clearly, the fancy model isn't worth it."""
    numeric = [c for c in columns if c not in CATEGORICAL_FEATURES]
    categorical = [c for c in columns if c in CATEGORICAL_FEATURES]
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    clf = LogisticRegression(C=params.get("C", 1.0), max_iter=params.get("max_iter", 2000),
                             class_weight="balanced", random_state=seed)
    return Pipeline([("pre", pre), ("clf", clf)])


def fit_lightgbm(X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray,
                 params: dict, seed: int = 42) -> lgb.LGBMClassifier:
    """LightGBM with early stopping on validation PR-AUC.

    Class imbalance is handled with scale_pos_weight (sqrt(neg/pos) by default -
    the full ratio tends to over-flag). Probabilities are therefore not calibrated,
    which is fine because we pick the decision threshold on validation data.
    """
    params = dict(params)
    early_stopping = params.pop("early_stopping_rounds", 100)
    if params.get("scale_pos_weight", "auto") == "auto":
        pos = max(int(y_train.sum()), 1)
        params["scale_pos_weight"] = float(np.sqrt((len(y_train) - pos) / pos))
    params["metric"] = "average_precision"
    model = lgb.LGBMClassifier(**params, random_state=seed, verbose=-1)
    model.fit(
        X_train, y_train,
        eval_X=X_val, eval_y=y_val,  # lightgbm>=4.7 API (replaces eval_set)
        callbacks=[lgb.early_stopping(early_stopping, first_metric_only=True, verbose=False)],
    )
    return model


def predict_proba(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]
