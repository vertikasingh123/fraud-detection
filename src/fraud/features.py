"""Feature engineering, offline (batch) and online (real-time).

Two kinds of features:
  * transaction features - depend only on the transaction itself (amount, hour,
    distance from home...). One function serves both training and the API.
  * history features - depend on the customer's *past* transactions (velocity,
    deviation from usual spend, new merchant...). These are computed:
      - offline with vectorised numpy for training (`history_features`)
      - online with an in-memory FeatureStore for serving (`FeatureStore`)
    Both implement exactly the same definition; tests/test_features.py checks
    they agree, which is how we guard against training/serving skew.

Leakage rule: a transaction's features only use strictly earlier information.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DEFAULT_WINDOWS = {"1h": 3600, "24h": 86400, "7d": 604800}
SUM_WINDOWS = ("1h", "24h")

TRANSACTION_FEATURES = [
    "amount", "log_amount", "hour", "day_of_week", "is_night",
    "age", "log_city_pop", "distance_km",
]
CATEGORICAL_FEATURES = ["category", "gender"]


def history_feature_names(windows: dict[str, int]) -> list[str]:
    names = [f"user_txn_count_{w}" for w in windows]
    names += [f"user_amount_sum_{w}" for w in windows if w in SUM_WINDOWS]
    names += ["user_prior_txn_count", "amount_to_user_mean", "secs_since_last_txn",
              "is_new_merchant", "is_new_category"]
    return names


# Computed (the store needs it for the running mean) but NOT fed to the model:
# a lifetime counter only grows over time, so it is non-stationary. Drift monitoring
# on the real data flagged it immediately (PSI > 3 on undrifted traffic).
EXCLUDED_FROM_MODEL = {"user_prior_txn_count"}


def feature_columns(windows: dict[str, int]) -> list[str]:
    cols = TRANSACTION_FEATURES + history_feature_names(windows) + CATEGORICAL_FEATURES
    return [c for c in cols if c not in EXCLUDED_FROM_MODEL]


# --------------------------------------------------------------------------- #
# Transaction-level features (shared by training and serving)
# --------------------------------------------------------------------------- #
def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = df["timestamp"]
    out = pd.DataFrame(index=df.index)
    out["amount"] = df["amount"].astype(float)
    out["log_amount"] = np.log1p(out["amount"])
    out["hour"] = ts.dt.hour.astype(int)
    out["day_of_week"] = ts.dt.dayofweek.astype(int)
    out["is_night"] = ((out["hour"] < 6) | (out["hour"] >= 22)).astype(int)
    out["age"] = (ts - df["dob"]).dt.days / 365.25
    out["log_city_pop"] = np.log1p(df["city_pop"].astype(float))
    out["distance_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])
    out["category"] = df["category"].astype(str)
    out["gender"] = df["gender"].astype(str)
    return out


def to_seconds(ts: pd.Series) -> np.ndarray:
    return (ts - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy()


# --------------------------------------------------------------------------- #
# History features - offline / batch
# --------------------------------------------------------------------------- #
def history_features(df: pd.DataFrame, windows: dict[str, int] = DEFAULT_WINDOWS) -> pd.DataFrame:
    """Per-user behavioural features using only earlier transactions.

    `df` must be sorted by timestamp (stable). Rolling windows cover [t - w, t),
    i.e. transactions at exactly the same timestamp are not counted.
    """
    s = df.sort_values(["user_id", "timestamp"], kind="mergesort")
    user = s["user_id"].to_numpy()
    t = to_seconds(s["timestamp"])
    amt = s["amount"].to_numpy(dtype=float)
    n = len(s)

    out = {name: np.zeros(n) for name in history_feature_names(windows)}
    out["amount_to_user_mean"] = np.full(n, np.nan)
    out["secs_since_last_txn"] = np.full(n, np.nan)

    if n:
        bounds = np.flatnonzero(user[1:] != user[:-1]) + 1
        starts, ends = np.r_[0, bounds], np.r_[bounds, n]
        for a, b in zip(starts, ends):
            tt, aa = t[a:b], amt[a:b]
            csum = np.r_[0.0, np.cumsum(aa)]
            right = np.searchsorted(tt, tt, side="left")  # exclude same-timestamp txns
            for name, w in windows.items():
                left = np.searchsorted(tt, tt - w, side="left")
                out[f"user_txn_count_{name}"][a:b] = right - left
                if name in SUM_WINDOWS:
                    out[f"user_amount_sum_{name}"][a:b] = csum[right] - csum[left]
            k = np.arange(b - a)
            out["user_prior_txn_count"][a:b] = k
            with np.errstate(divide="ignore", invalid="ignore"):
                prior_mean = csum[k] / k
                out["amount_to_user_mean"][a:b] = np.where(k > 0, aa / prior_mean, np.nan)
            out["secs_since_last_txn"][a:b] = np.r_[np.nan, np.diff(tt)]

    out["is_new_merchant"] = (s.groupby(["user_id", "merchant"], sort=False).cumcount() == 0).to_numpy().astype(int)
    out["is_new_category"] = (s.groupby(["user_id", "category"], sort=False).cumcount() == 0).to_numpy().astype(int)

    res = pd.DataFrame(out, index=s.index)
    return res.loc[df.index]


def build_features(df: pd.DataFrame, windows: dict[str, int] = DEFAULT_WINDOWS) -> pd.DataFrame:
    """All model features for a batch of transactions (sorted by time)."""
    feats = pd.concat([transaction_features(df), history_features(df, windows)], axis=1)
    return feats[feature_columns(windows)]


# --------------------------------------------------------------------------- #
# Model input frame (consistent dtypes / category levels everywhere)
# --------------------------------------------------------------------------- #
def fit_categories(feats: pd.DataFrame) -> dict[str, list[str]]:
    """Learn categorical levels from TRAINING data only."""
    return {c: sorted(feats[c].astype(str).unique().tolist()) for c in CATEGORICAL_FEATURES}


def to_model_frame(feats: pd.DataFrame, columns: list[str], categories: dict[str, list[str]]) -> pd.DataFrame:
    X = feats[columns].copy()
    for c in columns:
        if c in CATEGORICAL_FEATURES:
            # unseen levels become NaN, which both models handle
            X[c] = pd.Categorical(X[c].astype(str), categories=categories[c])
        else:
            X[c] = X[c].astype(float)
    return X


# --------------------------------------------------------------------------- #
# History features - online / real-time
# --------------------------------------------------------------------------- #
@dataclass
class UserState:
    times: deque = field(default_factory=deque)
    amounts: deque = field(default_factory=deque)
    total_count: int = 0
    total_amount: float = 0.0
    last_ts: float | None = None
    merchants: set = field(default_factory=set)
    categories: set = field(default_factory=set)


class FeatureStore:
    """Minimal in-memory online feature store keyed by user_id.

    In production this would be Redis/DynamoDB/Feast; the interface is the same:
    `get features for this txn` -> score -> `update with this txn`.
    Assumes transactions arrive roughly in time order.
    """

    def __init__(self, windows: dict[str, int] = DEFAULT_WINDOWS):
        self.windows = dict(windows)
        self.max_window = max(self.windows.values())
        self.users: dict[str, UserState] = {}

    def __len__(self) -> int:
        return len(self.users)

    def history_features(self, user_id: str, ts: float, amount: float, merchant: str, category: str) -> dict:
        st = self.users.get(user_id)
        feats: dict[str, float] = {}
        if st is None:
            for name in self.windows:
                feats[f"user_txn_count_{name}"] = 0
                if name in SUM_WINDOWS:
                    feats[f"user_amount_sum_{name}"] = 0.0
            feats.update(user_prior_txn_count=0, amount_to_user_mean=np.nan,
                         secs_since_last_txn=np.nan, is_new_merchant=1, is_new_category=1)
            return feats

        times = np.fromiter(st.times, dtype=float, count=len(st.times))
        amts = np.fromiter(st.amounts, dtype=float, count=len(st.amounts))
        before = times < ts
        for name, w in self.windows.items():
            mask = before & (times >= ts - w)
            feats[f"user_txn_count_{name}"] = int(mask.sum())
            if name in SUM_WINDOWS:
                feats[f"user_amount_sum_{name}"] = float(amts[mask].sum())
        feats["user_prior_txn_count"] = st.total_count
        feats["amount_to_user_mean"] = (amount / (st.total_amount / st.total_count)
                                        if st.total_count else np.nan)
        feats["secs_since_last_txn"] = ts - st.last_ts if st.last_ts is not None else np.nan
        feats["is_new_merchant"] = int(merchant not in st.merchants)
        feats["is_new_category"] = int(category not in st.categories)
        return feats

    def update(self, user_id: str, ts: float, amount: float, merchant: str, category: str) -> None:
        st = self.users.setdefault(user_id, UserState())
        st.times.append(ts)
        st.amounts.append(amount)
        while st.times and st.times[0] < ts - self.max_window:
            st.times.popleft()
            st.amounts.popleft()
        st.total_count += 1
        st.total_amount += amount
        st.last_ts = ts
        st.merchants.add(merchant)
        st.categories.add(category)

    @classmethod
    def from_history(cls, df: pd.DataFrame, windows: dict[str, int] = DEFAULT_WINDOWS) -> FeatureStore:
        """Seed the store from historical transactions (e.g. everything up to deployment)."""
        store = cls(windows)
        if df.empty:
            return store
        t_all = to_seconds(df["timestamp"])
        horizon = t_all.max() - store.max_window
        tmp = df.assign(_t=t_all).sort_values(["user_id", "_t"], kind="mergesort")
        for uid, g in tmp.groupby("user_id", sort=False):
            recent = g[g["_t"] >= horizon]
            store.users[str(uid)] = UserState(
                times=deque(recent["_t"].tolist()),
                amounts=deque(recent["amount"].astype(float).tolist()),
                total_count=len(g),
                total_amount=float(g["amount"].sum()),
                last_ts=float(g["_t"].iloc[-1]),
                merchants=set(g["merchant"].astype(str)),
                categories=set(g["category"].astype(str)),
            )
        return store
