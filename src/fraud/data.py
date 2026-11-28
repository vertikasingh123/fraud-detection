"""Data loading, synthetic data generation, validation and time-based splitting.

Every data source is mapped to one canonical schema (CANONICAL_COLUMNS) so the
rest of the pipeline never cares where the data came from.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CANONICAL_COLUMNS = [
    "transaction_id",
    "user_id",
    "timestamp",
    "amount",
    "merchant",
    "category",
    "lat",
    "long",
    "merch_lat",
    "merch_long",
    "city_pop",
    "dob",
    "gender",
    "is_fraud",
]

CATEGORIES = [
    "grocery_pos", "gas_transport", "home", "shopping_pos", "kids_pets",
    "shopping_net", "entertainment", "food_dining", "personal_care",
    "health_fitness", "misc_pos", "misc_net", "grocery_net", "travel",
]
# How common each category is for normal customers
LEGIT_CAT_P = np.array([14, 12, 11, 10, 9, 8, 8, 8, 7, 6, 4, 2, 1, 0.5])
# Fraudsters favour card-not-present and easily resold goods
FRAUD_CAT_P = np.array([10, 2, 2, 8, 1, 22, 2, 2, 2, 1, 6, 22, 8, 12])
# Typical spend multiplier per category
CAT_AMOUNT_MULT = np.array([1.0, 0.8, 1.2, 1.4, 0.9, 1.5, 0.9, 0.7, 0.6, 0.8, 1.0, 1.1, 0.9, 3.0])
# Normal customers mostly shop during the day
HOUR_P = np.array([1, 0.6, 0.4, 0.3, 0.3, 0.5, 1.5, 3, 4, 5, 5.5, 6, 6.5, 6, 5.5, 5.5, 6,
                   6.5, 7, 6.5, 5, 4, 3, 2])

MERCHANTS_PER_CATEGORY = 60
FAVOURITES_PER_USER = 4


# --------------------------------------------------------------------------- #
# Synthetic data
# --------------------------------------------------------------------------- #
def generate_synthetic(
    n_users: int = 1500,
    n_days: int = 90,
    start_date: str = "2025-01-01",
    avg_txn_per_day: float = 1.5,
    fraud_user_rate: float = 0.08,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic card transactions with injected fraud.

    Legit behaviour: daytime shopping, near home, at a few favourite merchants,
    with amounts around the customer's usual spend. Some noise is added (people
    travel, shop at night, try new places) so the problem is not trivially separable.

    Fraud behaviour: a card gets compromised at a random time, then a burst of
    transactions follows within hours. Often a small "card test" charge first,
    then larger amounts, at new merchants, far from home, often at night.
    """
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(start_date)

    # ---- customers ----
    users = pd.DataFrame({
        "user_id": [f"U{i:06d}" for i in range(n_users)],
        "lat": rng.uniform(26, 48, n_users),
        "long": rng.uniform(-122, -72, n_users),
        "city_pop": np.round(rng.lognormal(9.5, 1.8, n_users)).astype(int) + 100,
        "dob": start - pd.to_timedelta(rng.integers(18 * 365, 80 * 365, n_users), unit="D"),
        "gender": rng.choice(["M", "F"], n_users),
        "spend_scale": rng.lognormal(np.log(45), 0.5, n_users),
        "rate": rng.gamma(2.0, avg_txn_per_day / 2.0, n_users),
    })
    favourites = rng.integers(0, MERCHANTS_PER_CATEGORY, (n_users, FAVOURITES_PER_USER))

    # ---- legit transactions ----
    counts = rng.poisson(users["rate"].to_numpy() * n_days)
    uidx = np.repeat(np.arange(n_users), counts)
    n = len(uidx)
    day = rng.integers(0, n_days, n)
    hour = rng.choice(24, n, p=HOUR_P / HOUR_P.sum())
    secs = day * 86400 + hour * 3600 + rng.integers(0, 3600, n)
    cat = rng.choice(len(CATEGORIES), n, p=LEGIT_CAT_P / LEGIT_CAT_P.sum())
    use_fav = rng.random(n) < 0.85
    merch_k = np.where(use_fav, favourites[uidx, rng.integers(0, FAVOURITES_PER_USER, n)],
                       rng.integers(0, MERCHANTS_PER_CATEGORY, n))
    amount = users["spend_scale"].to_numpy()[uidx] * CAT_AMOUNT_MULT[cat] * rng.lognormal(0, 0.6, n)
    # Occasional legit big purchase
    big = rng.random(n) < 0.01
    amount[big] *= rng.uniform(4, 12, big.sum())
    # Legit travel: merchant far from home
    far = rng.random(n) < 0.03
    legit = _assemble(users, uidx, secs, cat, merch_k, amount, far, rng, start, is_fraud=0)

    # ---- fraud bursts ----
    fraud_users = rng.choice(n_users, int(n_users * fraud_user_rate), replace=False)
    burst_sizes = rng.integers(2, 11, len(fraud_users))
    f_uidx = np.repeat(fraud_users, burst_sizes)
    m = len(f_uidx)
    burst_start = rng.integers(0, n_days * 86400 - 86400, len(fraud_users))
    night = rng.random(len(fraud_users)) < 0.5
    # move ~half the bursts into the night
    burst_start = np.where(night, (burst_start // 86400) * 86400 + rng.integers(0, 5 * 3600, len(fraud_users)),
                           burst_start)
    gaps = rng.exponential(20 * 60, m)  # ~20 min between fraudulent txns
    pos_in_burst = np.concatenate([np.arange(k) for k in burst_sizes])
    burst_id = np.repeat(np.arange(len(fraud_users)), burst_sizes)
    offsets = pd.Series(gaps).groupby(burst_id).cumsum().to_numpy()
    f_secs = np.repeat(burst_start, burst_sizes) + offsets.astype(int)
    f_cat = rng.choice(len(CATEGORIES), m, p=FRAUD_CAT_P / FRAUD_CAT_P.sum())
    f_merch_k = np.where(rng.random(m) < 0.9, rng.integers(0, MERCHANTS_PER_CATEGORY, m),
                         favourites[f_uidx, 0])
    f_amount = rng.lognormal(np.log(280), 0.9, m)
    # ~25% of fraud looks like normal spend (hard cases)
    normalish = rng.random(m) < 0.25
    f_amount[normalish] = (users["spend_scale"].to_numpy()[f_uidx[normalish]]
                           * rng.lognormal(0, 0.6, normalish.sum()))
    # card-testing: first txn of ~40% of bursts is tiny
    card_test = (pos_in_burst == 0) & (rng.random(m) < 0.4)
    f_amount[card_test] = rng.uniform(1, 5, card_test.sum())
    f_far = rng.random(m) < 0.7
    fraud = _assemble(users, f_uidx, f_secs, f_cat, f_merch_k, f_amount, f_far, rng, start, is_fraud=1)

    df = pd.concat([legit, fraud], ignore_index=True)
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    df["transaction_id"] = [f"T{i:09d}" for i in range(len(df))]
    return df[CANONICAL_COLUMNS]


def _assemble(users, uidx, secs, cat, merch_k, amount, far, rng, start, is_fraud) -> pd.DataFrame:
    n = len(uidx)
    u = users.iloc[uidx].reset_index(drop=True)
    merch_lat = np.where(far, rng.uniform(26, 48, n), u["lat"].to_numpy() + rng.normal(0, 0.4, n))
    merch_long = np.where(far, rng.uniform(-122, -72, n), u["long"].to_numpy() + rng.normal(0, 0.4, n))
    cat_names = np.array(CATEGORIES)[cat]
    return pd.DataFrame({
        "user_id": u["user_id"],
        "timestamp": start + pd.to_timedelta(secs, unit="s"),
        "amount": np.round(np.maximum(amount, 0.5), 2),
        "merchant": [f"merchant_{c}_{k:02d}" for c, k in zip(cat_names, merch_k)],
        "category": cat_names,
        "lat": u["lat"],
        "long": u["long"],
        "merch_lat": merch_lat,
        "merch_long": merch_long,
        "city_pop": u["city_pop"],
        "dob": u["dob"],
        "gender": u["gender"],
        "is_fraud": is_fraud,
    })


# --------------------------------------------------------------------------- #
# Real data: Kaggle "Credit Card Transactions Fraud Detection Dataset"
# --------------------------------------------------------------------------- #
KAGGLE_COLUMN_MAP = {
    "trans_num": "transaction_id",
    "cc_num": "user_id",
    "trans_date_trans_time": "timestamp",
    "amt": "amount",
}


def load_kaggle(paths: list[str | Path]) -> pd.DataFrame:
    """Load fraudTrain.csv / fraudTest.csv and map them to the canonical schema."""
    frames = [pd.read_csv(p) for p in paths]
    df = pd.concat(frames, ignore_index=True).rename(columns=KAGGLE_COLUMN_MAP)
    df["user_id"] = df["user_id"].astype(str)
    df["merchant"] = df["merchant"].astype(str).str.replace("fraud_", "", regex=False)
    return df[CANONICAL_COLUMNS]


# --------------------------------------------------------------------------- #
# Loading, validation, splitting
# --------------------------------------------------------------------------- #
def load_transactions(cfg: dict) -> pd.DataFrame:
    """Load data according to config, validate it and sort it by time."""
    source = cfg["data"]["source"]
    if source == "synthetic":
        path = Path(cfg["data"]["synthetic_path"])
        if path.exists():
            df = pd.read_csv(path)
        else:
            df = generate_synthetic(**cfg["synthetic"], seed=cfg.get("seed", 42))
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=False)
    elif source == "kaggle":
        missing = [p for p in cfg["data"]["kaggle_paths"] if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(
                f"Kaggle data not found: {missing}. Download it (see data/README.md), "
                "or run on synthetic data with: python -m fraud.train --data-source synthetic")
        df = load_kaggle(cfg["data"]["kaggle_paths"])
    else:
        raise ValueError(f"Unknown data source: {source!r}")
    return prepare(df)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Fix dtypes, validate, and sort chronologically (stable)."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["dob"] = pd.to_datetime(df["dob"])
    df["user_id"] = df["user_id"].astype(str)
    df["transaction_id"] = df["transaction_id"].astype(str)
    df["amount"] = df["amount"].astype(float)
    df["is_fraud"] = df["is_fraud"].astype(int)
    validate(df)
    return df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)


def validate(df: pd.DataFrame) -> None:
    """Fail fast on bad data instead of silently training a bad model."""
    errors = []
    missing = set(CANONICAL_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    key_cols = ["transaction_id", "user_id", "timestamp", "amount", "category", "is_fraud"]
    nulls = df[key_cols].isna().sum()
    if nulls.any():
        errors.append(f"Nulls in key columns: {nulls[nulls > 0].to_dict()}")
    if (df["amount"] <= 0).any():
        errors.append(f"{(df['amount'] <= 0).sum()} rows with non-positive amount")
    if not set(df["is_fraud"].unique()) <= {0, 1}:
        errors.append("is_fraud must be 0/1")
    if df["transaction_id"].duplicated().any():
        errors.append(f"{df['transaction_id'].duplicated().sum()} duplicate transaction_ids")
    if df["is_fraud"].sum() == 0:
        errors.append("No fraud examples in data")
    if errors:
        raise ValueError("Data validation failed:\n  - " + "\n  - ".join(errors))


def time_split(df: pd.DataFrame, val_frac: float, test_frac: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split chronologically: train (oldest) | val | test (newest).

    A random split would leak the future into training (e.g. the model sees the
    rest of a fraud burst) and give over-optimistic scores.
    """
    ts = df["timestamp"]
    t_val = ts.quantile(1 - val_frac - test_frac)
    t_test = ts.quantile(1 - test_frac)
    train_idx = np.flatnonzero(ts < t_val)
    val_idx = np.flatnonzero((ts >= t_val) & (ts < t_test))
    test_idx = np.flatnonzero(ts >= t_test)
    return train_idx, val_idx, test_idx
