import numpy as np
import pandas as pd

from fraud.features import (
    DEFAULT_WINDOWS,
    FeatureStore,
    build_features,
    feature_columns,
    history_features,
    to_seconds,
)


def _online_features(df: pd.DataFrame, store: FeatureStore) -> pd.DataFrame:
    secs = to_seconds(df["timestamp"])
    rows = []
    for i, r in enumerate(df.itertuples()):
        args = (r.user_id, secs[i], r.amount, r.merchant, r.category)
        rows.append(store.history_features(*args))
        store.update(*args)
    return pd.DataFrame(rows, index=df.index)


def test_offline_online_parity(small_df):
    """Training features and serving features must be identical (no train/serve skew)."""
    offline = history_features(small_df)
    online = _online_features(small_df, FeatureStore())[offline.columns]
    np.testing.assert_allclose(offline.to_numpy(float), online.to_numpy(float), rtol=1e-9, equal_nan=True)


def test_seeded_store_matches_offline(small_df):
    """A store seeded from history must produce the same features for the later period."""
    cut = len(small_df) // 2
    offline = history_features(small_df).iloc[cut:]
    store = FeatureStore.from_history(small_df.iloc[:cut])
    online = _online_features(small_df.iloc[cut:], store)[offline.columns]
    np.testing.assert_allclose(offline.to_numpy(float), online.to_numpy(float), rtol=1e-9, equal_nan=True)


def test_no_future_leakage(small_df):
    """Changing a future transaction must not change features of earlier transactions."""
    cut = len(small_df) // 2
    before = history_features(small_df).iloc[:cut]
    tampered = small_df.copy()
    tampered.loc[cut:, "amount"] *= 100
    after = history_features(tampered).iloc[:cut]
    pd.testing.assert_frame_equal(before, after)


def test_first_transaction_has_empty_history(small_df):
    feats = history_features(small_df)
    first = small_df.groupby("user_id").head(1).index
    assert (feats.loc[first, "user_prior_txn_count"] == 0).all()
    assert (feats.loc[first, "user_txn_count_24h"] == 0).all()
    assert feats.loc[first, "secs_since_last_txn"].isna().all()
    assert (feats.loc[first, "is_new_merchant"] == 1).all()


def test_build_features_columns(small_df):
    feats = build_features(small_df)
    assert list(feats.columns) == feature_columns(DEFAULT_WINDOWS)
    assert len(feats) == len(small_df)
    assert feats["distance_km"].ge(0).all()
