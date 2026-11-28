import numpy as np
import pandas as pd
import pytest

from fraud.data import time_split, validate
from fraud.evaluate import THRESHOLD_GRID, choose_threshold, cost_at_thresholds, evaluate
from fraud.monitoring import drift_report, psi_categorical, psi_numeric


def test_cost_matches_bruteforce():
    rng = np.random.default_rng(0)
    y = rng.random(500) < 0.05
    p = np.clip(y * 0.6 + rng.random(500) * 0.5, 0, 1)
    amounts = rng.uniform(1, 500, 500)
    costs = cost_at_thresholds(y, p, amounts, review_cost=5.0)
    for i in [0, 100, 500, len(THRESHOLD_GRID) - 1]:
        th = THRESHOLD_GRID[i]
        flagged = p >= th
        expected = amounts[y & ~flagged].sum() + 5.0 * flagged.sum()
        assert costs[i] == pytest.approx(expected)


def test_perfect_model_threshold():
    y = np.array([0] * 95 + [1] * 5)
    p = np.r_[np.full(95, 0.1), np.full(5, 0.9)]
    amounts = np.full(100, 100.0)
    th, _ = choose_threshold(y, p, amounts, review_cost=5.0)
    m = evaluate(y, p, amounts, th, 5.0)
    assert 0.1 < th <= 0.9
    assert m["recall"] == 1.0 and m["precision"] == 1.0


def test_psi_detects_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 5000)
    assert psi_numeric(ref, rng.normal(0, 1, 5000)) < 0.05
    assert psi_numeric(ref, rng.normal(1.5, 1, 5000)) > 0.2
    a = pd.Series(["x"] * 50 + ["y"] * 50)
    assert psi_categorical(a, a) == pytest.approx(0)
    assert psi_categorical(a, pd.Series(["x"] * 90 + ["y"] * 10)) > 0.2


def test_drift_report_flags_shifted_feature():
    rng = np.random.default_rng(2)
    ref = pd.DataFrame({"amount": rng.lognormal(3, 1, 3000), "hour": rng.integers(0, 24, 3000)})
    cur = ref.copy()
    cur["amount"] *= 3
    rep = drift_report(ref, cur).set_index("feature")
    assert rep.loc["amount", "status"] == "ALERT"
    assert rep.loc["hour", "status"] == "ok"


def test_time_split_is_chronological(small_df):
    tr, va, te = time_split(small_df, 0.15, 0.15)
    ts = small_df["timestamp"]
    assert ts.iloc[tr].max() <= ts.iloc[va].min()
    assert ts.iloc[va].max() <= ts.iloc[te].min()
    assert len(tr) + len(va) + len(te) == len(small_df)


def test_validate_rejects_bad_data(small_df):
    bad = small_df.copy()
    bad.loc[0, "amount"] = -5
    with pytest.raises(ValueError, match="non-positive amount"):
        validate(bad)
