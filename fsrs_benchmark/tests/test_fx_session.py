"""Tests for the "session" feature group (plan Phase 2, task 2.6): hand-computed values on a 12-row toy stream
(duration cap, same-day sums over three days, failure and success runs, the 10-row window), a 25-row all-failure
stream for the 20-row window, the past-only leak test on the toy stream and on real user 2001, alignment with the
base cache on user 8002, and a timing check on user 2001. Only train user 2001 and validation user 8002 are read."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fsrs_benchmark.srsb import features_x as X
from fsrs_benchmark.srsb import run_gbdt as R
from fsrs_benchmark.srsb import val_plus as V

NAN = np.nan
REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "anki10k"


def _raw(rows):
    """rows: (day_offset, rating, duration ms). Each row gets its own card (all first reviews)."""
    df = pd.DataFrame([(i + 1, d, r, 0, du, -1, -1) for i, (d, r, du) in enumerate(rows)],
                      columns=["card_id", "day_offset", "rating", "state", "duration",
                               "elapsed_seconds", "elapsed_days"])
    return df


def _stream(rows):
    return R.review_stream(_raw(rows), max_card_reviews=X.MAX_CARD_REVIEWS)


_TOY = [
    (0, 3, 1000),     # p1
    (0, 1, 70000),    # p2  duration capped at 60000
    (0, 3, 3000),     # p3
    (1, 2, 2000),     # p4
    (1, 1, 4000),     # p5
    (1, 1, 5000),     # p6
    (2, 3, 6000),     # p7
    (2, 4, 7000),     # p8
    (2, 3, 8000),     # p9
    (2, 1, 9000),     # p10
    (2, 3, 10000),    # p11
    (2, 3, 11000),    # p12
]

# Columns SESSION_COLS = dur_today_min, dur_last10_rel, fail_streak_user, succ_streak_user, fails_last20.
# dur_today_min: earlier same-day capped durations / 60000 (day 0: p2 gives 1000/60000 = 1/60, p3 gives 61/60;
#   day 2: 6000, 13000, 21000, 30000, 40000 ms). dur_last10_rel: 1.0 while all earlier rows fit in the window;
#   for p12 the last 10 earlier rows are p2..p11: (115000 - 1000)/10 = 11400 over mean 115000/11 -> 1254000/1150000.
# fail_streak_user(t) = run of failures ending at t-1; succ_streak_user likewise; fails_last20 = failures so far.
TOY_EXPECTED = np.array([
    [0, NAN, NAN, NAN, NAN],                 # p1
    [1 / 60, 1.0, 0, 1, 0],                  # p2
    [61 / 60, 1.0, 1, 0, 1],                 # p3
    [0, 1.0, 0, 1, 1],                       # p4
    [1 / 30, 1.0, 0, 2, 1],                  # p5
    [0.1, 1.0, 1, 0, 2],                     # p6
    [0, 1.0, 2, 0, 3],                       # p7
    [0.1, 1.0, 0, 1, 3],                     # p8
    [13 / 60, 1.0, 0, 2, 3],                 # p9
    [0.35, 1.0, 0, 3, 3],                    # p10
    [0.5, 1.0, 1, 0, 4],                     # p11
    [2 / 3, 1254000 / 1150000, 0, 1, 4],     # p12
])


def test_toy_values():
    stream = _stream(_TOY)
    assert list(stream.index) == list(range(1, 13))
    out = X._session(stream, None, None)
    assert list(out.columns) == X.SESSION_COLS and out.index.equals(stream.index)
    np.testing.assert_allclose(out.to_numpy(), TOY_EXPECTED, rtol=1e-12, equal_nan=True)


def test_window_of_20_failures():
    rows = [(0, 1, 1000)] * 25                         # 25 failures, same day, equal durations
    out = X._session(_stream(rows), None, None).to_numpy()
    t = np.arange(25)
    assert np.isnan(out[0, 2]) and np.isnan(out[0, 3]) and np.isnan(out[0, 4])
    np.testing.assert_allclose(out[1:, 2], t[1:])                  # run of failures ending at t-1 = t
    np.testing.assert_allclose(out[1:, 3], 0)                      # no successes
    np.testing.assert_allclose(out[1:, 4], np.minimum(20, t[1:]))  # failures among the last 20 earlier rows
    np.testing.assert_allclose(out[1:, 1], 1.0)                    # equal durations
    assert out[1, 0] == 1000 / 60000                               # same day, one earlier row


def test_toy_leak_free():
    X.assert_past_only(X._session, _stream(_TOY))


def test_leak_helper_catches_current_row_leak():
    def leaky(stream, cards, decks):
        out = X._session(stream, cards, decks)
        out["peek_next_rating"] = stream["rating"].shift(-1).to_numpy(float)   # the next row
        return out
    with pytest.raises(AssertionError):
        X.assert_past_only(leaky, _stream(_TOY))


def test_real_user_2001_leak_free():
    if not (DATA / "revlogs" / "user_id=2001" / "data.parquet").is_file():
        pytest.skip("local data for user 2001 not present")
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=2001" / "data.parquet")
    X.assert_past_only(X._session, R.review_stream(raw, X.MAX_CARD_REVIEWS))


def test_alignment_with_base_cache_8002(tmp_path):
    uid = 8002
    base_path = V.cache_dir_for(DATA) / f"u{uid}.npz"
    seq_path = DATA / "seq_cache" / f"u{uid}.npz"
    if not (base_path.is_file() and seq_path.is_file()):
        pytest.skip("base feature cache or seq cache not built locally")
    with np.load(base_path) as z:
        base_n = len(z["y"])
    got = X.user_group_table(uid, "session", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert got.shape == (base_n, len(X.group_columns("session")))
    assert got.dtype == np.float32
    np.testing.assert_array_equal(
        got, X.user_group_table(uid, "session", data_dir=DATA, cache_dir=tmp_path / "cache"))


def test_timing_user_2001(tmp_path):
    if not (DATA / "revlogs" / "user_id=2001" / "data.parquet").is_file():
        pytest.skip("local data for user 2001 not present")
    t0 = time.perf_counter()
    X.user_group_table(2001, "session", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert time.perf_counter() - t0 < 10.0
