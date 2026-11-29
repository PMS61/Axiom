"""Tests for the "weekday" feature group (plan Phase 2, task 2.5): hand-computed values on a 10-row toy stream whose
first day is 3 (so weekdays are offsets from day 3), the past-only leak test on the toy stream and on real user
2001, alignment with the base cache on user 8002, and a timing check on user 2001. Only train user 2001 and
validation user 8002 are read."""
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


def _raw_toy():
    """10 reviews in time order. Columns: card_id, day_offset, rating, state, duration (ms), elapsed_seconds,
    elapsed_days. The user's first day is 3. Scored-like rows: non-first with elapsed_days >= 1 (p3, p4, p6, p7, p9)."""
    rows = [
        (1, 3, 3, 0, 1000, -1, -1),        # p1  first, d0
        (2, 3, 1, 0, 1000, -1, -1),        # p2  first, d0
        (1, 4, 3, 1, 1000, 86400, 1),      # p3  scored-like, d1, y1
        (2, 4, 1, 1, 1000, 86400, 1),      # p4  scored-like, d1, y0
        (3, 10, 3, 0, 1000, -1, -1),       # p5  first, d0
        (1, 10, 3, 1, 1000, 518400, 6),    # p6  scored-like, d0, y1
        (2, 11, 3, 1, 1000, 604800, 7),    # p7  scored-like, d1, y1
        (4, 17, 3, 0, 1000, -1, -1),       # p8  first, d0
        (3, 17, 3, 1, 1000, 604800, 7),    # p9  scored-like, d0, y1
        (4, 17, 3, 1, 1000, 0, 0),         # p10 same-day second review (el 0): not scored-like, d0
    ]
    return pd.DataFrame(rows, columns=["card_id", "day_offset", "rating", "state", "duration",
                                       "elapsed_seconds", "elapsed_days"])


def _toy_stream():
    return R.review_stream(_raw_toy(), max_card_reviews=X.MAX_CARD_REVIEWS)


# Columns WEEKDAY_COLS = dow, dow_rate, dow_n. Derivations (earlier rows only):
#  p1, p2: no earlier scored-like rows: u = 0.9, rate = (0 + 1.8)/2 = 0.9, n = 0.
#  p3 (d1): none earlier -> 0.9, n 0.       p4 (d1): earlier p3 (d1, y1): n 1, s 1, u = 1 -> (1+2)/3 = 1.
#  p5 (d0, first): earlier p3, p4 (d1 only): n 0, u = 1/2 -> (0+1)/2 = 0.5.
#  p6 (d0): earlier p3, p4: n 0, u = 1/2 -> 0.5.
#  p7 (d1): earlier p3 (y1), p4 (y0), p6 (d0, y1): n 2 (p3, p4), s 1, u = 2/3 -> (1 + 4/3)/4 = 7/12.
#  p8 (d0, first): earlier p6 (d0, y1), p3, p4, p7: n 1, s 1, u = 3/4 -> (1 + 1.5)/3 = 5/6.
#  p9 (d0): same earlier set as p8 (p8 is first, so not scored-like): n 1, s 1, u 3/4 -> 5/6.
#  p10 (d0, el 0): earlier p6 (y1), p9 (y1) with d0: n 2, s 2; u = 4/5 -> (2 + 1.6)/4 = 0.9. p10 itself is not added.
TOY_EXPECTED = np.array([
    [0, 0.9, 0],
    [0, 0.9, 0],
    [1, 0.9, 0],
    [1, 1.0, 1],
    [0, 0.5, 0],
    [0, 0.5, 0],
    [1, 7 / 12, 2],
    [0, 5 / 6, 1],
    [0, 5 / 6, 1],
    [0, 0.9, 2],
])


def test_toy_values():
    stream = _toy_stream()
    assert list(stream.index) == list(range(1, 11))
    out = X._weekday(stream, None, None)
    assert list(out.columns) == X.WEEKDAY_COLS and out.index.equals(stream.index)
    np.testing.assert_allclose(out.to_numpy(), TOY_EXPECTED, rtol=1e-12, equal_nan=True)


def test_toy_leak_free():
    X.assert_past_only(X._weekday, _toy_stream())


def test_leak_helper_catches_current_row_leak():
    def leaky(stream, cards, decks):
        out = X._weekday(stream, cards, decks)
        out["peek_next_y"] = stream["y"].shift(-1).to_numpy(float)     # the next row's outcome
        return out
    with pytest.raises(AssertionError):
        X.assert_past_only(leaky, _toy_stream())


def test_real_user_2001_leak_free():
    if not (DATA / "revlogs" / "user_id=2001" / "data.parquet").is_file():
        pytest.skip("local data for user 2001 not present")
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=2001" / "data.parquet")
    X.assert_past_only(X._weekday, R.review_stream(raw, X.MAX_CARD_REVIEWS))


def test_alignment_with_base_cache_8002(tmp_path):
    uid = 8002
    base_path = V.cache_dir_for(DATA) / f"u{uid}.npz"
    seq_path = DATA / "seq_cache" / f"u{uid}.npz"
    if not (base_path.is_file() and seq_path.is_file()):
        pytest.skip("base feature cache or seq cache not built locally")
    with np.load(base_path) as z:
        base_n = len(z["y"])
    got = X.user_group_table(uid, "weekday", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert got.shape == (base_n, len(X.group_columns("weekday")))
    assert got.dtype == np.float32
    np.testing.assert_array_equal(
        got, X.user_group_table(uid, "weekday", data_dir=DATA, cache_dir=tmp_path / "cache"))


def test_timing_user_2001(tmp_path):
    if not (DATA / "revlogs" / "user_id=2001" / "data.parquet").is_file():
        pytest.skip("local data for user 2001 not present")
    t0 = time.perf_counter()
    X.user_group_table(2001, "weekday", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert time.perf_counter() - t0 < 10.0
