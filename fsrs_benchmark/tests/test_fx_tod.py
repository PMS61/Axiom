"""Tests for the "tod" feature group (plan Phase 2, task 2.3): hand-computed values on a toy stream (first reviews,
a same-day review, an invalid elapsed_seconds row that must not enter the cumulative sum), the past-only leak test
on the toy stream and on real user 2001, alignment with the base cache on user 8002, and a timing check on user 2001.
Only train user 2001 and validation user 8002 are read."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fsrs_benchmark.srsb import features_x as X
from fsrs_benchmark.srsb import run_gbdt as R

NAN = np.nan
REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "anki10k"


def _raw_toy():
    """9 reviews in time order. Columns: card_id, day_offset, rating, state, duration (ms), elapsed_seconds,
    elapsed_days. Card 1: rows r1, r3, r5, r8, r9. Card 2: rows r2, r4, r6 (es = -1), r7."""
    rows = [
        (1, 0, 3, 0, 1000, -1, -1),          # r1  card1 first
        (2, 0, 1, 0, 1000, -1, -1),          # r2  card2 first
        (1, 1, 3, 1, 1000, 129600, 1),       # r3  card1: es 1.5 days -> time of day 12:00
        (2, 2, 3, 1, 1000, 194400, 2),       # r4  card2: es 2.25 days -> time of day 06:00
        (1, 3, 2, 1, 1000, 172800, 2),       # r5  card1: es 2 days -> time of day 00:00
        (2, 3, 1, 1, 1000, -1, 1),           # r6  card2: invalid es (-1), must be NaN and add 0 to the cum
        (2, 5, 3, 1, 1000, 324000, 3),       # r7  card2: es 3.75 days -> 18:00; cum excludes r6 -> 00:00
        (1, 9, 1, 1, 1000, 518400, 6),       # r8  card1: es 6 days -> 00:00
        (1, 9, 3, 1, 1000, 3600, 0),         # r9  card1 same-day review: es 1 hour, el 0
    ]
    return pd.DataFrame(rows, columns=["card_id", "day_offset", "rating", "state", "duration",
                                       "elapsed_seconds", "elapsed_days"])


def _toy_stream():
    return R.review_stream(_raw_toy(), max_card_reviews=X.MAX_CARD_REVIEWS)


_S = np.sin(np.pi / 12)      # 1 hour = pi/12 of the day
_C = np.cos(np.pi / 12)

# Columns TOD_COLS = tod_shift_sin, tod_shift_cos, tod_cum_sin, tod_cum_cos, es_minus_days. Derivations:
#  r3: es 129600 -> 43200 s into the day: angle pi (0, -1); cum = 129600 -> same; es/86400 - 1 = 0.5.
#  r4: es 194400 -> 21600 s: angle pi/2 (1, 0); cum = 194400 -> same; 2.25 - 2 = 0.25.
#  r5: es 172800 -> 0 s: (0, 1); cum = 129600 + 172800 = 302400 -> 43200 s: (0, -1); 2 - 2 = 0.
#  r6: es -1 on a non-first review: all NaN.
#  r7: es 324000 -> 64800 s: (-1, 0); cum = 194400 + 324000 = 518400 -> 0 s: (0, 1); 3.75 - 3 = 0.75.
#  r8: es 518400 -> 0 s: (0, 1); cum = 820800 -> 43200 s: (0, -1); 6 - 6 = 0.
#  r9: es 3600 -> 1 h: (sin pi/12, cos pi/12); cum = 824400 -> 46800 s: (-sin pi/12, -cos pi/12); 1/24.
TOY_EXPECTED = np.array([
    [NAN, NAN, NAN, NAN, NAN],           # r1 first review of card 1
    [NAN, NAN, NAN, NAN, NAN],           # r2 first review of card 2
    [0, -1, 0, -1, 0.5],                 # r3
    [1, 0, 1, 0, 0.25],                  # r4
    [0, 1, 0, -1, 0],                    # r5
    [NAN, NAN, NAN, NAN, NAN],           # r6 invalid elapsed_seconds
    [-1, 0, 0, 1, 0.75],                 # r7
    [0, 1, 0, -1, 0],                    # r8
    [_S, _C, -_S, -_C, 1 / 24],          # r9
])


def test_toy_values():
    stream = _toy_stream()
    assert list(stream.index) == list(range(1, 10))
    out = X._tod(stream, None, None)
    assert list(out.columns) == X.TOD_COLS and out.index.equals(stream.index)
    np.testing.assert_allclose(out.to_numpy(), TOY_EXPECTED, rtol=1e-9, atol=1e-12, equal_nan=True)


def test_toy_leak_free():
    X.assert_past_only(X._tod, _toy_stream())


def test_leak_helper_catches_current_row_leak():
    def leaky(stream, cards, decks):
        out = X._tod(stream, cards, decks)
        out["peek_next_es"] = stream["elapsed_seconds"].shift(-1).to_numpy(float)   # uses the next row
        return out
    with pytest.raises(AssertionError):
        X.assert_past_only(leaky, _toy_stream())


def test_real_user_2001_leak_free():
    if not (DATA / "revlogs" / "user_id=2001" / "data.parquet").is_file():
        pytest.skip("local data for user 2001 not present")
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=2001" / "data.parquet")
    X.assert_past_only(X._tod, R.review_stream(raw, X.MAX_CARD_REVIEWS))


def test_alignment_with_base_cache_8002(tmp_path):
    from fsrs_benchmark.srsb import val_plus as V
    uid = 8002
    base_path = V.cache_dir_for(DATA) / f"u{uid}.npz"
    seq_path = DATA / "seq_cache" / f"u{uid}.npz"
    if not (base_path.is_file() and seq_path.is_file()):
        pytest.skip("base feature cache or seq cache not built locally")
    with np.load(base_path) as z:
        base_n = len(z["y"])
    got = X.user_group_table(uid, "tod", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert got.shape == (base_n, len(X.group_columns("tod")))
    assert got.dtype == np.float32
    np.testing.assert_array_equal(
        got, X.user_group_table(uid, "tod", data_dir=DATA, cache_dir=tmp_path / "cache"))


def test_timing_user_2001(tmp_path):
    if not (DATA / "revlogs" / "user_id=2001" / "data.parquet").is_file():
        pytest.skip("local data for user 2001 not present")
    t0 = time.perf_counter()
    X.user_group_table(2001, "tod", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert time.perf_counter() - t0 < 10.0
