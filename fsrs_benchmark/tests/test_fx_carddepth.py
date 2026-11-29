"""Tests for the "carddepth" feature group (plan Phase 2, task 2.2): hand-computed values on a toy stream with
first reviews, same-day reviews, failures and a 5-review window, the past-only leak test on the toy stream and on
real user 2001, alignment with the base cache on user 8002, and a timing check on user 2001.
Only train user 2001 and validation user 8002 are read."""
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
    """10 reviews in time order. Card 1 (ordinals 0..7 of card 1): fail, same-day success, success, success,
    success, fail, same-day success, success. Card 2: a first success, then a fail (rows r3, r6).
    Columns: card_id, day_offset, rating, state, duration (ms), elapsed_seconds, elapsed_days."""
    rows = [
        (1, 0, 1, 0, 1000, -1, -1),        # r1  card1 first, fail
        (1, 0, 3, 1, 2000, 3600, 0),       # r2  card1 same-day success
        (2, 0, 3, 0, 1000, -1, -1),        # r3  card2 first, success
        (1, 2, 3, 1, 3000, 172800, 2),     # r4  card1 gap 2, success
        (1, 3, 2, 1, 1000, 86400, 1),      # r5  card1 gap 1, hard
        (2, 4, 1, 1, 2000, 345600, 4),     # r6  card2 gap 4, fail
        (1, 5, 4, 1, 2000, 172800, 2),     # r7  card1 gap 2, easy
        (1, 9, 1, 1, 4000, 345600, 4),     # r8  card1 gap 4, fail
        (1, 9, 3, 1, 1000, 3600, 0),       # r9  card1 same-day success
        (1, 10, 3, 1, 2000, 86400, 1),     # r10 card1 gap 1, success
    ]
    return pd.DataFrame(rows, columns=["card_id", "day_offset", "rating", "state", "duration",
                                       "elapsed_seconds", "elapsed_days"])


def _toy_stream():
    return R.review_stream(_raw_toy(), max_card_reviews=X.MAX_CARD_REVIEWS)


# Expected values, rows r1..r10 (review_th 1..10), columns CARD_COLS. Derivations (card 1 ordinal k = 0..7):
#  r2 (k1): prev fail -> streak 0; last fail k0 -> since 1-1-0 = 0, days 0-0 = 0; window {r1}: lapses 1;
#           no earlier success gap -> NaN; last2 {r1}=1000 / mean 1000 -> 1.
#  r4 (k2): prev r2 success, r1 fail -> streak 1; since 2-1-0 = 1, days 2; lapses 1; max gap = el(r2) = 0;
#           last2 {r1,r2} = 1500 / mean 1500 -> 1.
#  r5 (k3): streak 2; since 2, days 3; lapses 1; hard 0; max gap max(0,2)=2; last2 {r2,r4}=2500 / 2000 -> 1.25.
#  r6 (card2 k1): streak 1; since/days NaN (no fail before); window {r3}: 0s; max gap NaN (el of r3 is first);
#           last2 {r3}=1000 / 1000 -> 1.
#  r7 (k4): streak 3; since 3, days 5; window {r1..r4 ords 0-3}: lapses 1, hard 1 (r5); max gap max(0,2,1)=2;
#           last2 {r4,r5}=2000 / 1750 -> 8/7.
#  r8 (k5): streak 4; since 4, days 9; window ords 0-4: lapses 1, hard 1, easy 1; max gap 2;
#           last2 {r5,r7}=1500 / 1800 -> 5/6.
#  r9 (k6): prev r8 fail -> streak 0; since 0, days 0; window ords 1-5: lapses 1 (r8; r1 is outside the window,
#           so the full history would give 2); hard 1, easy 1; max gap 2; last2 {r7,r8}=3000 / (13000/6) -> 18/13.
#  r10 (k7): streak 1; since 1, days 1; window ords 2-6: lapses 1, hard 1, easy 1; max gap 2;
#            last2 {r8,r9}=2500 / 2000 -> 1.25.
TOY_EXPECTED = np.array([
    [NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN],       # r1 first review of card 1
    [0, 0, 0, 1, 0, 0, NAN, 1.0],                   # r2
    [NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN],       # r3 first review of card 2
    [1, 1, 2, 1, 0, 0, 0, 1.0],                     # r4
    [2, 2, 3, 1, 0, 0, 2, 1.25],                    # r5
    [1, NAN, NAN, 0, 0, 0, NAN, 1.0],               # r6 (card 2)
    [3, 3, 5, 1, 1, 0, 2, 8 / 7],                   # r7
    [4, 4, 9, 1, 1, 1, 2, 5 / 6],                   # r8
    [0, 0, 0, 1, 1, 1, 2, 18 / 13],                 # r9
    [1, 1, 1, 1, 1, 1, 2, 1.25],                    # r10
])


def test_toy_values():
    stream = _toy_stream()
    assert list(stream.index) == list(range(1, 11))
    out = X._carddepth(stream, None, None)
    assert list(out.columns) == X.CARD_COLS and out.index.equals(stream.index)
    np.testing.assert_allclose(out.to_numpy(), TOY_EXPECTED, rtol=1e-12, equal_nan=True)


def test_toy_leak_free():
    X.assert_past_only(X._carddepth, _toy_stream())


def test_leak_helper_catches_current_row_leak():
    def leaky(stream, cards, decks):
        out = X._carddepth(stream, cards, decks)
        out["streak_incl_t"] = out["streak"] + (stream["rating"].to_numpy(float) >= 2)   # uses row t's rating
        return out
    with pytest.raises(AssertionError):
        X.assert_past_only(leaky, _toy_stream())


def test_real_user_2001_leak_free():
    if not (DATA / "revlogs" / "user_id=2001" / "data.parquet").is_file():
        pytest.skip("local data for user 2001 not present")
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=2001" / "data.parquet")
    stream = R.review_stream(raw, X.MAX_CARD_REVIEWS)
    X.assert_past_only(X._carddepth, stream)


@pytest.mark.parametrize("uid", [8002])
def test_alignment_with_base_cache(uid, tmp_path):
    base_path = V.cache_dir_for(DATA) / f"u{uid}.npz"
    seq_path = DATA / "seq_cache" / f"u{uid}.npz"
    if not (base_path.is_file() and seq_path.is_file()):
        pytest.skip("base feature cache or seq cache not built locally")
    with np.load(base_path) as z:
        base_n = len(z["y"])
    got = X.user_group_table(uid, "carddepth", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert got.shape == (base_n, len(X.group_columns("carddepth")))
    assert got.dtype == np.float32
    np.testing.assert_array_equal(
        got, X.user_group_table(uid, "carddepth", data_dir=DATA, cache_dir=tmp_path / "cache"))


def test_timing_user_2001(tmp_path):
    if not (DATA / "revlogs" / "user_id=2001" / "data.parquet").is_file():
        pytest.skip("local data for user 2001 not present")
    t0 = time.perf_counter()
    X.user_group_table(2001, "carddepth", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert time.perf_counter() - t0 < 10.0
