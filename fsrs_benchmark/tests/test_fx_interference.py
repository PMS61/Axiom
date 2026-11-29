"""Tests for the "interference" feature group (plan Phase 2, task 2.4): hand-computed values on an 11-row toy stream
(first reviews of several cards, same-day reviews of the same card, a gap with two new cards), the past-only leak
test on the toy stream and on real user 2001, alignment with the base cache on user 8002, and a timing check on
user 2001. Only train user 2001 and validation user 8002 are read."""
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
    """11 reviews in time order (position = review_th). Columns: card_id, day_offset, rating, state, duration (ms),
    elapsed_seconds, elapsed_days. Cards 1..5; first reviews at positions 1, 2, 4, 7, 10."""
    rows = [
        (1, 0, 3, 0, 1000, -1, -1),        # p1  c1 first (day 0)
        (2, 0, 3, 0, 1000, -1, -1),        # p2  c2 first (day 0)
        (1, 0, 3, 1, 1000, 3600, 0),       # p3  c1 same-day second review
        (3, 0, 3, 0, 1000, -1, -1),        # p4  c3 first (day 0)
        (1, 1, 1, 1, 1000, 86400, 1),      # p5  c1 second review (day 1)
        (2, 1, 3, 1, 1000, 86400, 1),      # p6  c2 second review (day 1)
        (4, 1, 3, 0, 1000, -1, -1),        # p7  c4 first (day 1)
        (3, 1, 3, 1, 1000, 86400, 1),      # p8  c3 second review (day 1)
        (1, 2, 3, 1, 1000, 86400, 1),      # p9  c1 second review (day 2)
        (5, 2, 3, 0, 1000, -1, -1),        # p10 c5 first (day 2)
        (2, 2, 3, 1, 1000, 86400, 1),      # p11 c2 second review (day 2)
    ]
    return pd.DataFrame(rows, columns=["card_id", "day_offset", "rating", "state", "duration",
                                       "elapsed_seconds", "elapsed_days"])


def _toy_stream():
    return R.review_stream(_raw_toy(), max_card_reviews=X.MAX_CARD_REVIEWS)


_L1, _L2 = np.log1p(1), np.log1p(2)

# Columns INTERF_COLS = new_since_card, log_new_since_card, reviews_since_card_today, new_today_before.
# new_since_card: first reviews strictly between the card's previous position p and t. Examples: p3 (c1, prev p1)
#   has p2 in between -> 1; p11 (c2, prev p6) has p7 and p10 in between -> 2.
# reviews_since_card_today: earlier rows of the same day by other cards. p4 (c3, day 0): p1, p2, p3 are all other
#   cards -> 3. p3 (c1, day 0): p1 is its own card, so only p2 counts -> 1.
# new_today_before: earlier first reviews of the same day, row t excluded. p4 (day 0): p1, p2 -> 2.
TOY_EXPECTED = np.array([
    [NAN, NAN, 0, 0],            # p1
    [NAN, NAN, 1, 1],            # p2
    [1, _L1, 1, 2],              # p3
    [NAN, NAN, 3, 2],            # p4
    [1, _L1, 0, 0],              # p5
    [1, _L1, 1, 0],              # p6
    [NAN, NAN, 2, 0],            # p7
    [1, _L1, 3, 1],              # p8
    [1, _L1, 0, 0],              # p9
    [NAN, NAN, 1, 0],            # p10
    [2, _L2, 2, 1],              # p11
])


def test_toy_values():
    stream = _toy_stream()
    assert list(stream.index) == list(range(1, 12))
    out = X._interference(stream, None, None)
    assert list(out.columns) == X.INTERF_COLS and out.index.equals(stream.index)
    np.testing.assert_allclose(out.to_numpy(), TOY_EXPECTED, rtol=1e-12, equal_nan=True)


def test_toy_leak_free():
    X.assert_past_only(X._interference, _toy_stream())


def test_leak_helper_catches_current_row_leak():
    def leaky(stream, cards, decks):
        out = X._interference(stream, cards, decks)
        out["peek_next_first"] = stream["is_first"].shift(-1).astype(float).to_numpy()   # the next row
        return out
    with pytest.raises(AssertionError):
        X.assert_past_only(leaky, _toy_stream())


def test_real_user_2001_leak_free():
    if not (DATA / "revlogs" / "user_id=2001" / "data.parquet").is_file():
        pytest.skip("local data for user 2001 not present")
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=2001" / "data.parquet")
    X.assert_past_only(X._interference, R.review_stream(raw, X.MAX_CARD_REVIEWS))


def test_alignment_with_base_cache_8002(tmp_path):
    uid = 8002
    base_path = V.cache_dir_for(DATA) / f"u{uid}.npz"
    seq_path = DATA / "seq_cache" / f"u{uid}.npz"
    if not (base_path.is_file() and seq_path.is_file()):
        pytest.skip("base feature cache or seq cache not built locally")
    with np.load(base_path) as z:
        base_n = len(z["y"])
    got = X.user_group_table(uid, "interference", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert got.shape == (base_n, len(X.group_columns("interference")))
    assert got.dtype == np.float32
    np.testing.assert_array_equal(
        got, X.user_group_table(uid, "interference", data_dir=DATA, cache_dir=tmp_path / "cache"))


def test_timing_user_2001(tmp_path):
    if not (DATA / "revlogs" / "user_id=2001" / "data.parquet").is_file():
        pytest.skip("local data for user 2001 not present")
    t0 = time.perf_counter()
    X.user_group_table(2001, "interference", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert time.perf_counter() - t0 < 10.0
