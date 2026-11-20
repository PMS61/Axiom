"""Tests for the "deckrecent" feature group (plan Phase 2, task 2.7): hand-computed values on a 10-row toy stream
with two decks, a note shared by two cards, a same-card same-day review and a card missing from the side table;
all-NaN output without a side table; the past-only leak test on the toy stream and on real user 2001; alignment with
the base cache on user 8002 (its own side table); a timing check on user 2001. Only train user 2001 and validation
user 8002 are read."""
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
    elapsed_days. Card 5 is not in the side table."""
    rows = [
        (1, 0, 3, 0, 1000, -1, -1),        # p1  c1 first (deck 100, note 10)
        (3, 0, 1, 0, 1000, -1, -1),        # p2  c3 first (deck 200, note 11)
        (2, 0, 3, 0, 1000, -1, -1),        # p3  c2 first (deck 100, note 10)
        (1, 1, 1, 1, 1000, 86400, 1),      # p4  c1 second (deck 100)
        (5, 1, 3, 0, 1000, -1, -1),        # p5  c5 unknown card
        (4, 1, 3, 0, 1000, -1, -1),        # p6  c4 first (deck 100, note 12)
        (2, 1, 3, 1, 1000, 86400, 1),      # p7  c2 second (deck 100)
        (3, 2, 3, 1, 1000, 172800, 2),     # p8  c3 second (deck 200)
        (1, 2, 3, 1, 1000, 86400, 1),      # p9  c1 second (deck 100)
        (1, 2, 3, 1, 1000, 0, 0),          # p10 c1 same-day second review (deck 100)
    ]
    return pd.DataFrame(rows, columns=["card_id", "day_offset", "rating", "state", "duration",
                                       "elapsed_seconds", "elapsed_days"])


def _side():
    return pd.DataFrame({"card_id": [1, 2, 3, 4], "note_id": [10, 10, 11, 12],
                         "deck_id": [100, 100, 200, 100]})


def _toy_stream():
    return R.review_stream(_raw_toy(), max_card_reviews=X.MAX_CARD_REVIEWS)


# Columns DECK_COLS = deck_ewm20, deck_new_today, note_reviews_today, deck_days_since. Derivations:
#  deck 100 y sequence (p1, p3, p4, p6, p7, p9, p10) = 1, 1, 0, 1, 1, 1, 1 with alpha 0.1, adjust=False:
#    e = 1 (p1), 1 (p3), 0.9 (p4 -> before p6 is 0.9), 0.91 (before p7), 0.919 (before p9), 0.9271 (before p10).
#  deck 200 (p2, p8): before p8 e = y(p2) = 0. p5 is not in the side table: NaN.
#  p3: the same note's earlier rows today: p1 (c1, other card) -> 1. p7: p4 (c1) -> 1. p10: its own card's p9 is excluded -> 0.
#  deck_days_since: p4 - p3 days = 1, p9 - p7 = 1, p10 - p9 = 0, p8 - p2 = 2, p6 - p4 = 0.
TOY_EXPECTED = np.array([
    [NAN, 0, 0, NAN],           # p1
    [NAN, 0, 0, NAN],           # p2
    [1.0, 1, 1, 0],             # p3
    [1.0, 0, 0, 1],             # p4
    [NAN, NAN, NAN, NAN],       # p5 (card missing from the side table)
    [0.9, 0, 0, 0],             # p6
    [0.91, 1, 1, 0],            # p7
    [0.0, 0, 0, 2],             # p8
    [0.919, 0, 0, 1],           # p9
    [0.9271, 0, 0, 0],          # p10
])


def test_toy_values():
    stream = _toy_stream()
    assert list(stream.index) == list(range(1, 11))
    out = X._deckrecent(stream, _side(), None)
    assert list(out.columns) == X.DECK_COLS and out.index.equals(stream.index)
    np.testing.assert_allclose(out.to_numpy(), TOY_EXPECTED, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_no_side_table_is_all_nan():
    out = X._deckrecent(_toy_stream(), None, None)
    assert out.shape == (10, 4) and out.isna().all().all()


def test_toy_leak_free():
    stream = _toy_stream()
    side = _side()
    X.assert_past_only(lambda s, c, d: X._deckrecent(s, side, d), stream)


def test_leak_helper_catches_current_row_leak():
    side = _side()

    def leaky(stream, cards, decks):
        out = X._deckrecent(stream, side, decks)
        out["peek_next_y"] = stream["y"].shift(-1).to_numpy(float)   # the next row's outcome
        return out
    with pytest.raises(AssertionError):
        X.assert_past_only(leaky, _toy_stream())


def test_real_user_2001_leak_free():
    if not (DATA / "revlogs" / "user_id=2001" / "data.parquet").is_file():
        pytest.skip("local data for user 2001 not present")
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=2001" / "data.parquet")
    cards = pd.read_parquet(DATA / "cards" / "user_id=2001" / "data.parquet")
    X.assert_past_only(X._deckrecent, R.review_stream(raw, X.MAX_CARD_REVIEWS), cards, None)


def test_alignment_with_base_cache_8002(tmp_path):
    uid = 8002
    base_path = V.cache_dir_for(DATA) / f"u{uid}.npz"
    seq_path = DATA / "seq_cache" / f"u{uid}.npz"
    if not (base_path.is_file() and seq_path.is_file()):
        pytest.skip("base feature cache or seq cache not built locally")
    with np.load(base_path) as z:
        base_n = len(z["y"])
    got = X.user_group_table(uid, "deckrecent", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert got.shape == (base_n, len(X.group_columns("deckrecent")))
    assert got.dtype == np.float32
    np.testing.assert_array_equal(
        got, X.user_group_table(uid, "deckrecent", data_dir=DATA, cache_dir=tmp_path / "cache"))


def test_timing_user_2001(tmp_path):
    if not (DATA / "revlogs" / "user_id=2001" / "data.parquet").is_file():
        pytest.skip("local data for user 2001 not present")
    t0 = time.perf_counter()
    X.user_group_table(2001, "deckrecent", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert time.perf_counter() - t0 < 10.0
