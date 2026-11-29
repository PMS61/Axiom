"""Tests for the "siblings" feature group (RWKV-style note / deck / preset summaries): hand-computed values on
the deckrecent toy stream; preset columns from a decks table; all-NaN without side tables; past-only leak test on the
toy stream and on train user 2001 (with its decks table); alignment with the base cache on validation user 8002."""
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



# SIB_COLS = note_sib_n, note_sib_rate, note_sib_last_rating, note_sib_last_dt, deck_ewm_fast, deck_last_rating,
# deck_fails_last10, deck_fail_streak, preset_ewm_fast, preset_fails_last10. Hand derivations in the commit notes:
# note 10 = c1,c2 (p1,p3,p4,p7,p9,p10); deck 100 y = 1,1,0,1,1,1,1 with alpha 0.3 -> 1,1,0.7,0.79,0.853,0.8971.
# p10 (c1): the note's last row p9 is its own card, so the last OTHER-card review is p7 (rating 3, 1 day before).
TOY_EXPECTED = np.array([
    [0, 0.5, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN],          # p1
    [0, 0.5, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN],          # p2
    [1, 2 / 3, 3, 0, 1.0, 3, 0, 0, NAN, NAN],                  # p3
    [1, 2 / 3, 3, 1, 1.0, 3, 0, 0, NAN, NAN],                  # p4
    [NAN] * 10,                                                # p5 (card missing from the side table)
    [0, 0.5, NAN, NAN, 0.7, 1, 1, 1, NAN, NAN],                # p6
    [2, 0.5, 1, 0, 0.79, 3, 1, 0, NAN, NAN],                   # p7
    [0, 0.5, NAN, NAN, 0.0, 1, 1, 1, NAN, NAN],                # p8
    [2, 0.75, 3, 1, 0.853, 3, 1, 0, NAN, NAN],                 # p9
    [2, 0.75, 3, 1, 0.8971, 3, 1, 0, NAN, NAN],                # p10
])


def test_toy_values():
    stream = _toy_stream()
    out = X._siblings(stream, _side(), None)
    assert list(out.columns) == X.SIB_COLS and out.index.equals(stream.index)
    np.testing.assert_allclose(out.to_numpy(), TOY_EXPECTED, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_preset_columns():
    # decks 100 and 200 share preset 7, so the preset stream is all known rows: y = 1,0,1,0,1,1,1,1,1 (p5 unknown)
    decks = pd.DataFrame({"deck_id": [100, 200], "preset_id": [7, 7]})
    out = X._siblings(_toy_stream(), _side(), decks)
    pe = out["preset_ewm_fast"].to_numpy()
    pf = out["preset_fails_last10"].to_numpy()
    assert np.isnan(pe[0]) and pe[1] == 1.0 and pe[2] == 0.7 and np.isnan(pe[4])
    np.testing.assert_allclose(pf[[1, 2, 3, 5]], [0, 1, 1, 2])


def test_no_side_table_is_all_nan():
    out = X._siblings(_toy_stream(), None, None)
    assert out.shape == (10, len(X.SIB_COLS)) and out.isna().all().all()


def test_toy_leak_free():
    side = _side()
    decks = pd.DataFrame({"deck_id": [100, 200], "preset_id": [7, 8]})
    X.assert_past_only(lambda s, c, d: X._siblings(s, side, decks), _toy_stream())


def test_real_user_2001_leak_free():
    if not (DATA / "revlogs" / "user_id=2001" / "data.parquet").is_file():
        pytest.skip("local data for user 2001 not present")
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=2001" / "data.parquet")
    cards = pd.read_parquet(DATA / "cards" / "user_id=2001" / "data.parquet")
    dp = DATA / "decks" / "user_id=2001" / "data.parquet"
    decks = pd.read_parquet(dp) if dp.is_file() else None
    X.assert_past_only(X._siblings, R.review_stream(raw, X.MAX_CARD_REVIEWS), cards, decks)


def test_alignment_with_base_cache_8002(tmp_path):
    uid = 8002
    base_path = V.cache_dir_for(DATA) / f"u{uid}.npz"
    if not (base_path.is_file() and (DATA / "seq_cache" / f"u{uid}.npz").is_file()):
        pytest.skip("base feature cache or seq cache not built locally")
    with np.load(base_path) as z:
        base_n = len(z["y"])
    got = X.user_group_table(uid, "siblings", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert got.shape == (base_n, len(X.SIB_COLS)) and got.dtype == np.float32
    assert np.isfinite(got[:, X.SIB_COLS.index("preset_ewm_fast")]).mean() > 0.5
