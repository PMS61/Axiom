"""Tests for the MEGA generator: spec count, hand values on the siblings toy stream, past-only leak tests (toy: all
columns; user 2001: a fixed subset), alignment with the base cache on 8002."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fsrs_benchmark.srsb import features_x as X
from fsrs_benchmark.srsb import mega as M
from fsrs_benchmark.srsb import run_gbdt as R
from fsrs_benchmark.srsb import val_plus as V
from fsrs_benchmark.tests.test_fx_siblings import _side, _toy_stream

DATA = Path(__file__).resolve().parents[2] / "data" / "anki10k"
NAN = np.nan


def test_specs():
    assert len(M.NAMES) == len(set(M.NAMES)) > 1000
    assert len(M.SPECS) == 14 * 9 + 91 * 6 + 364


def test_toy_values():
    s = _toy_stream()
    out = M.mega_frame(s, _side())
    assert out.shape == (10, len(M.NAMES)) and out.dtypes.eq(np.float32).all()
    # (state, dow): states 0,0,0,1,0,0,1,1,1,1, days 0,0,0,1,1,1,1,2,2,2 -> earlier rows with the same pair
    np.testing.assert_allclose(out["m_st_dow_n"], np.log1p([0, 1, 2, 0, 0, 1, 1, 0, 1, 2]), rtol=1e-6)
    # y = 1,0,1,0,1,1,1,1,1,1; key st, alpha .3: state-1 rows p4 (y0), p7, p8, p9, p10
    np.testing.assert_allclose(out["m_st_y_a30"].to_numpy()[[3, 6, 7, 8, 9]], [NAN, 0, 0.3, 0.51, 0.657],
                               rtol=1e-6, equal_nan=True)
    A = M.attributes(s, _side())
    assert A["sk"].tolist() == [0, 0, 0, 1, 0, 0, 1, 0, 0, 1]
    assert A["eb"].tolist() == [16, 16, 16, 1, 16, 16, 1, 1, 1, 0]


def test_toy_leak_free():
    side = _side()
    X.assert_past_only(lambda st, c, d: M.mega_frame(st, side).astype(np.float64), _toy_stream())


SUBSET = M.NAMES[::17]


def test_real_user_2001_leak_free():
    p = DATA / "revlogs" / "user_id=2001" / "data.parquet"
    if not p.is_file():
        pytest.skip("local data for user 2001 not present")
    cards = pd.read_parquet(DATA / "cards" / "user_id=2001" / "data.parquet")
    X.assert_past_only(lambda st, c, d: M.mega_frame(st, c, None, SUBSET).astype(np.float64),
                       R.review_stream(pd.read_parquet(p), X.MAX_CARD_REVIEWS), cards, None)


def test_alignment_8002():
    base_path = V.cache_dir_for(DATA) / "u8002.npz"
    if not (base_path.is_file() and (DATA / "seq_cache" / "u8002.npz").is_file()):
        pytest.skip("caches not built locally")
    with np.load(base_path) as z:
        n = len(z["y"])
    got = M.user_mega(8002, DATA, SUBSET)
    assert got.shape == (n, len(SUBSET)) and got.dtype == np.float32


# ---- MEGA2 (sibling / clock attributes) ----

def test_mega2_toy_values():
    s = _toy_stream()
    f = M.mega2_frame(s, _side(), None)
    assert list(f.columns) == M.NAMES2 and f.dtypes.eq(np.float32).all()
    gap = [NAN, 0, 0, 86400, 0, 0, 0, 86400, 0, 0]
    np.testing.assert_allclose(f["k_since_user"], np.log1p(gap), rtol=1e-6, equal_nan=True)
    np.testing.assert_allclose(f["k_note_other_y"], [NAN, NAN, 1, 1, NAN, NAN, 0, NAN, 1, 1], equal_nan=True)
    A, _ = M.attributes2(s, _side(), None, M.attributes(s, _side()))
    assert A["ntd"].tolist() == [0, 0, 1, 0, 0, 0, 2, 0, 0, 0]


def test_mega2_toy_leak_free():
    side = _side()
    decks = pd.DataFrame({"deck_id": [100, 200], "preset_id": [7, 8]})
    X.assert_past_only(lambda st, c, d: M.mega2_frame(st, side, decks).astype(np.float64), _toy_stream())


def test_mega2_real_user_2001_leak_free():
    p = DATA / "revlogs" / "user_id=2001" / "data.parquet"
    if not p.is_file():
        pytest.skip("local data for user 2001 not present")
    cards = pd.read_parquet(DATA / "cards" / "user_id=2001" / "data.parquet")
    dp = DATA / "decks" / "user_id=2001" / "data.parquet"
    decks = pd.read_parquet(dp) if dp.is_file() else None
    sub = M.NAMES2[::5] + M.CLOCK_COLS
    X.assert_past_only(lambda st, c, d: M.mega2_frame(st, c, d, sub).astype(np.float64),
                       R.review_stream(pd.read_parquet(p), X.MAX_CARD_REVIEWS), cards, decks)


def test_user_mega_mixed_order_8002():
    if not (DATA / "seq_cache" / "u8002.npz").is_file():
        pytest.skip("caches not built locally")
    names = [M.NAMES2[3], M.NAMES[5], "k_since_user"]
    got = M.user_mega(8002, DATA, names)
    a = M.user_mega(8002, DATA, [M.NAMES[5]])
    np.testing.assert_array_equal(got[:, 1], a[:, 0])
