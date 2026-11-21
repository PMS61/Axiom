"""Tests for the "lags" feature group: hand-computed values on the siblings toy stream, past-only leak test on the
toy stream and on train user 2001, alignment with the base cache on validation user 8002."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fsrs_benchmark.srsb import features_x as X
from fsrs_benchmark.srsb import run_gbdt as R
from fsrs_benchmark.srsb import val_plus as V
from fsrs_benchmark.tests.test_fx_siblings import _toy_stream

NAN = np.nan
DATA = Path(__file__).resolve().parents[2] / "data" / "anki10k"


def _col(out, c):
    return out[c].to_numpy()


def test_toy_values():
    # toy y by position p1..p10: 1,0,1,0,1,1,1,1,1,1; cards c1 at p1,p4,p9,p10 (ratings 3,1,3,3)
    s = _toy_stream()
    out = X._lags(s)
    assert list(out.columns) == X.LAG_COLS and out.index.equals(s.index)
    eq = lambda c, exp: np.testing.assert_allclose(_col(out, c), exp, rtol=1e-12, atol=1e-12, equal_nan=True)
    eq("c_r1", [NAN, NAN, NAN, 3, NAN, NAN, 3, 1, 1, 3])
    eq("c_r2", [NAN] * 8 + [3, 1])
    eq("c_ld1", [NAN] * 8 + [np.log(2), np.log(2)])
    eq("c_since2", [NAN] * 8 + [np.log1p(2), np.log1p(1)])
    eq("c_first_rating", [NAN, NAN, NAN, 3, NAN, NAN, 3, 1, 3, 3])
    eq("c_n_today", [0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    eq("c_hard_share", [NAN, NAN, NAN, 0, NAN, NAN, 0, 0, 0, 0])
    eq("u_y1", [NAN, 1, 0, 1, 0, 1, 1, 1, 1, 1])
    eq("u_y9", [NAN] * 9 + [1])
    eq("u_y10", [NAN] * 10)
    eq("u_first1", [NAN, 1, 1, 1, 0, 1, 1, 0, 0, 0])
    eq("u_ewm_a50", [NAN, 1, 0.5, 0.75, 0.375, 0.6875, 0.84375, 0.921875, 0.9609375, 0.98046875])
    eq("u_ewm_nf20", [NAN, NAN, NAN, NAN, 0, 0, 0, 0.2, 0.36, 0.488])
    eq("u_today_n", [0, 1, 2, 0, 1, 2, 3, 0, 1, 2])
    eq("u_today_fail", [NAN, 0, 0.5, NAN, 1, 0.5, 1 / 3, NAN, 0, 0])
    eq("u_gap_days", [NAN, NAN, NAN, 1, 1, 1, 1, 1, 1, 1])
    eq("prevr_rate", [NAN, NAN, NAN, NAN, NAN, NAN, 0, NAN, 1, 0.02])


def test_toy_leak_free():
    X.assert_past_only(X._lags, _toy_stream())


def test_real_user_2001_leak_free():
    p = DATA / "revlogs" / "user_id=2001" / "data.parquet"
    if not p.is_file():
        pytest.skip("local data for user 2001 not present")
    X.assert_past_only(X._lags, R.review_stream(pd.read_parquet(p), X.MAX_CARD_REVIEWS))


def test_alignment_with_base_cache_8002(tmp_path):
    uid = 8002
    base_path = V.cache_dir_for(DATA) / f"u{uid}.npz"
    if not (base_path.is_file() and (DATA / "seq_cache" / f"u{uid}.npz").is_file()):
        pytest.skip("base feature cache or seq cache not built locally")
    with np.load(base_path) as z:
        base_n = len(z["y"])
    got = X.user_group_table(uid, "lags", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert got.shape == (base_n, len(X.LAG_COLS)) and got.dtype == np.float32
    assert np.isfinite(got[:, X.LAG_COLS.index("u_y10")]).mean() > 0.99
