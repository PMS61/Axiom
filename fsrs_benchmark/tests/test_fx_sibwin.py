"""Tests for the "sibwin" feature group (raw windows of the note's and deck's other cards): hand-computed values
on the siblings toy stream, all-NaN without a side table, past-only leak test on the toy stream and on train user
2001 (with its cards table), alignment with the base cache on validation user 8002."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fsrs_benchmark.srsb import features_x as X
from fsrs_benchmark.srsb import run_gbdt as R
from fsrs_benchmark.srsb import val_plus as V
from fsrs_benchmark.tests.test_fx_siblings import _side, _toy_stream

NAN = np.nan
DATA = Path(__file__).resolve().parents[2] / "data" / "anki10k"
L = np.log1p(86400.0)


def _eq(out, c, exp):
    np.testing.assert_allclose(out[c].to_numpy(), exp, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_toy_values():
    # note 10 = c1, c2; deck 100 = c1, c2, c4. Clock: p1-p3 0 s, p4-p7 86400 s, p8-p10 172800 s.
    s = _toy_stream()
    out = X._sibwin(s, _side())
    assert list(out.columns) == X.SIBWIN_COLS and out.index.equals(s.index)
    _eq(out, "nw_r1", [NAN, NAN, 3, 3, NAN, NAN, 1, NAN, 3, 3])
    _eq(out, "nw_r2", [NAN, NAN, NAN, NAN, NAN, NAN, 3, NAN, 3, 3])
    _eq(out, "nw_r3", [NAN] * 10)
    _eq(out, "nw_first1", [NAN, NAN, 1, 1, NAN, NAN, 0, NAN, 0, 0])
    _eq(out, "nw_el1", [NAN, NAN, NAN, NAN, NAN, NAN, np.log1p(1), NAN, np.log1p(1), np.log1p(1)])
    _eq(out, "nw_ago1", [NAN, NAN, 0, L, NAN, NAN, 0, NAN, L, L])
    _eq(out, "nw_ago2", [NAN, NAN, NAN, NAN, NAN, NAN, L, NAN, np.log1p(172800.0), np.log1p(172800.0)])   # p3 at 0 s
    # deck 100 for p6 (c4): earlier other-card rows p4 (r1), p3 (r3), p1 (r3)
    assert out["dw_r1"].iloc[5] == 1 and out["dw_r2"].iloc[5] == 3 and out["dw_r3"].iloc[5] == 3
    assert np.isnan(out["dw_r4"].iloc[5])
    # p5: card missing from the side table
    assert out.iloc[4].isna().all()


def test_no_side_table_is_nan():
    out = X._sibwin(_toy_stream(), None)
    assert out.isna().all().all() and list(out.columns) == X.SIBWIN_COLS


def test_toy_leak_free():
    X.assert_past_only(X._sibwin, _toy_stream(), _side())


def test_real_user_2001_leak_free():
    p = DATA / "revlogs" / "user_id=2001" / "data.parquet"
    c = DATA / "cards" / "user_id=2001" / "data.parquet"
    if not (p.is_file() and c.is_file()):
        pytest.skip("local data for user 2001 not present")
    X.assert_past_only(X._sibwin, R.review_stream(pd.read_parquet(p), X.MAX_CARD_REVIEWS), pd.read_parquet(c))


def test_alignment_with_base_cache_8002(tmp_path):
    uid = 8002
    base_path = V.cache_dir_for(DATA) / f"u{uid}.npz"
    if not (base_path.is_file() and (DATA / "seq_cache" / f"u{uid}.npz").is_file()):
        pytest.skip("base feature cache or seq cache not built locally")
    with np.load(base_path) as z:
        base_n = len(z["y"])
    got = X.user_group_table(uid, "sibwin", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert got.shape == (base_n, len(X.SIBWIN_COLS)) and got.dtype == np.float32
    assert np.isfinite(got[:, X.SIBWIN_COLS.index("dw_r1")]).mean() > 0.5
