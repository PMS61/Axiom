"""Tests for the "condrates2" group: hand values on the toy stream, leak tests, alignment on 8002."""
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


def test_toy_values():
    # p4 (c1 pr3 eb1 lb0), p7 (c2 pr3 eb1 lb0), p8 (c3 pr1 eb1 lb1), p9 (c1 pr1 eb1 lb1), p10 (c1 pr3 eb0); y p4=0
    s = _toy_stream()
    out = X._condrates2(s, _side(), None)
    assert list(out.columns) == X.COND2_COLS and out.index.equals(s.index)
    eq = lambda c, e: np.testing.assert_allclose(out[c].to_numpy(), e, rtol=1e-12, atol=1e-12, equal_nan=True)
    f = [NAN] * 3
    eq("c2_pes", f + [NAN, NAN, NAN, 0, NAN, 1, NAN])
    eq("c2_pel", f + [NAN, NAN, NAN, 0, NAN, 1, NAN])
    eq("c2_ppen_n", f + [0, NAN, NAN, 1, 0, 0, 0])
    assert X._condrates2(s, None, None)["c2_deck_pen"].isna().all()


def test_toy_leak_free():
    side = _side()
    X.assert_past_only(lambda st, c, d: X._condrates2(st, side, None), _toy_stream())


def test_real_user_2001_leak_free():
    p = DATA / "revlogs" / "user_id=2001" / "data.parquet"
    if not p.is_file():
        pytest.skip("local data for user 2001 not present")
    cards = pd.read_parquet(DATA / "cards" / "user_id=2001" / "data.parquet")
    X.assert_past_only(X._condrates2, R.review_stream(pd.read_parquet(p), X.MAX_CARD_REVIEWS), cards, None)


def test_alignment_with_base_cache_8002(tmp_path):
    uid = 8002
    base_path = V.cache_dir_for(DATA) / f"u{uid}.npz"
    if not (base_path.is_file() and (DATA / "seq_cache" / f"u{uid}.npz").is_file()):
        pytest.skip("base feature cache or seq cache not built locally")
    with np.load(base_path) as z:
        base_n = len(z["y"])
    got = X.user_group_table(uid, "condrates2", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert got.shape == (base_n, len(X.COND2_COLS)) and got.dtype == np.float32
