"""Verifier tests for the "interference" group (plan Phase 2, task 2.4). Own 13-row toy: a card reviewed twice on one
day with other cards between, a card's second review right after its own first review (own first review must not be
counted), multi-day stream, the first row of the stream, and a new card right before its own second review. Also:
past-only on toy and real user 8002, row-t rating/duration independence, earlier group keys, timing on user 2060
(longest local train user in 2001-2300), NaN share on user 8002. Reads only users 2060 and 8002."""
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

RATIOS_HASH_AT_3E79318 = "808280db2707297c"
CARDDEPTH_HASH_AT_C07A987 = "dfd4b914cecbbf94"
TOD_HASH_AT_E046CBE = "5ad243849c1f6480"

# card ids: A=1 B=2 C=3 D=4 E=5 F=6 I=9 ; positions 1..13 ; day_offset per position
_ROWS = [
    (1, 0, 3, 0, 1000, -1, -1),      # p1  A first (d0)
    (2, 0, 3, 0, 1000, -1, -1),      # p2  B first (d0)
    (1, 0, 3, 1, 1000, 3600, 0),     # p3  A second, same day, B's first review between p1 and p3
    (3, 0, 3, 0, 1000, -1, -1),      # p4  C first (d0)
    (4, 1, 3, 0, 1000, -1, -1),      # p5  D first (d1)
    (5, 1, 3, 0, 1000, -1, -1),      # p6  E first (d1)
    (5, 1, 3, 1, 1000, 86400, 0),    # p7  E second, right after its own first review (d1, el 0)
    (1, 2, 3, 1, 1000, 172800, 2),   # p8  A second (d2)
    (6, 2, 3, 0, 1000, -1, -1),      # p9  F first (d2)
    (4, 2, 3, 1, 1000, 86400, 1),    # p10 D second (d2)
    (1, 3, 3, 1, 1000, 86400, 1),    # p11 A (d3)
    (9, 3, 3, 0, 1000, -1, -1),      # p12 I first (d3)
    (9, 3, 3, 1, 1000, 3600, 0),     # p13 I second, right after its own first review (d3)
]


def _raw_toy():
    return pd.DataFrame(_ROWS, columns=["card_id", "day_offset", "rating", "state", "duration",
                                        "elapsed_seconds", "elapsed_days"])


def _toy_stream():
    return R.review_stream(_raw_toy(), max_card_reviews=X.MAX_CARD_REVIEWS)


_L1, _L2, _L3 = np.log1p(1), np.log1p(2), np.log1p(3)

# Columns: new_since_card, log_new_since_card, reviews_since_card_today, new_today_before. Hand derivations:
#  p3 (A, prev p1): between p1 and p3 only p2 (B first) -> 1. Today before: p1 (own), p2 -> 1. New today: p1,p2 -> 2.
#  p4 (C first): today before p1,p2,p3, all other cards -> 3. New today p1,p2 -> 2.
#  p7 (E, prev p6 = its own first): nothing strictly between -> 0 (own first not counted). Today before: p5 other,
#     p6 own -> 1. New today p5,p6 -> 2.
#  p8 (A, prev p3): between p4 (C first), p5 (D first), p6 (E first), p7 (not first) -> 3. Day 2 has no earlier row.
#  p9 (F first, d2): today before p8 (A) -> 1; no earlier first review today -> 0.
#  p10 (D, prev p5): between p6 (E first), p9 (F first) -> 2. Today before p8, p9 -> 2. New today p9 -> 1.
#  p11 (A, prev p8): between p9 (F first) -> 1. Day 3 empty before -> 0.
#  p12 (I first, d3): today before p11 -> 1.
#  p13 (I, prev p12 = own first): nothing between -> 0. Today before p11 other, p12 own -> 1. New today p12 -> 1.
TOY_EXPECTED = np.array([
    [NAN, NAN, 0, 0],            # p1  first row of the stream
    [NAN, NAN, 1, 1],            # p2
    [1, _L1, 1, 2],              # p3
    [NAN, NAN, 3, 2],            # p4
    [NAN, NAN, 0, 0],            # p5
    [NAN, NAN, 1, 1],            # p6
    [0, 0, 1, 2],                # p7
    [3, _L3, 0, 0],              # p8
    [NAN, NAN, 1, 0],            # p9
    [2, _L2, 2, 1],              # p10
    [1, _L1, 0, 0],              # p11
    [NAN, NAN, 1, 0],            # p12
    [0, 0, 1, 1],                # p13
], dtype=float)


def test_toy_hand_values():
    stream = _toy_stream()
    assert list(stream.index) == list(range(1, 14))
    assert int(stream["is_first"].sum()) == 7            # cards A, B, C, D, E, F, I
    out = X._interference(stream, None, None)
    assert list(out.columns) == X.INTERF_COLS and out.index.equals(stream.index)
    np.testing.assert_allclose(out.to_numpy(), TOY_EXPECTED, rtol=1e-12, equal_nan=True)


def test_toy_past_only():
    X.assert_past_only(X._interference, _toy_stream())


def test_toy_direct_row_t_rating_and_duration():
    raw = _raw_toy()
    base = X._interference(R.review_stream(raw, X.MAX_CARD_REVIEWS), None, None)
    for pos in range(len(raw)):
        for col, new in (("rating", lambda v: v % 4 + 1), ("duration", lambda v: v + 12345)):
            r2 = raw.copy()
            r2.loc[pos, col] = new(r2.loc[pos, col])
            out = X._interference(R.review_stream(r2, X.MAX_CARD_REVIEWS), None, None)
            np.testing.assert_array_equal(base.iloc[pos].to_numpy(), out.iloc[pos].to_numpy(),
                                          err_msg=f"row {pos + 1} changed when its own {col} changed")


def test_toy_positive_control_card_change_moves_later_row():
    """Turning p2 (B) into card A makes p2 a second review of A, so p3's new_since drops from 1 to 0."""
    raw = _raw_toy()
    base = X._interference(R.review_stream(raw, X.MAX_CARD_REVIEWS), None, None)
    raw2 = raw.copy()
    raw2.loc[1, "card_id"] = 1
    out = X._interference(R.review_stream(raw2, X.MAX_CARD_REVIEWS), None, None)
    assert base.loc[3, "new_since_card"] == 1 and out.loc[3, "new_since_card"] == 0


def test_real_user_8002_past_only():
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002" / "data.parquet")
    X.assert_past_only(X._interference, R.review_stream(raw, X.MAX_CARD_REVIEWS))


def test_real_user_8002_row_t_direct():
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002" / "data.parquet")
    stream = R.review_stream(raw, X.MAX_CARD_REVIEWS)
    base = X._interference(stream, None, None)
    labels = list(stream.index)
    rng = np.random.default_rng(0)
    for pos in sorted(rng.choice(len(labels), size=25, replace=False)):
        th = labels[pos]
        s2 = stream.copy()
        s2.loc[th, "rating"] = s2.loc[th, "rating"] % 4 + 1
        s2.loc[th, "y"] = int(s2.loc[th, "rating"] >= 2)
        s2.loc[th, "duration"] = s2.loc[th, "duration"] + 999
        out = X._interference(s2, None, None)
        np.testing.assert_array_equal(base.loc[th].to_numpy(), out.loc[th].to_numpy(),
                                      err_msg=f"review_th {th} changed when its own outcome changed")


def test_earlier_group_keys_unchanged():
    assert X.group_code_hash("ratios") == RATIOS_HASH_AT_3E79318
    assert X.group_code_hash("carddepth") == CARDDEPTH_HASH_AT_C07A987
    assert X.group_code_hash("tod") == TOD_HASH_AT_E046CBE


def test_8002_nan_share_and_ranges(capsys):
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002" / "data.parquet")
    stream = R.review_stream(raw, X.MAX_CARD_REVIEWS)
    out = X._interference(stream, None, None)
    first = stream["is_first"].to_numpy(bool)
    nan_share = out.isna().mean()
    with capsys.disabled():
        print(f"\nuser 8002 rows={len(out)} first={int(first.sum())}")
        for c in X.INTERF_COLS:
            print(f"  NaN share {c}: {nan_share[c]:.4f} ({int(out[c].isna().sum())} rows)")
        for c in ("reviews_since_card_today", "new_today_before", "new_since_card"):
            print(f"  {c}: min={out[c].min():.0f} max={out[c].max():.0f} mean={out[c].mean():.3f}")
    # NaN exactly on first reviews for the two card-gap columns; the day counts are never NaN
    assert (out["new_since_card"].isna().to_numpy() == first).all()
    assert (out["log_new_since_card"].isna().to_numpy() == first).all()
    assert not out["reviews_since_card_today"].isna().any()
    assert not out["new_today_before"].isna().any()
    assert (out["new_since_card"].dropna() >= 0).all()
    assert (out["reviews_since_card_today"] >= 0).all() and (out["new_today_before"] >= 0).all()


@pytest.mark.skipif(not (DATA / "revlogs" / "user_id=2060" / "data.parquet").is_file(),
                    reason="local data for user 2060 not present")
def test_timing_longest_train_user_2060(tmp_path):
    # 2060 has the most revlog rows (587,551) among local train users 2001-2300 (pyarrow metadata)
    t0 = time.perf_counter()
    X.user_group_table(2060, "interference", data_dir=DATA, cache_dir=tmp_path / "cache")
    elapsed = time.perf_counter() - t0
    print(f"\nuser 2060 interference user_group_table (cold cache dir): {elapsed:.2f}s")
    assert elapsed < 10.0
