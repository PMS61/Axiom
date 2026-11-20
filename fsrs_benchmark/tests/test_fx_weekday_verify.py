"""Verifier tests for the "weekday" group (plan Phase 2, task 2.5). Own 12-row toy whose first day is 5: weekdays
d = (day - 5) mod 7 wrap (day 12 -> d0, day 19 -> d0), same-day earlier scored-like rows count, a same-day second
review with elapsed 0 is not scored-like, first rows fall back to u = 0.9. Also: past-only on toy and real user 8002,
row-t independence (row t's own y never enters its own dow_rate), earlier group keys, timing on user 2060 (longest
local train user in 2001-2300), and the weekday distribution / dow_rate spread on user 8002. Reads only 2060 and 8002."""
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

# (card, day_offset, rating, state, duration, elapsed_seconds, elapsed_days); first day = 5 (position 1)
_ROWS = [
    (1, 5, 3, 0, 1000, -1, -1),         # r1  first, d0
    (2, 5, 1, 0, 1000, -1, -1),         # r2  first, d0
    (1, 6, 2, 1, 1000, 86400, 1),       # r3  scored-like, d1, y1
    (3, 9, 3, 0, 1000, -1, -1),         # r4  first, d4
    (2, 9, 1, 1, 1000, 345600, 4),      # r5  scored-like, d4, y0
    (1, 12, 1, 1, 1000, 518400, 6),     # r6  scored-like, d0 (day 12 - 5 = 7 wraps to 0), y0
    (3, 12, 4, 1, 1000, 259200, 3),     # r7  scored-like, d0 (same day as r6, earlier), y1
    (4, 12, 3, 0, 1000, -1, -1),        # r8  first, d0
    (4, 12, 3, 1, 1000, 0, 0),          # r9  same-day second review, el 0: NOT scored-like
    (2, 14, 3, 1, 1000, 432000, 5),     # r10 scored-like, d2, y1
    (1, 19, 4, 1, 1000, 604800, 7),     # r11 scored-like, d0 (19 - 5 = 14 wraps), y1
    (3, 20, 2, 1, 1000, 691200, 8),     # r12 scored-like, d1, y1
]


def _raw_toy():
    return pd.DataFrame(_ROWS, columns=["card_id", "day_offset", "rating", "state", "duration",
                                        "elapsed_seconds", "elapsed_days"])


def _toy_stream():
    return R.review_stream(_raw_toy(), max_card_reviews=X.MAX_CARD_REVIEWS)


# Columns: dow, dow_rate, dow_n. Hand derivations (earlier scored-like rows only; u = earlier overall rate):
#  r1, r2: nothing earlier -> u 0.9, d0 n0 -> (0 + 1.8)/2 = 0.9.
#  r3 (d1): nothing earlier -> 0.9, n0.
#  r4 (d4): earlier scored-like r3 (y1): u = 1/1 = 1; d4 none -> (0 + 2)/2 = 1.0.
#  r5 (d4): earlier r3 only: u = 1; d4 none -> 1.0.
#  r6 (d0): earlier r3 (y1), r5 (y0): u = 1/2; d0 none -> (0 + 1)/2 = 0.5.
#  r7 (d0): earlier r3, r5, r6 (y0): u = 1/3; d0 = {r6 y0}, n1 s0 -> (0 + 2/3)/3 = 2/9.
#  r8 (d0, first): earlier r3, r5, r6, r7: u = 2/4; d0 = {r6 y0, r7 y1}: n2 s1 -> (1 + 1)/4 = 0.5.
#  r9 (d0, el 0): same earlier set as r8 (r8 first, r9 not scored-like) -> 0.5, n2.
#  r10 (d2): earlier r3, r5, r6, r7: u = 2/4; d2 none -> (0 + 1)/2 = 0.5.
#  r11 (d0): earlier r3, r5, r6, r7, r10: u = 3/5; d0 = {r6 y0, r7 y1}: n2 s1 -> (1 + 1.2)/4 = 0.55.
#  r12 (d1): earlier r3, r5, r6, r7, r10, r11: u = 4/6; d1 = {r3 y1}: n1 s1 -> (1 + 4/3)/3 = 7/9.
EXPECTED = np.array([
    [0, 0.9, 0],
    [0, 0.9, 0],
    [1, 0.9, 0],
    [4, 1.0, 0],
    [4, 1.0, 0],
    [0, 0.5, 0],
    [0, 2 / 9, 1],
    [0, 0.5, 2],
    [0, 0.5, 2],
    [2, 0.5, 0],
    [0, 0.55, 2],
    [1, 7 / 9, 1],
], dtype=float)


def test_toy_hand_values():
    stream = _toy_stream()
    assert list(stream.index) == list(range(1, 13))
    assert int(stream["day_offset"].iloc[0]) == 5
    out = X._weekday(stream, None, None)
    assert list(out.columns) == X.WEEKDAY_COLS and out.index.equals(stream.index)
    np.testing.assert_allclose(out.to_numpy(), EXPECTED, rtol=1e-12, equal_nan=True)


def test_toy_past_only():
    X.assert_past_only(X._weekday, _toy_stream())


def test_toy_row_t_outcome_never_in_own_rate():
    """Flipping only row t's rating (its y) must leave row t's dow_rate and dow_n unchanged, for every row."""
    raw = _raw_toy()
    base = X._weekday(R.review_stream(raw, X.MAX_CARD_REVIEWS), None, None)
    for pos in range(len(raw)):
        for new in (lambda v: 1 if v >= 2 else 3, lambda v: v % 4 + 1):
            r2 = raw.copy()
            r2.loc[pos, "rating"] = new(r2.loc[pos, "rating"])
            out = X._weekday(R.review_stream(r2, X.MAX_CARD_REVIEWS), None, None)
            np.testing.assert_array_equal(base.iloc[pos].to_numpy(), out.iloc[pos].to_numpy(),
                                          err_msg=f"row {pos + 1} changed when its own rating changed")


def test_toy_positive_control_earlier_outcome_moves_later_row():
    """Flipping r3's rating (y 1 -> 0) must change r4's dow_rate (r4 is later and sees r3)."""
    raw = _raw_toy()
    base = X._weekday(R.review_stream(raw, X.MAX_CARD_REVIEWS), None, None)
    r2 = raw.copy()
    r2.loc[2, "rating"] = 1
    out = X._weekday(R.review_stream(r2, X.MAX_CARD_REVIEWS), None, None)
    assert base.loc[4, "dow_rate"] != out.loc[4, "dow_rate"]


def test_real_user_8002_past_only():
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002" / "data.parquet")
    X.assert_past_only(X._weekday, R.review_stream(raw, X.MAX_CARD_REVIEWS))


def test_real_user_8002_row_t_direct():
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002" / "data.parquet")
    stream = R.review_stream(raw, X.MAX_CARD_REVIEWS)
    base = X._weekday(stream, None, None)
    labels = list(stream.index)
    rng = np.random.default_rng(0)
    for pos in sorted(rng.choice(len(labels), size=25, replace=False)):
        th = labels[pos]
        s2 = stream.copy()
        s2.loc[th, "rating"] = s2.loc[th, "rating"] % 4 + 1
        s2.loc[th, "y"] = int(s2.loc[th, "rating"] >= 2)
        s2.loc[th, "duration"] = s2.loc[th, "duration"] + 999
        out = X._weekday(s2, None, None)
        np.testing.assert_array_equal(base.loc[th].to_numpy(), out.loc[th].to_numpy(),
                                      err_msg=f"review_th {th} changed when its own outcome changed")


def test_earlier_group_keys_unchanged():
    assert X.group_code_hash("ratios") == RATIOS_HASH_AT_3E79318
    assert X.group_code_hash("carddepth") == CARDDEPTH_HASH_AT_C07A987
    assert X.group_code_hash("tod") == TOD_HASH_AT_E046CBE


def test_8002_distribution_and_spread(capsys):
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002" / "data.parquet")
    stream = R.review_stream(raw, X.MAX_CARD_REVIEWS)
    out = X._weekday(stream, None, None)
    counts = out["dow"].value_counts().sort_index()
    by_d = out.groupby("dow")["dow_rate"].mean()
    with capsys.disabled():
        print(f"\nuser 8002 rows={len(out)} NaN={int(out.isna().sum().sum())}")
        print("  dow counts (all rows):", {int(k): int(v) for k, v in counts.items()})
        print("  mean dow_rate by dow:", {int(k): round(float(v), 4) for k, v in by_d.items()})
        print(f"  dow_rate min={out['dow_rate'].min():.4f} max={out['dow_rate'].max():.4f} "
              f"std={out['dow_rate'].std():.4f}  dow_n max={int(out['dow_n'].max())}")
    assert out.isna().sum().sum() == 0
    assert set(out["dow"].unique()) <= set(range(7))
    assert (out["dow_rate"] >= 0).all() and (out["dow_rate"] <= 1).all()     # 1.0 is reachable (s = n, u = 1)


@pytest.mark.skipif(not (DATA / "revlogs" / "user_id=2060" / "data.parquet").is_file(),
                    reason="local data for user 2060 not present")
def test_timing_longest_train_user_2060(tmp_path):
    # 2060 has the most revlog rows (587,551) among local train users 2001-2300 (pyarrow metadata)
    t0 = time.perf_counter()
    X.user_group_table(2060, "weekday", data_dir=DATA, cache_dir=tmp_path / "cache")
    elapsed = time.perf_counter() - t0
    print(f"\nuser 2060 weekday user_group_table (cold cache dir): {elapsed:.2f}s")
    assert elapsed < 10.0
