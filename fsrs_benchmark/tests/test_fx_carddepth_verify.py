"""Verifier tests for the "carddepth" group (plan Phase 2, task 2.2). Independent of the builder's test file:
own toy stream (3 interleaved cards, a first-review failure, same-day repeats, a zero duration, a card with 7
reviews so the 5-review window matters) with values derived by hand, a past-only check on the toy and on real
user 8002, a direct row-t check, the ratios cache key against its value at commit 3e79318, and timing on user 2060
(longest local train user in 2001-2300). Reads only users 2060 and 8002."""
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

# group_code_hash("ratios") at commit 3e79318 (computed from `git archive 3e79318`): 808280db2707297c
RATIOS_HASH_AT_3E79318 = "808280db2707297c"


def _raw_toy():
    """Columns: card_id, day_offset, rating, state, duration (ms), elapsed_seconds, elapsed_days.
    Card 7: r1 fail on first review (dur 0), r3 same-day success, r6 fail, r7 same-day easy (dur 0),
            r9 success, r11 hard, r12 success (7 reviews).
    Card 8: r2 first easy, r5 success, r10 fail.  Card 9: r4 first hard (dur 0), r8 success."""
    rows = [
        (7, 0, 1, 0, 0, -1, -1),
        (8, 0, 4, 0, 1500, -1, -1),
        (7, 0, 3, 1, 2000, 0, 0),
        (9, 1, 2, 0, 0, -1, -1),
        (8, 1, 3, 1, 500, 86400, 1),
        (7, 3, 1, 1, 4000, 259200, 3),
        (7, 3, 4, 1, 0, 0, 0),
        (9, 4, 3, 1, 1000, 259200, 3),
        (7, 5, 3, 1, 3000, 172800, 2),
        (8, 6, 1, 1, 2000, 432000, 5),
        (7, 8, 2, 1, 6000, 259200, 3),
        (7, 9, 3, 1, 2000, 86400, 1),
    ]
    return pd.DataFrame(rows, columns=["card_id", "day_offset", "rating", "state", "duration",
                                       "elapsed_seconds", "elapsed_days"])


def _toy_stream():
    return R.review_stream(_raw_toy(), max_card_reviews=X.MAX_CARD_REVIEWS)


# Hand-derived (columns: streak, since_lapse_reviews, since_lapse_days, lapses_last5, hard_last5, easy_last5,
# max_success_gap, card_dur_trend). Card 7 history by ordinal k: k0 r1 F dur0 | k1 r3 S el0 dur2000 |
# k2 r6 F el3 dur4000 | k3 r7 S el0 dur0 | k4 r9 S el2 dur3000 | k5 r11 H el3 dur6000 | k6 r12.
# Card 8: r2 first E dur1500 | r5 S el1 dur500 | r10 F el5 dur2000. Card 9: r4 first H dur0 | r8 S el3 dur1000.
EXPECTED = np.array([
    [NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN],   # r1  first review (card 7)
    [NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN],   # r2  first review (card 8)
    [0, 0, 0, 1, 0, 0, NAN, NAN],               # r3  card 7 k1: prev fail; window {F}; no success gap;
                                                #     mean dur of earlier = 0 -> NaN
    [NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN],   # r4  first review (card 9)
    [1, NAN, NAN, 0, 0, 1, NAN, 1.0],           # r5  card 8 k1: streak 1 (first success); no fail
    [1, 1, 3, 1, 0, 0, 0, 1.0],                 # r6  card 7 k2: streak 1; since 1 review, 3 days (day 3-0)
    [0, 0, 0, 2, 0, 0, 0, 1.5],                 # r7  card 7 k3: prev fail; since 0 / 0 days; lapses 2
    [1, NAN, NAN, 0, 1, 0, NAN, NAN],           # r8  card 9 k1: streak 1; hard first review; mean dur 0 -> NaN
    [1, 1, 2, 2, 0, 1, 0, 4 / 3],               # r9  card 7 k4: streak 1; since 1 / 2 days; lapses 2
    [2, NAN, NAN, 0, 0, 1, 1, 1.0],             # r10 card 8 k2: streak 2; window {E,S}; max gap 1 (el of r5)
    [2, 2, 5, 2, 0, 1, 2, 5 / 6],               # r11 card 7 k5: streak 2; since 2 / 5 days; max gap 2
    [3, 3, 6, 1, 1, 1, 3, 1.8],                 # r12 card 7 k6: streak 3; window {r3..r11}: lapses 1 (r6),
                                                #     hard 1 (r11), easy 1 (r7); max gap 3 (el of r11)
], dtype=float)


def test_toy_hand_values():
    stream = _toy_stream()
    assert list(stream.index) == list(range(1, 13))
    out = X._carddepth(stream, None, None)
    assert list(out.columns) == X.CARD_COLS and out.index.equals(stream.index)
    np.testing.assert_allclose(out.to_numpy(), EXPECTED, rtol=1e-12, equal_nan=True)


def test_toy_stream_structure():
    s = _toy_stream()
    assert s.loc[1, "is_first"] and s.loc[2, "is_first"] and s.loc[4, "is_first"]
    assert int((s["card_id"] == 7).sum()) == 7          # card with more than the 5-review window
    assert s.loc[7, "elapsed_days"] == 0 and s.loc[3, "elapsed_days"] == 0   # same-day repeats


def test_toy_past_only():
    X.assert_past_only(X._carddepth, _toy_stream())


def test_toy_direct_row_t_rating_and_duration():
    """Changing the rating or duration of row t must not change the features of row t (all rows)."""
    raw = _raw_toy()
    base = X._carddepth(R.review_stream(raw, X.MAX_CARD_REVIEWS), None, None)
    for pos in range(len(raw)):
        for col, new in (("rating", lambda v: v % 4 + 1), ("duration", lambda v: v + 12345)):
            r2 = raw.copy()
            r2.loc[pos, col] = new(r2.loc[pos, col])
            out = X._carddepth(R.review_stream(r2, X.MAX_CARD_REVIEWS), None, None)
            np.testing.assert_array_equal(base.iloc[pos].to_numpy(), out.iloc[pos].to_numpy(),
                                          err_msg=f"row {pos + 1} changed when its own {col} changed")


def test_positive_control_later_row_does_change():
    """Changing row 3's rating must change row 6 (same card, later): the direct check is not vacuous."""
    raw = _raw_toy()
    base = X._carddepth(R.review_stream(raw, X.MAX_CARD_REVIEWS), None, None)
    raw2 = raw.copy()
    raw2.loc[2, "rating"] = 1
    out = X._carddepth(R.review_stream(raw2, X.MAX_CARD_REVIEWS), None, None)
    assert base.loc[6, "streak"] != out.loc[6, "streak"]


def test_real_user_8002_past_only():
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002" / "data.parquet")
    stream = R.review_stream(raw, X.MAX_CARD_REVIEWS)
    X.assert_past_only(X._carddepth, stream)


def test_real_user_8002_row_t_direct():
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002" / "data.parquet").reset_index(drop=True)
    stream = R.review_stream(raw, X.MAX_CARD_REVIEWS)
    base = X._carddepth(stream, None, None)
    # raw position p (0-based) is review_th p+1 when no rows are dropped; use stream index labels directly
    labels = list(stream.index)
    rng = np.random.default_rng(0)
    for pos in sorted(rng.choice(len(labels), size=25, replace=False)):
        th = labels[pos]
        s2 = stream.copy()
        s2.loc[th, "rating"] = s2.loc[th, "rating"] % 4 + 1
        s2.loc[th, "y"] = int(s2.loc[th, "rating"] >= 2)
        s2.loc[th, "duration"] = s2.loc[th, "duration"] + 999
        out = X._carddepth(s2, None, None)
        np.testing.assert_array_equal(base.loc[th].to_numpy(), out.loc[th].to_numpy(),
                                      err_msg=f"review_th {th} changed when its own outcome changed")


def test_ratios_cache_key_unchanged_since_3e79318():
    assert X.group_code_hash("ratios") == RATIOS_HASH_AT_3E79318


@pytest.mark.skipif(not (DATA / "revlogs" / "user_id=2060" / "data.parquet").is_file(),
                    reason="local data for user 2060 not present")
def test_timing_longest_train_user_2060(tmp_path):
    # 2060 has the most revlog rows (587,551) of the local train users 2001-2300 (pyarrow metadata)
    t0 = time.perf_counter()
    X.user_group_table(2060, "carddepth", data_dir=DATA, cache_dir=tmp_path / "cache")
    elapsed = time.perf_counter() - t0
    print(f"\nuser 2060 carddepth user_group_table (cold cache dir): {elapsed:.2f}s")
    assert elapsed < 10.0
