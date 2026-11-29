"""Verifier tests for the "session" group (plan Phase 2, task 2.6). Own 12-row toy over three days (a day boundary that
resets dur_today_min, durations above the 60000 ms cap and exactly at it, a 0 ms duration, streak breaks in both
directions, a 10-row window that drops an early row, windows shorter than 10 and 20). Plus an independent brute-force
reference (plain loops, no prefix sums) compared with the vectorized code on real user 8002, past-only checks,
row-t independence, earlier group keys, timing on user 2060 (longest local train user in 2001-2300), and NaN
shares / ranges on user 8002. Reads only users 2060 and 8002."""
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

# (day_offset, rating, duration ms); each row has its own card so every row is a first review (session ignores it)
_TOY = [
    (5, 3, 30000),     # q1
    (5, 1, 90000),     # q2  duration above cap -> 60000
    (5, 1, 15000),     # q3
    (5, 2, 45000),     # q4
    (6, 4, 0),         # q5  day boundary; duration 0
    (6, 1, 120000),    # q6  above cap
    (6, 3, 60000),     # q7  exactly at cap
    (8, 2, 12000),     # q8  day boundary (day 8)
    (8, 1, 6000),      # q9
    (8, 1, 24000),     # q10
    (8, 3, 48000),     # q11
    (8, 2, 6000),      # q12 window of 10 now holds q2..q11 (q1 dropped)
]


def _stream(rows):
    raw = pd.DataFrame([(i + 1, d, r, 0, du, -1, -1) for i, (d, r, du) in enumerate(rows)],
                       columns=["card_id", "day_offset", "rating", "state", "duration",
                                "elapsed_seconds", "elapsed_days"])
    return R.review_stream(raw, max_card_reviews=X.MAX_CARD_REVIEWS)


# Columns: dur_today_min, dur_last10_rel, fail_streak_user, succ_streak_user, fails_last20.
# cd (capped ms): 30000 60000 15000 45000 0 60000 60000 12000 6000 24000 48000 6000 (q1..q12).
# Ratings: S F F S S F S S F F S S. Days: 5 5 5 5 6 6 6 8 8 8 8 8.
# dur_today_min: earlier same-day cd / 60000. dur_last10_rel: mean of last min(10,k) cd / mean of all earlier cd.
#  q2: today {q1} = 30000 -> 0.5. q3: {q1,q2} = 90000 -> 1.5. q4: {q1,q2,q3} = 105000 -> 1.75.
#  q5 (day 6 reset): 0. q6: {q5} = 0. q7: {q5,q6} = 60000 -> 1.0.
#  q8 (day 8 reset): 0. q9: {q8} = 12000 -> 0.2. q10: {q8,q9} = 18000 -> 0.3.
#  q11: {q8,q9,q10} = 42000 -> 0.7. q12: {q8..q11} = 90000 -> 1.5.
# dur_last10_rel: all windows hold every earlier row until q12 (earlier 11, window q2..q11):
#  q12: (360000 - 30000)/10 over 360000/11 = 33000 * 11 / 360000 = 121/120. Earlier rows q2..q11 are all equal-weight.
# fail_streak_user / succ_streak_user: trailing run ending at the previous row (q_{t-1}).
#  q2: prev S -> fail 0, succ 1. q3: prev F (q2) -> fail 1. q4: prev F, F -> fail 2.
#  q5: prev S (q4), S before it not in a fail run -> succ: q4 S, q3 F -> 1.
#  q6: succ: q5 S, q4 S, q3 F -> 2. q7: prev F (q6) -> fail 1. q8: prev S (q7), q6 F -> succ 1.
#  q9: succ: q8 S, q7 S, q6 F -> 2. q10: prev F (q9) -> fail 1. q11: prev F (q10), F (q9) -> fail 2.
#  q12: prev S (q11), F (q10) -> succ 1.
# fails_last20 (windows hold all earlier rows): failures among q1..q_{t-1}.
#  q2:0, q3:1, q4:2, q5:2, q6:2, q7:3, q8:3, q9:3, q10:4, q11:5, q12:5.
TOY_EXPECTED = np.array([
    [0.0, NAN, NAN, NAN, NAN],                   # q1 (no earlier row: dur_today 0, the rest NaN)
    [0.5, 1.0, 0, 1, 0],                         # q2
    [1.5, 1.0, 1, 0, 1],                         # q3
    [1.75, 1.0, 2, 0, 2],                        # q4
    [0.0, 1.0, 0, 1, 2],                         # q5
    [0.0, 1.0, 0, 2, 2],                         # q6
    [1.0, 1.0, 1, 0, 3],                         # q7
    [0.0, 1.0, 0, 1, 3],                         # q8
    [0.2, 1.0, 0, 2, 3],                         # q9
    [0.3, 1.0, 1, 0, 4],                         # q10
    [0.7, 1.0, 2, 0, 5],                         # q11
    [1.5, 121 / 120, 0, 1, 5],                   # q12
])


def test_toy_hand_values():
    stream = _stream(_TOY)
    assert list(stream.index) == list(range(1, 13))
    out = X._session(stream, None, None)
    assert list(out.columns) == X.SESSION_COLS and out.index.equals(stream.index)
    np.testing.assert_allclose(out.to_numpy(), TOY_EXPECTED, rtol=1e-12, equal_nan=True)


def test_toy_past_only():
    X.assert_past_only(X._session, _stream(_TOY))


def test_toy_row_t_rating_and_duration_independent():
    base = X._session(_stream(_TOY), None, None)
    for pos in range(len(_TOY)):
        for new_rating, new_dur in ((lambda r: r % 4 + 1, lambda d: d), (lambda r: r, lambda d: d + 77777)):
            rows = list(_TOY)
            d, r, du = rows[pos]
            rows[pos] = (d, new_rating(r), new_dur(du))
            out = X._session(_stream(rows), None, None)
            np.testing.assert_array_equal(base.iloc[pos].to_numpy(), out.iloc[pos].to_numpy(),
                                          err_msg=f"row {pos + 1} changed when its own rating/duration changed")


def test_toy_positive_control_earlier_duration_moves_later_row():
    """Changing q1's duration must change q2's dur_today_min (q2 sees q1)."""
    base = X._session(_stream(_TOY), None, None)
    rows = list(_TOY)
    rows[0] = (5, 3, 6000)
    out = X._session(_stream(rows), None, None)
    assert base.loc[2, "dur_today_min"] != out.loc[2, "dur_today_min"]


def _brute(rows):
    """Plain-loop reference: the same definitions as the group, written without prefix sums or groupby."""
    out = []
    for t in range(len(rows)):
        if t == 0:
            out.append([0.0, NAN, NAN, NAN, NAN])
            continue
        day_t = rows[t][0]
        cd = [min(float(r[2]), 60000.0) for r in rows]
        today = sum(cd[j] for j in range(t) if rows[j][0] == day_t) / 60000.0
        earlier = cd[:t]
        k = min(10, t)
        mean_all = sum(earlier) / t
        rel = (sum(earlier[t - k:]) / k) / mean_all if mean_all > 0 else NAN
        fs = 0
        j = t - 1
        while j >= 0 and rows[j][1] == 1:
            fs += 1
            j -= 1
        ss = 0
        j = t - 1
        while j >= 0 and rows[j][1] >= 2:
            ss += 1
            j -= 1
        f20 = sum(1 for j in range(max(0, t - 20), t) if rows[j][1] == 1)
        out.append([today, rel, fs, ss, f20])
    return np.array(out, dtype=float)


def test_brute_force_reference_on_mixed_stream():
    rng = np.random.default_rng(1)
    # random days in random order: same-day rows are not contiguous, which the groupby must handle
    rows = [(int(rng.integers(0, 40)), int(rng.integers(1, 5)), int(rng.integers(0, 150000))) for _ in range(120)]
    got = X._session(_stream(rows), None, None).to_numpy()
    np.testing.assert_allclose(got, _brute(rows), rtol=1e-12, equal_nan=True)


def test_real_user_8002_past_only():
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002" / "data.parquet")
    X.assert_past_only(X._session, R.review_stream(raw, X.MAX_CARD_REVIEWS))


def test_real_user_8002_matches_brute_force_and_row_t_independent():
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002" / "data.parquet")
    stream = R.review_stream(raw, X.MAX_CARD_REVIEWS)
    rows = list(zip(stream["day_offset"].astype(int), stream["rating"].astype(int), stream["duration"].astype(int)))
    got = X._session(stream, None, None).to_numpy()
    np.testing.assert_allclose(got, _brute(rows), rtol=1e-10, equal_nan=True)
    base = X._session(stream, None, None)
    labels = list(stream.index)
    rng = np.random.default_rng(0)
    for pos in sorted(rng.choice(len(labels), size=25, replace=False)):
        th = labels[pos]
        s2 = stream.copy()
        s2.loc[th, "rating"] = s2.loc[th, "rating"] % 4 + 1
        s2.loc[th, "y"] = int(s2.loc[th, "rating"] >= 2)
        s2.loc[th, "duration"] = s2.loc[th, "duration"] + 999999
        out = X._session(s2, None, None)
        np.testing.assert_array_equal(base.loc[th].to_numpy(), out.loc[th].to_numpy(),
                                      err_msg=f"review_th {th} changed when its own rating/duration changed")


def test_earlier_group_keys_unchanged():
    assert X.group_code_hash("ratios") == RATIOS_HASH_AT_3E79318
    assert X.group_code_hash("carddepth") == CARDDEPTH_HASH_AT_C07A987
    assert X.group_code_hash("tod") == TOD_HASH_AT_E046CBE


def test_8002_nan_shares_and_ranges(capsys):
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002" / "data.parquet")
    stream = R.review_stream(raw, X.MAX_CARD_REVIEWS)
    out = X._session(stream, None, None)
    nan_share = out.isna().mean()
    with capsys.disabled():
        print(f"\nuser 8002 rows={len(out)}")
        for c in X.SESSION_COLS:
            print(f"  {c}: NaN={int(out[c].isna().sum())} min={out[c].min():.4f} "
                  f"max={out[c].max():.4f} mean={out[c].mean():.4f}")
    # first row: dur_today_min is 0, the other four are NaN; every later row has no NaN
    assert out.iloc[0]['dur_today_min'] == 0 and out.iloc[0, 1:].isna().all()
    assert not out.iloc[1:].isna().any().any()
    later = out.iloc[1:]
    assert (out["dur_today_min"] >= 0).all() and (out["dur_today_min"] <= np.arange(len(out))).all()  # cap 1 min/row
    assert (later["fails_last20"] >= 0).all() and (later["fails_last20"] <= 20).all()
    assert (later["fail_streak_user"] >= 0).all() and (later["succ_streak_user"] >= 0).all()
    assert nan_share.max() <= 1.0 / len(out) + 1e-12


@pytest.mark.skipif(not (DATA / "revlogs" / "user_id=2060" / "data.parquet").is_file(),
                    reason="local data for user 2060 not present")
def test_timing_longest_train_user_2060(tmp_path):
    # 2060 has the most revlog rows (587,551) among local train users 2001-2300 (pyarrow metadata)
    t0 = time.perf_counter()
    X.user_group_table(2060, "session", data_dir=DATA, cache_dir=tmp_path / "cache")
    elapsed = time.perf_counter() - t0
    print(f"\nuser 2060 session user_group_table (cold cache dir): {elapsed:.2f}s")
    assert elapsed < 10.0
