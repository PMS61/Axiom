"""Verifier tests for the "tod" group (plan Phase 2, task 2.3). Own toy stream: 3 cards interleaved, es exactly
multiples of 86400, es < 86400 same-day, es = 0 on a non-first row, a negative es on a non-first row, a card whose
cumulative es wraps past a day. Expected values are closed-form angles in degrees (angle = seconds / 240).
Also: past-only on toy and real user 8002, row-t rating/duration independence, cache keys of ratios and carddepth,
timing on user 2060 (longest local train user in 2001-2300), and NaN / range statistics on user 8002.
Reads only users 2060 and 8002."""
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


def _raw_toy():
    """Columns: card_id, day_offset, rating, state, duration (ms), elapsed_seconds, elapsed_days. Stream order = rows.
    q1 card3 first | q2 card4 first | q3 card3 es=172800 (2 days exactly) | q4 card4 es=90000 (1.0417 d)
    q5 card3 es=-1 on a non-first row | q6 card3 es=129600 (1.5 d) | q7 card4 es=410400 (4.75 d)
    q8 card5 first | q9 card5 same-day es=7200 (2 h), el 0 | q10 card3 es=280800 (3.25 d)
    q11 card5 es=0 on a non-first row (boundary: valid)."""
    rows = [
        (3, 0, 3, 0, 500, -1, -1),
        (4, 0, 2, 0, 700, -1, -1),
        (3, 2, 3, 1, 800, 172800, 2),
        (4, 1, 4, 1, 900, 90000, 1),
        (3, 2, 1, 1, 0, -1, 2),
        (3, 3, 3, 1, 600, 129600, 1),
        (4, 5, 3, 1, 500, 410400, 4),
        (5, 0, 3, 0, 1000, -1, -1),
        (5, 0, 3, 1, 0, 7200, 0),
        (3, 6, 4, 1, 900, 280800, 3),
        (5, 1, 2, 1, 300, 0, 1),
    ]
    return pd.DataFrame(rows, columns=["card_id", "day_offset", "rating", "state", "duration",
                                       "elapsed_seconds", "elapsed_days"])


def _toy_stream():
    return R.review_stream(_raw_toy(), max_card_reviews=X.MAX_CARD_REVIEWS)


def _sc(deg):
    r = np.deg2rad(deg)
    return float(np.sin(r)), float(np.cos(r))


# Columns: shift_sin, shift_cos, cum_sin, cum_cos, es_minus_days. Card 3 valid es: 172800 (q3), 129600 (q6),
# 280800 (q10): cum 172800 -> 0 deg; 302400 -> 180 deg; 583200 -> 270 deg. Card 4 valid es: 90000 (q4),
# 410400 (q7): cum 90000 -> 15 deg; 500400 -> 285 deg. Card 5 valid es: 7200 (q9), 0 (q11): cum 7200 -> 30 deg.
EXPECTED = np.array([
    [NAN] * 5,                                                              # q1 first
    [NAN] * 5,                                                              # q2 first
    [*_sc(0), *_sc(0), 0.0],                                                # q3 es 0 deg; es/86400-2 = 0
    [*_sc(15), *_sc(15), 1 / 24],                                           # q4 es 15 deg; 1.0417-1
    [NAN] * 5,                                                              # q5 es=-1 non-first
    [*_sc(180), *_sc(180), 0.5],                                            # q6 es 180 deg; 1.5-1
    [*_sc(270), *_sc(285), 0.75],                                           # q7 es 270; cum 285; 4.75-4
    [NAN] * 5,                                                              # q8 first
    [*_sc(30), *_sc(30), 1 / 12],                                           # q9 es 30 deg; 7200/86400-0
    [*_sc(90), *_sc(270), 0.25],                                            # q10 es 90; cum 270; 3.25-3
    [*_sc(0), *_sc(30), -1.0],                                              # q11 es 0 (valid); cum 30; 0-1
], dtype=float)


def test_toy_hand_values():
    stream = _toy_stream()
    assert list(stream.index) == list(range(1, 12))
    out = X._tod(stream, None, None)
    assert list(out.columns) == X.TOD_COLS and out.index.equals(stream.index)
    np.testing.assert_allclose(out.to_numpy(), EXPECTED, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_toy_past_only():
    X.assert_past_only(X._tod, _toy_stream())


def test_toy_direct_row_t_rating_and_duration():
    raw = _raw_toy()
    base = X._tod(R.review_stream(raw, X.MAX_CARD_REVIEWS), None, None)
    for pos in range(len(raw)):
        for col, new in (("rating", lambda v: v % 4 + 1), ("duration", lambda v: v + 12345)):
            r2 = raw.copy()
            r2.loc[pos, col] = new(r2.loc[pos, col])
            out = X._tod(R.review_stream(r2, X.MAX_CARD_REVIEWS), None, None)
            np.testing.assert_array_equal(base.iloc[pos].to_numpy(), out.iloc[pos].to_numpy(),
                                          err_msg=f"row {pos + 1} changed when its own {col} changed")


def test_toy_positive_control_later_es_changes_cum():
    """Changing row 3's es must change row 6's cumulative features (the direct check is not vacuous)."""
    raw = _raw_toy()
    base = X._tod(R.review_stream(raw, X.MAX_CARD_REVIEWS), None, None)
    raw2 = raw.copy()
    raw2.loc[2, "elapsed_seconds"] = 3600
    out = X._tod(R.review_stream(raw2, X.MAX_CARD_REVIEWS), None, None)
    assert base.loc[6, "tod_cum_sin"] != out.loc[6, "tod_cum_sin"]


def test_real_user_8002_past_only():
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002" / "data.parquet")
    X.assert_past_only(X._tod, R.review_stream(raw, X.MAX_CARD_REVIEWS))


def test_real_user_8002_row_t_direct():
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002" / "data.parquet")
    stream = R.review_stream(raw, X.MAX_CARD_REVIEWS)
    base = X._tod(stream, None, None)
    labels = list(stream.index)
    rng = np.random.default_rng(0)
    for pos in sorted(rng.choice(len(labels), size=25, replace=False)):
        th = labels[pos]
        s2 = stream.copy()
        s2.loc[th, "rating"] = s2.loc[th, "rating"] % 4 + 1
        s2.loc[th, "y"] = int(s2.loc[th, "rating"] >= 2)
        s2.loc[th, "duration"] = s2.loc[th, "duration"] + 999
        out = X._tod(s2, None, None)
        np.testing.assert_array_equal(base.loc[th].to_numpy(), out.loc[th].to_numpy(),
                                      err_msg=f"review_th {th} changed when its own outcome changed")


def test_ratios_and_carddepth_keys_unchanged():
    assert X.group_code_hash("ratios") == RATIOS_HASH_AT_3E79318
    assert X.group_code_hash("carddepth") == CARDDEPTH_HASH_AT_C07A987


def test_8002_nan_shares_and_range(capsys):
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002" / "data.parquet")
    stream = R.review_stream(raw, X.MAX_CARD_REVIEWS)
    out = X._tod(stream, None, None)
    n = len(out)
    nan_share = out.isna().mean()
    esd = out["es_minus_days"].dropna()
    big = int((esd.abs() > 1.5).sum())
    with capsys.disabled():
        print(f"\nuser 8002 rows={n}")
        for c in X.TOD_COLS:
            print(f"  NaN share {c}: {nan_share[c]:.4f}  ({int(out[c].isna().sum())} rows)")
        print(f"  es_minus_days: min={esd.min():.4f} max={esd.max():.4f} |x|>1.5 count={big}")
    first = stream["is_first"].to_numpy(bool)
    assert out.isna().all(axis=1)[first].all()          # every first review is NaN in all five columns
    assert big == 0


@pytest.mark.skipif(not (DATA / "revlogs" / "user_id=2060" / "data.parquet").is_file(),
                    reason="local data for user 2060 not present")
def test_timing_longest_train_user_2060(tmp_path):
    # 2060 has the most revlog rows (587,551) among local train users 2001-2300 (pyarrow metadata)
    t0 = time.perf_counter()
    X.user_group_table(2060, "tod", data_dir=DATA, cache_dir=tmp_path / "cache")
    elapsed = time.perf_counter() - t0
    print(f"\nuser 2060 tod user_group_table (cold cache dir): {elapsed:.2f}s")
    assert elapsed < 10.0
