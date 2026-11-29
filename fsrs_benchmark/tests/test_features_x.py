"""Tests for fsrs_benchmark/srsb/features_x.py (plan Phase 1, task 1.1): registry, cache hit/miss, alignment with
the base feature cache for users 2001 and 8002, a hand-computed toy check of the "ratios" formulas and the
past-only leak test. Only train users (2001-2300) and validation users (8001-8100) are read."""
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
REAL_USERS = (2001, 8002)


def _raw_toy():
    """8 reviews of 2 cards, time order. Card 1: days 0,1,3,7,13 (gaps 1,2,4,6). Card 2: days 0,3,7 (gaps 3,4).
    Columns as in a revlog: (card, day, rating, state, duration ms, elapsed_seconds, elapsed_days)."""
    rows = [
        (1, 0, 3, 0, 1000, -1, -1),         # r1  card1 first
        (2, 0, 1, 0, 2000, -1, -1),         # r2  card2 first (fail)
        (1, 1, 1, 1, 3000, 86400, 1),       # r3  card1 gap 1 (fail)
        (2, 3, 3, 1, 1000, 259200, 3),      # r4  card2 gap 3
        (1, 3, 3, 2, 1000, 172800, 2),      # r5  card1 gap 2
        (1, 7, 2, 1, 4000, 345600, 4),      # r6  card1 gap 4
        (2, 7, 3, 1, 2000, 345600, 4),      # r7  card2 gap 4
        (1, 13, 3, 0, 1000, 518400, 6),     # r8  card1 gap 6
    ]
    return pd.DataFrame(rows, columns=["card_id", "day_offset", "rating", "state", "duration",
                                       "elapsed_seconds", "elapsed_days"])


def _toy_stream():
    return R.review_stream(_raw_toy(), max_card_reviews=X.MAX_CARD_REVIEWS)


def _write_user(data_dir: Path, uid: int, raw: pd.DataFrame, scored: np.ndarray):
    """A fake srs-benchmark data dir with one user: revlog, seq cache (review_th + scored), no side tables."""
    (data_dir / "revlogs" / f"user_id={uid}").mkdir(parents=True)
    raw.to_parquet(data_dir / "revlogs" / f"user_id={uid}" / "data.parquet")
    (data_dir / "seq_cache").mkdir(parents=True)
    th = np.arange(1, len(raw) + 1, dtype=np.int64)
    np.savez(data_dir / "seq_cache" / f"u{uid}.npz", review_th=th, scored=np.asarray(scored, bool))


# ---- registry ----------------------------------------------------------------------------------------

def test_registry_and_columns():
    assert set(X.GROUPS) == set(X.GROUP_COLUMNS) == {"ratios", "carddepth", "tod", "interference", "weekday",
                                                       "session", "deckrecent", "profile", "siblings", "lags", "condrates", "condrates2", "sibwin"}
    assert X.group_columns("ratios") == ["el_over_gap1", "el_over_maxgap", "el_over_last_success_gap", "gap_ratio12"]
    with pytest.raises(KeyError):
        X.group_columns("nope")
    with pytest.raises(KeyError):
        X.user_group_table(5, "nope", data_dir=DATA, cache_dir=DATA / "unused")
    with pytest.raises(KeyError):
        X.group_code_hash("nope")


def test_group_key_is_per_group_and_ignores_other_groups(monkeypatch):
    before = X.group_code_hash("ratios")
    assert len(before) == 16
    monkeypatch.setitem(X.GROUPS, "dummy", lambda s, c, d: pd.DataFrame({"d": 0.0}, index=s.index))
    monkeypatch.setitem(X.GROUP_COLUMNS, "dummy", ["d"])
    assert X.group_code_hash("ratios") == before          # adding a group leaves ratios' cache valid
    assert X.group_code_hash("dummy") != before
    monkeypatch.setitem(X.GROUPS, "ratios", lambda s, c, d: X._ratios(s, c, d) * 1.0)   # changed group code
    assert X.group_code_hash("ratios") != before


# ---- ratios formulas on a hand-computed toy stream -----------------------------------------------------

# Expected values, rows r1..r8 (review_th 1..8), columns el_over_gap1, el_over_maxgap,
# el_over_last_success_gap, gap_ratio12. Derivations are in the comments of TOY_EXPECTED.
TOY_EXPECTED = np.array([
    [NAN, NAN, NAN, NAN],              # r1 first review of card 1
    [NAN, NAN, NAN, NAN],              # r2 first review of card 2
    [NAN, NAN, NAN, NAN],              # r3 second review of card 1: prev is a first review
    [NAN, NAN, NAN, NAN],              # r4 second review of card 2: prev is a first review
    [2.0, 2.0, NAN, NAN],              # r5 el 2, prev el 1 -> 2/1; max earlier gap 1 -> 2; last success is r1 (first)
    [2.0, 2.0, 2.0, 2.0],              # r6 el 4, prev el 2 -> 2; max earlier 2 -> 2; last success r5 (el 2) -> 2;
                                       #    gap_ratio12 = el(r5)=2 / el(r3)=1 -> 2
    [4 / 3, 4 / 3, 4 / 3, NAN],        # r7 card 2 el 4, prev el 3 -> 4/3; max earlier 3 -> 4/3; last success r4 (3)
                                       #    -> 4/3; prev r4 is 2nd review, before it r2 is first -> NaN
    [1.5, 1.5, 1.5, 2.0],              # r8 el 6, prev el 4 -> 1.5; max earlier 4 -> 1.5; last success r6 (4) -> 1.5;
                                       #    gap_ratio12 = el(r6)=4 / el(r5)=2 -> 2
])


def test_ratios_toy_values():
    stream = _toy_stream()
    assert list(stream.index) == list(range(1, 9))
    out = X._ratios(stream, None, None)
    assert list(out.columns) == X.RATIO_COLS and out.index.equals(stream.index)
    np.testing.assert_allclose(out.to_numpy(), TOY_EXPECTED, rtol=1e-12, equal_nan=True)


def test_ratios_toy_leak_free():
    X.assert_past_only(X._ratios, _toy_stream())


def test_leak_helper_catches_a_future_leak():
    def leaky(stream, cards, decks):
        out = X._ratios(stream, cards, decks)
        out["peek"] = stream["rating"].shift(-1).to_numpy(float)      # uses the next row's rating
        return out
    with pytest.raises(AssertionError):
        X.assert_past_only(leaky, _toy_stream())


def test_ratios_leak_real_user_sample():
    if not (DATA / "revlogs" / "user_id=2001" / "data.parquet").is_file():
        pytest.skip("local data for user 2001 not present")
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=2001" / "data.parquet")
    stream = R.review_stream(raw, X.MAX_CARD_REVIEWS).iloc[:400]
    X.assert_past_only(X._ratios, stream, positions=[0, 1, 2, 57, 150, 399])


# ---- cache: hit, miss on code change, selection of scored rows ----------------------------------------

def test_cache_hit_and_miss_on_code_change(tmp_path, monkeypatch):
    data = tmp_path / "data"
    cache = tmp_path / "cache"
    _write_user(data, 5, _raw_toy(), scored=[0, 0, 1, 1, 1, 1, 1, 1])
    calls = []
    real = X._ratios

    def counting(stream, cards, decks):
        calls.append(len(stream))
        return real(stream, cards, decks)

    monkeypatch.setitem(X.GROUPS, "ratios", counting)
    monkeypatch.setattr(X, "group_code_hash", lambda g: "a" * 16)
    first = X.user_group_table(5, "ratios", data_dir=data, cache_dir=cache)
    assert len(calls) == 1 and first.shape == (6, 4) and first.dtype == np.float32
    assert (cache / "ratios" / ("a" * 16) / "u5.npz").is_file()

    again = X.user_group_table(5, "ratios", data_dir=data, cache_dir=cache)     # hit: no recomputation
    assert len(calls) == 1
    np.testing.assert_array_equal(first, again)

    monkeypatch.setattr(X, "group_code_hash", lambda g: "b" * 16)                       # code changed: miss
    third = X.user_group_table(5, "ratios", data_dir=data, cache_dir=cache)
    assert len(calls) == 2 and (cache / "ratios" / ("b" * 16) / "u5.npz").is_file()
    np.testing.assert_array_equal(first, third)


def test_scored_rows_selected_in_stream_order(tmp_path):
    data = tmp_path / "data"
    _write_user(data, 5, _raw_toy(), scored=[0, 0, 1, 1, 1, 1, 1, 1])
    got = X.user_group_table(5, "ratios", data_dir=data, cache_dir=tmp_path / "cache")
    np.testing.assert_allclose(got, TOY_EXPECTED[2:], rtol=1e-6, equal_nan=True)


def test_missing_scored_row_raises(tmp_path):
    data = tmp_path / "data"
    _write_user(data, 5, _raw_toy(), scored=[1, 1, 1, 1, 1, 1, 1, 1])
    # drop the revlog's last row so review_th 8 is scored but absent from the stream
    raw = _raw_toy().iloc[:-1]
    raw.to_parquet(data / "revlogs" / "user_id=5" / "data.parquet")
    with pytest.raises(RuntimeError):
        X.user_group_table(5, "ratios", data_dir=data, cache_dir=tmp_path / "cache")


# ---- alignment with the base GBDT feature cache (real local users) ------------------------------------

@pytest.mark.parametrize("uid", REAL_USERS)
def test_alignment_with_base_cache(uid, tmp_path):
    base_path = V.cache_dir_for(DATA) / f"u{uid}.npz"
    seq_path = DATA / "seq_cache" / f"u{uid}.npz"
    if not (base_path.is_file() and seq_path.is_file()):
        pytest.skip("base feature cache or seq cache not built locally")
    with np.load(base_path) as z:
        base_y, base_n = z["y"].astype(np.int64), len(z["y"])
    with np.load(seq_path) as s:
        seq_y = s["y"].astype(np.int64)[s["scored"].astype(bool)]
    np.testing.assert_array_equal(seq_y, base_y)                    # the labels agree
    got = X.user_group_table(uid, "ratios", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert got.shape == (base_n, len(X.group_columns("ratios")))
    assert got.dtype == np.float32
    # second call is a cache hit and returns the same table
    np.testing.assert_array_equal(
        got, X.user_group_table(uid, "ratios", data_dir=DATA, cache_dir=tmp_path / "cache"))


def test_cache_misses_when_seq_cache_rebuilt(tmp_path, monkeypatch):
    import os
    data, cache = tmp_path / "data", tmp_path / "cache"
    _write_user(data, 5, _raw_toy(), scored=[0, 0, 1, 1, 1, 1, 1, 1])
    calls = []
    real = X._ratios
    monkeypatch.setitem(X.GROUPS, "ratios", lambda s, c, d: (calls.append(1), real(s, c, d))[1])
    X.user_group_table(5, "ratios", data_dir=data, cache_dir=cache)
    X.user_group_table(5, "ratios", data_dir=data, cache_dir=cache)
    assert len(calls) == 1                                          # hit
    seq = data / "seq_cache" / "u5.npz"
    st = seq.stat()
    os.utime(seq, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))      # the seq cache was rebuilt
    X.user_group_table(5, "ratios", data_dir=data, cache_dir=cache)
    assert len(calls) == 2                                          # miss, recomputed
