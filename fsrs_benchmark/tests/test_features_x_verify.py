"""Verifier tests for features_x.py (plan Phase 1, task 1.1). Independent of the builder's tests: an edge-case toy
stream with hand-derived numbers, the past-only rule on real users 2001 and 8002 (train/validation only), alignment
of the cached table with the base GBDT cache (elapsed_days of every scored row), and a leaky group that must fail."""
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


def _toy_raw():
    """Two cards. Card A (10): fail, same-day success, fail after 2, success after 3, same-day success, success
    after 4. Card B (20): fail, fail after 1, fail same-day (only failures). Columns as in a revlog."""
    rows = [
        # card, day, rating, state, dur, elapsed_seconds, elapsed_days
        (10, 0, 1, 0, 1000, -1, -1),        # r1  A first, fail
        (20, 0, 1, 0, 1000, -1, -1),        # r2  B first, fail
        (10, 0, 3, 1, 1000, 0, 0),          # r3  A same day, success, el 0
        (20, 1, 1, 1, 1000, 86400, 1),      # r4  B el 1, fail
        (10, 2, 1, 1, 1000, 172800, 2),     # r5  A el 2, fail
        (10, 5, 3, 1, 1000, 259200, 3),     # r6  A el 3, success
        (10, 5, 4, 1, 1000, 0, 0),          # r7  A same day, success, el 0
        (20, 1, 1, 1, 1000, 0, 0),          # r8  B same day, fail, el 0
        (10, 9, 2, 1, 1000, 345600, 4),     # r9  A el 4, success
    ]
    return pd.DataFrame(rows, columns=["card_id", "day_offset", "rating", "state", "duration",
                                       "elapsed_seconds", "elapsed_days"])


# Hand-derived (see the derivation in the comments; el = elapsed_days of the row):
#   r5 (A, el 2): prev r3 el 0 -> gap1 = 2/1; max earlier el 0 -> maxgap 2/1; last success r3 el 0 -> 2/1;
#                 prev r3 is 2nd review, before it r1 is first -> gap12 NaN.
#   r6 (A, el 3): prev r5 el 2 -> 3/2; max earlier 2 -> 3/2; last success r3 (r5 failed) el 0 -> 3/1;
#                 gap12 = el(r5)=2 / max(el(r3)=0,1) = 2.
#   r7 (A, el 0): prev r6 el 3 -> 0/3; max earlier 3 -> 0; last success r6 el 3 -> 0; gap12 = 3/max(2,1) = 1.5.
#   r8 (B, el 0): prev r4 el 1 -> 0/1; max earlier 1 -> 0; no success on B -> NaN; gap12 NaN (prev2 first).
#   r9 (A, el 4): prev r7 el 0 -> 4/1; max earlier 3 -> 4/3; last success r7 el 0 -> 4/1; gap12 = 0/max(3,1) = 0.
#   r3, r4: second reviews whose prev is a first review -> gap1 NaN; r1, r2 first reviews -> all NaN.
TOY_EXPECTED = np.array([
    [NAN, NAN, NAN, NAN],     # r1
    [NAN, NAN, NAN, NAN],     # r2
    [NAN, NAN, NAN, NAN],     # r3
    [NAN, NAN, NAN, NAN],     # r4
    [2.0, 2.0, 2.0, NAN],     # r5
    [1.5, 1.5, 3.0, 2.0],     # r6
    [0.0, 0.0, 0.0, 1.5],     # r7
    [0.0, 0.0, NAN, NAN],     # r8  card with only failures
    [4.0, 4.0 / 3.0, 4.0, 0.0],  # r9
])


def _stream():
    return R.review_stream(_toy_raw(), X.MAX_CARD_REVIEWS)


def test_ratios_hand_computed_edge_cases():
    s = _stream()
    assert list(s.index) == list(range(1, 10))
    out = X._ratios(s, None, None)
    np.testing.assert_allclose(out.to_numpy(), TOY_EXPECTED, rtol=1e-12, equal_nan=True)
    assert out.dtypes.eq(np.float64).all()


def test_ratios_side_tables_do_not_change_result():
    s = _stream()
    cards = pd.DataFrame({"card_id": [10, 20], "note_id": [1, 2], "deck_id": [7, 8]})
    decks = pd.DataFrame({"deck_id": [7, 8], "parent_id": [0, 0], "preset_id": [1, 1]})
    a = X._ratios(s, None, None).to_numpy()
    b = X._ratios(s, cards, decks).to_numpy()
    np.testing.assert_array_equal(a, b)


def test_ratios_toy_past_only_and_index():
    s = _stream()
    X.assert_past_only(X._ratios, s)                       # every row, all three perturbations
    out = X._ratios(s, None, None)
    assert out.index.equals(s.index)


def test_leak_helper_catches_own_row_outcome_leak():
    # uses the row's OWN success flag: must fail check (b) at that row
    def leaky(stream, cards, decks):
        out = X._ratios(stream, cards, decks)
        out["own_y"] = stream["y"].to_numpy(float)
        return out
    with pytest.raises(AssertionError):
        X.assert_past_only(leaky, _stream())


def test_leak_helper_catches_appended_rows_leak():
    # uses the cumulative count of the whole stream: changes when rows are appended after t (check (c)/(a))
    def leaky(stream, cards, decks):
        out = X._ratios(stream, cards, decks)
        out["n_total"] = float(len(stream))
        return out
    with pytest.raises(AssertionError):
        X.assert_past_only(leaky, _stream())


def test_leak_helper_catches_future_card_outcome_leak():
    # per-card mean rating over the WHOLE card (includes later rows): must fail
    def leaky(stream, cards, decks):
        out = X._ratios(stream, cards, decks)
        out["card_mean_y"] = stream.groupby("card_id")["y"].transform("mean").to_numpy(float)
        return out
    with pytest.raises(AssertionError):
        X.assert_past_only(leaky, _stream())


@pytest.mark.parametrize("uid", [2001, 8002])
def test_past_only_on_real_user(uid):
    raw_path = DATA / "revlogs" / f"user_id={uid}" / "data.parquet"
    if not raw_path.is_file():
        pytest.skip("local data not present")
    raw = pd.read_parquet(raw_path)
    s = R.review_stream(raw, X.MAX_CARD_REVIEWS)
    cards = X._read_side(DATA / "cards" / f"user_id={uid}")
    decks = X._read_side(DATA / "decks" / f"user_id={uid}")
    # 60 rows spread over the whole stream, plus the first rows of a card's life and a few late rows
    pos = sorted(set(np.linspace(0, len(s) - 1, 60).astype(int).tolist() + [0, 1, 2, len(s) - 2, len(s) - 1]))
    X.assert_past_only(X._ratios, s, cards, decks, positions=pos)


def test_real_user_stream_facts():
    # the formulas assume: no negative elapsed_days on non-first reviews, ratings in 1-4
    for uid in (2001, 8002):
        raw = pd.read_parquet(DATA / "revlogs" / f"user_id={uid}" / "data.parquet")
        s = R.review_stream(raw, X.MAX_CARD_REVIEWS)
        assert (s.loc[~s.is_first, "elapsed_days"] >= 0).all()
        assert s["rating"].isin([1, 2, 3, 4]).all()


@pytest.mark.parametrize("uid", [2001, 8002])
def test_alignment_real_user_elapsed_days_and_labels(uid, tmp_path):
    base = V.cache_dir_for(DATA) / f"u{uid}.npz"
    seq = DATA / "seq_cache" / f"u{uid}.npz"
    if not (base.is_file() and seq.is_file()):
        pytest.skip("caches not present")
    raw = pd.read_parquet(DATA / "revlogs" / f"user_id={uid}" / "data.parquet")
    s = R.review_stream(raw, X.MAX_CARD_REVIEWS)
    with np.load(seq) as z:
        keys = z["review_th"][z["scored"].astype(bool)]
    with np.load(base) as z:
        meta_el, meta_y, y = z["meta_elapsed_days"], z["meta_y"], z["y"].astype(np.int64)
    # row by row: the base cache's elapsed_days and labels are those of the stream rows at the scored keys
    np.testing.assert_array_equal(s.loc[keys, "elapsed_days"].to_numpy(float), meta_el)
    np.testing.assert_array_equal(s.loc[keys, "y"].to_numpy(float), meta_y)
    np.testing.assert_array_equal(s.loc[keys, "y"].to_numpy(np.int64), y)
    got = X.user_group_table(uid, "ratios", data_dir=DATA, cache_dir=tmp_path)
    assert got.shape == (len(y), 4) and got.dtype == np.float32
    # the table is the group evaluated on the full stream, selected at the keys
    full = X._ratios(s, X._read_side(DATA / "cards" / f"user_id={uid}"),
                     X._read_side(DATA / "decks" / f"user_id={uid}"))
    np.testing.assert_array_equal(got, full.loc[keys].to_numpy(np.float32))


def test_cache_key_is_per_code_hash(tmp_path, monkeypatch):
    # two code hashes write to two directories and do not overwrite each other
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002" / "data.parquet") if (
        DATA / "revlogs" / "user_id=8002" / "data.parquet").is_file() else None
    if raw is None:
        pytest.skip("local data not present")
    monkeypatch.setattr(X, "group_code_hash", lambda g: "1" * 16)
    X.user_group_table(8002, "ratios", data_dir=DATA, cache_dir=tmp_path)
    monkeypatch.setattr(X, "group_code_hash", lambda g: "2" * 16)
    X.user_group_table(8002, "ratios", data_dir=DATA, cache_dir=tmp_path)
    assert (tmp_path / "ratios" / ("1" * 16) / "u8002.npz").is_file()
    assert (tmp_path / "ratios" / ("2" * 16) / "u8002.npz").is_file()
