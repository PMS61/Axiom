"""Tests for fsrs_benchmark/srsb/seq/events.py: user guards, event features (finite, past-only), scored rows
equal to srs-benchmark's loader rows, edge values, users without scored rows, and the npz cache.
Real data: local user 2301 (never 1-2000 or 9000-9999). Synthetic checks need no data."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fsrs_benchmark.srsb import run_gbdt as R
from fsrs_benchmark.srsb.seq import events as E

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "anki10k"
REAL_USER = 2301
needs_data = pytest.mark.skipif(not (DATA / "revlogs" / f"user_id={REAL_USER}").exists(),
                                reason="local anki10k data not present")
SYN_CFG = SimpleNamespace(max_seq_len=64, n_splits=5)


def _real_cfg_and_loader():
    R._init_worker(str(DATA))
    return R._W["cfg"], R._W["loader"]


def _synthetic_raw(rows):
    cols = ["card_id", "day_offset", "rating", "state", "duration", "elapsed_days", "elapsed_seconds"]
    return pd.DataFrame(rows, columns=cols)


# ---- guards -----------------------------------------------------------------------------------

@pytest.mark.parametrize("uid", [1, 1000, 2000])
def test_guard_refuses_1_to_2000(uid):
    with pytest.raises(ValueError):
        E.check_user(uid)
    with pytest.raises(ValueError):
        E.check_user(uid, final=True)


def test_guard_refuses_final_range_without_prereg():
    with pytest.raises(ValueError):
        E.check_user(9500)                       # final=False always refuses 9000-9999
    if not E._prereg_committed():                # the real file is absent until the pre-registration is committed
        with pytest.raises(ValueError):
            E.check_user(9500, final=True)


def test_guard_final_range_needs_tracked_prereg(monkeypatch):
    monkeypatch.setattr(E, "_prereg_committed", lambda: False)
    with pytest.raises(ValueError):
        E.check_user(9500, final=True)
    monkeypatch.setattr(E, "_prereg_committed", lambda: True)
    E.check_user(9500, final=True)
    with pytest.raises(ValueError):              # the 1-2000 refusal does not depend on the prereg
        E.check_user(1500, final=True)


def test_guard_allows_validation_and_train_users():
    E.check_user(2301)
    E.check_user(8150)


def test_user_events_refuses_before_reading(tmp_path):
    with pytest.raises(ValueError):
        E.user_events(1500, tmp_path / "missing_data", cache_dir=tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


# ---- real local user ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_events(tmp_path_factory):
    if not (DATA / "revlogs" / f"user_id={REAL_USER}").exists():
        pytest.skip("local anki10k data not present")
    return E.user_events(REAL_USER, DATA, cache_dir=tmp_path_factory.mktemp("cache"))


@needs_data
def test_shapes_and_finite(real_events):
    ev = real_events
    n = len(ev["y"])
    assert ev["pre"].shape == (n, len(E.PRE_COLS)) == (n, 9)
    assert ev["post"].shape == (n, len(E.POST_COLS)) == (n, 7)
    assert ev["pre"].dtype == np.float32 and ev["post"].dtype == np.float32
    assert np.isfinite(ev["pre"]).all() and np.isfinite(ev["post"]).all()
    assert ev["card"].min() == 0 and ev["card"].max() == len(np.unique(ev["card"])) - 1
    assert ev["note"].min() == 0 and ev["deck"].min() == 0


@needs_data
def test_scored_rows_match_loader(real_events):
    ev = real_events
    cfg, loader = _real_cfg_and_loader()
    ds = loader.load_user_data(REAL_USER)
    assert ev["scored"].sum() == len(ds)
    assert ev["test"].sum() == R.test_row_mask(len(ds), cfg.n_splits).sum()
    assert np.array_equal(ev["review_th"][ev["scored"]], ds["review_th"].to_numpy())
    assert np.array_equal(ev["y"][ev["scored"]].astype(np.int64), ds["y"].to_numpy(np.int64))
    test_th = ds["review_th"].to_numpy()[R.test_row_mask(len(ds), cfg.n_splits)]
    assert np.array_equal(ev["review_th"][ev["test"]], test_th)
    assert (ev["loss"] <= ev["scored"]).all()


@needs_data
def test_pre_is_past_only(real_events):
    """Changing the rating and duration of one review leaves every pre row unchanged (pre never sees the
    answer) and changes only that review's post row among the earlier rows (post[:k] unchanged)."""
    cfg, _ = _real_cfg_and_loader()
    raw = pd.read_parquet(DATA / "revlogs" / f"user_id={REAL_USER}").reset_index(drop=True)
    a = real_events
    k = 5000
    idx = int(a["review_th"][k]) - 1                 # raw position of stream row k
    changed = raw.copy()
    changed.at[idx, "rating"] = int(raw.at[idx, "rating"] % 4) + 1
    changed.at[idx, "duration"] = int(raw.at[idx, "duration"]) + 12345
    cards = pd.read_parquet(DATA / "cards" / f"user_id={REAL_USER}")
    decks = pd.read_parquet(DATA / "decks" / f"user_id={REAL_USER}")
    b = E.events_from_raw(changed, None, cfg, cards, decks)
    assert np.array_equal(a["review_th"], b["review_th"])
    assert np.array_equal(a["pre"], b["pre"])
    assert np.array_equal(a["post"][:k], b["post"][:k])
    assert not np.array_equal(a["post"][k], b["post"][k])


@needs_data
def test_cache_roundtrip(tmp_path):
    """user_events writes <cache>/u<uid>.npz on the first call and reads the same arrays back on the second."""
    first = E.user_events(REAL_USER, DATA, cache_dir=tmp_path)
    assert (tmp_path / f"u{REAL_USER}.npz").exists()
    again = E.user_events(REAL_USER, DATA, cache_dir=tmp_path)
    assert set(again) == set(first)
    for k in first:
        assert np.array_equal(again[k], first[k]), k


# ---- synthetic edge cases ------------------------------------------------------------------------

def test_edge_values_finite_and_flagged():
    raw = _synthetic_raw([
        (1, 0, 3, 0, 0, -1, -1),          # first review, duration 0, negative elapsed on a first review
        (1, 1, 1, 2, 200000, 1, 86400),   # over the 60 s cap, one day later
        (2, 1, 4, 0, 60000, -1, -1),      # exactly at the cap, first review of card 2
        (1, 1, 2, 1, 5000, 0, -3),        # same day, negative elapsed_seconds on a non-first review
    ])
    ev = E.events_from_raw(raw, None, SYN_CFG)
    assert np.isfinite(ev["pre"]).all() and np.isfinite(ev["post"]).all()
    cap = ev["post"][:, E.POST_COLS.index("dur_capped")]
    assert cap.tolist() == [0, 1, 1, 0]
    logd = ev["post"][:, E.POST_COLS.index("log_dur_s")]
    assert logd[0] == 0 and np.isclose(logd[1], np.log1p(60.0)) and np.isclose(logd[2], np.log1p(60.0))
    gap = ev["pre"][:, E.PRE_COLS.index("log_card_gap_days")]
    assert gap.tolist() == pytest.approx([0.0, np.log(2.0), 0.0, 0.0])
    same = ev["pre"][:, E.PRE_COLS.index("same_day")]
    assert same.tolist() == [0, 0, 0, 1]
    first = ev["pre"][:, E.PRE_COLS.index("is_first")]
    assert first.tolist() == [1, 0, 1, 0]
    ugap = ev["pre"][:, E.PRE_COLS.index("log_user_gap_days")]
    assert ugap.tolist() == pytest.approx([0.0, np.log(2.0), 0.0, 0.0])


def test_user_without_scored_rows():
    # one card, one review: nothing is scored, and nothing crashes
    raw = _synthetic_raw([(7, 0, 3, 0, 4000, -1, -1)])
    ev = E.events_from_raw(raw, None, SYN_CFG)
    assert ev["scored"].sum() == 0 and ev["test"].sum() == 0 and ev["loss"].sum() == 0
    assert len(ev["y"]) == 1 and ev["card"].tolist() == [0]
    # two cards, first reviews only: still no scored rows
    raw2 = _synthetic_raw([(1, 0, 3, 0, 4000, -1, -1), (2, 0, 2, 0, 4000, -1, -1)])
    ev2 = E.events_from_raw(raw2, None, SYN_CFG)
    assert ev2["scored"].sum() == 0 and np.isfinite(ev2["pre"]).all()


def test_missing_or_empty_side_tables_read_as_none(tmp_path):
    """Regression (Kaggle run 2026-11-19): users without a cards file on the Hub left an empty user_id=N
    directory; reading it gave a table with no columns and events_from_raw raised KeyError 'card_id'."""
    from fsrs_benchmark.srsb.seq.events import _read_opt
    d = tmp_path / "cards" / "user_id=5"
    d.mkdir(parents=True)
    assert _read_opt(d, "card_id") is None                       # empty directory
    assert _read_opt(tmp_path / "nope", "card_id") is None        # missing
    pd.DataFrame({"x": [1]}).to_parquet(d / "data.parquet")
    assert _read_opt(d, "card_id") is None                       # no key column
    pd.DataFrame({"card_id": [1], "deck_id": [2], "note_id": [3]}).to_parquet(d / "data.parquet")
    assert _read_opt(d, "card_id") is not None
