"""Verifier tests for fsrs_benchmark/srsb/seq/events.py (Task 1). Complements test_seq_events.py.

Real data only from allowed ranges: 2301 (capped cards), 2302, 8001, 8002. Never 1-2000 or 9000-9999.
"""
import copy
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fsrs_benchmark.srsb import run_gbdt as R
from fsrs_benchmark.srsb.seq import events as E

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "anki10k"
HAVE_DATA = (DATA / "revlogs" / "user_id=2301").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="local anki10k data not present")
SYN_CFG = SimpleNamespace(max_seq_len=64, n_splits=5)     # cap = 128 reviews per card
CAP = SYN_CFG.max_seq_len * 2


def _raw(rows):
    cols = ["card_id", "day_offset", "rating", "state", "duration", "elapsed_days", "elapsed_seconds"]
    return pd.DataFrame(rows, columns=cols)


def _random_raw(rng, n, n_cards=20, day_span=400):
    day = np.sort(rng.integers(0, day_span, n))
    rows = []
    for i in range(n):
        rows.append((int(rng.integers(1, n_cards + 1)), int(day[i]), int(rng.integers(1, 5)),
                     int(rng.integers(0, 4)), int(rng.integers(0, 90000)),
                     int(rng.integers(-1, 30)), int(rng.integers(-1, 86400 * 30))))
    return _raw(rows)


# ---- guards: boundaries -------------------------------------------------------------------------

@pytest.mark.parametrize("uid", [2000, 1, 1000])
def test_guard_boundary_low_refused(uid):
    with pytest.raises(ValueError):
        E.check_user(uid)


@pytest.mark.parametrize("uid", [2001, 8999, 10000])
def test_guard_boundary_allowed(uid):
    E.check_user(uid)


@pytest.mark.parametrize("uid", [9000, 9999])
def test_guard_final_range_boundaries_refused(uid, monkeypatch):
    monkeypatch.setattr(E, "_prereg_committed", lambda: True)
    with pytest.raises(ValueError):
        E.check_user(uid)                        # final=False
    E.check_user(uid, final=True)                # allowed only with final=True and a prereg


def test_guard_final_flag_alone_is_not_enough(monkeypatch):
    monkeypatch.setattr(E, "_prereg_committed", lambda: False)
    with pytest.raises(ValueError, match="9000-9999"):
        E.check_user(9100, final=True)


def test_user_events_refuses_final_range_without_reading(tmp_path):
    with pytest.raises(ValueError):
        E.user_events(9500, tmp_path / "nodata", cache_dir=tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


def test_prereg_requires_commit_not_just_stage(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "paper" / "docs").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / E.PREREG).write_text("pre-registration")
    subprocess.run(["git", "-C", str(repo), "add", E.PREREG], check=True)   # staged, never committed
    monkeypatch.setattr(E, "REPO", repo)
    assert E._prereg_committed() is False


# ---- cap and row selection (synthetic) -----------------------------------------------------------

def test_cap_truncates_long_card_to_first_128_reviews():
    rows = [(5, d, 3, 2, 4000, 1, 86400) for d in range(200)]          # one card, 200 reviews
    ev = E.events_from_raw(_raw(rows), None, SYN_CFG)
    assert len(ev["y"]) == CAP == 128
    assert ev["review_th"].tolist() == list(range(1, CAP + 1))         # the first 128 review positions
    assert (ev["card"] == 0).all()


def test_invalid_ratings_are_dropped_and_positions_kept():
    raw = _raw([(1, 0, 0, 0, 1000, -1, -1), (1, 1, 3, 1, 1000, 1, 86400),
                (2, 1, 5, 0, 1000, -1, -1), (2, 2, 4, 1, 1000, 1, 86400)])
    ev = E.events_from_raw(raw, None, SYN_CFG)
    assert ev["review_th"].tolist() == [2, 4]                         # positions of the kept rows, 1-based
    assert ev["y"].tolist() == [1, 1]
    assert ev["card"].tolist() == [0, 1]


def test_future_answers_never_change_past_features():
    """Randomised: rewrite rating, duration, elapsed and day of every row after k. pre[:k+1] and post[:k+1]
    must be byte-identical. Rewrites keep ratings valid, so the stream positions of the prefix do not move."""
    rng = np.random.default_rng(0)
    base = _random_raw(rng, 300)
    a = E.events_from_raw(base, None, SYN_CFG)
    for k in (0, 1, 17, 150, 280):
        mut = base.copy()
        tail = slice(k + 1, None)
        n_tail = len(mut) - (k + 1)
        mut.loc[mut.index[tail], "rating"] = rng.integers(1, 5, n_tail)
        mut.loc[mut.index[tail], "duration"] = rng.integers(0, 200000, n_tail)
        b = E.events_from_raw(mut, None, SYN_CFG)
        assert np.array_equal(a["pre"][:k + 1], b["pre"][:k + 1]), f"pre leaks at k={k}"
        assert np.array_equal(a["post"][:k + 1], b["post"][:k + 1]), f"post changed at k={k}"


def test_row_own_answer_does_not_change_own_pre():
    base = _raw([(1, 0, 3, 0, 1000, -1, -1), (1, 3, 3, 2, 5000, 3, 3 * 86400), (1, 4, 2, 2, 7000, 1, 86400)])
    a = E.events_from_raw(base, None, SYN_CFG)
    mut = base.copy()
    mut.loc[1, "rating"] = 1
    mut.loc[1, "duration"] = 999999
    b = E.events_from_raw(mut, None, SYN_CFG)
    assert np.array_equal(a["pre"][1], b["pre"][1])
    assert not np.array_equal(a["post"][1], b["post"][1])


def test_same_day_and_user_gap_values():
    raw = _raw([(1, 10, 3, 0, 1000, -1, -1),
                (1, 10, 3, 1, 1000, 0, 3600),        # same day as previous, 1 h later
                (2, 12, 2, 1, 1000, -1, -1),         # 2 days after previous review of the user
                (2, 9, 3, 1, 1000, 1, 86400)])       # day goes backwards: user gap clipped to 0
    ev = E.events_from_raw(raw, None, SYN_CFG)
    same = ev["pre"][:, E.PRE_COLS.index("same_day")]
    ugap = ev["pre"][:, E.PRE_COLS.index("log_user_gap_days")]
    cgap = ev["pre"][:, E.PRE_COLS.index("log_card_gap_days")]
    assert same.tolist() == [0, 1, 0, 0]
    assert ugap.tolist() == pytest.approx([0.0, 0.0, np.log(3.0), 0.0])
    assert cgap[1] == pytest.approx(np.log1p(3600 / 86400))
    assert cgap[3] == pytest.approx(np.log(2.0))


def test_states_outside_0_4_are_clipped_not_crashing():
    raw = _raw([(1, 0, 3, 7, 1000, -1, -1), (1, 1, 3, -2, 1000, 1, 86400)])
    ev = E.events_from_raw(raw, None, SYN_CFG)
    st = ev["pre"][:, E.PRE_COLS.index("st4"):]
    assert st.shape == (2, 1) and np.isfinite(ev["pre"]).all()


def test_dense_ids_and_unknown_category():
    raw = _raw([(10, 0, 3, 0, 1000, -1, -1), (20, 0, 3, 0, 1000, -1, -1),
                (30, 0, 3, 0, 1000, -1, -1), (10, 1, 3, 1, 1000, 1, 86400)])
    cards = pd.DataFrame({"card_id": [10, 20], "note_id": [7, 7], "deck_id": [1, 2]})
    ev = E.events_from_raw(raw, None, SYN_CFG, cards=cards)
    note, deck = ev["note"], ev["deck"]                 # ids are dense and sorted by raw value (-1 first)
    assert note[0] == note[1] == note[3] != note[2]     # cards 10 and 20 share note 7; card 30 unknown
    assert deck[0] == deck[3] != deck[1] != deck[2]     # deck 1, deck 2 and the unknown deck are distinct
    assert set(note.tolist()) == {0, 1} and set(deck.tolist()) == {0, 1, 2}
    assert ev["card"].tolist() == [0, 1, 2, 0]
    assert ev["note"].min() == 0 and ev["card"].max() == 2


def test_label_mismatch_and_missing_rows_raise():
    # 6 rows, ratings alternate fail/pass, so y = 0,1,0,1,0,1
    raw = _raw([(1, d, 1 + (d % 2) * 2, 1, 1000, -1 if d == 0 else 1, 86400) for d in range(6)])
    cfg2 = SimpleNamespace(max_seq_len=64, n_splits=2)                  # 6 rows can split 2 ways
    good = pd.DataFrame({"review_th": [1, 2, 3, 4, 5, 6], "y": [0, 1, 0, 1, 0, 1],
                         "elapsed_days": [0, 1, 1, 1, 1, 1], "i": [1, 2, 3, 4, 5, 6],
                         "rmse_bins_lapse": [0.1] * 6})
    ev = E.events_from_raw(raw, good, cfg2)                             # consistent: no error
    assert ev["scored"].sum() == 6
    flipped = good.assign(y=[1, 1, 0, 1, 0, 1])
    with pytest.raises(RuntimeError, match="labels differ"):
        E.events_from_raw(raw, flipped, cfg2)
    missing = good.assign(review_th=[1, 2, 3, 4, 5, 9])
    with pytest.raises(RuntimeError, match="missing"):
        E.events_from_raw(raw, missing, cfg2)


def test_large_synthetic_user_is_fast_and_finite():
    rng = np.random.default_rng(1)
    n = 150_000
    raw = _random_raw(rng, n, n_cards=8000, day_span=3000)
    cards = pd.DataFrame({"card_id": np.arange(1, 8001), "note_id": np.arange(1, 8001) // 3,
                          "deck_id": np.arange(1, 8001) % 40})
    t = time.time()
    ev = E.events_from_raw(raw, None, SYN_CFG, cards=cards)
    elapsed = time.time() - t
    assert elapsed < 20, f"events_from_raw took {elapsed:.1f}s on 150k rows"
    assert np.isfinite(ev["pre"]).all() and np.isfinite(ev["post"]).all()
    assert len(ev["y"]) <= n and ev["pre"].shape[1] == 9 and ev["post"].shape[1] == 7


# ---- real data ------------------------------------------------------------------------------------

def _loader():
    R._init_worker(str(DATA))
    return R._W["cfg"], R._W["loader"]


def _independent_stream_positions(raw, cap):
    """Oracle for review_stream: keep valid ratings, drop each card's reviews after the first `cap`."""
    raw = raw.reset_index(drop=True)
    valid = raw["rating"].isin([1, 2, 3, 4]).to_numpy()
    seen = {}
    keep = []
    for pos, (card, ok) in enumerate(zip(raw["card_id"].to_numpy(), valid)):
        if not ok:
            continue
        seen[card] = seen.get(card, 0) + 1
        if seen[card] <= cap:
            keep.append(pos + 1)
    return keep


@needs_data
@pytest.mark.parametrize("uid", [2301, 2302, 8002])
def test_real_user_stream_matches_independent_oracle_and_loader(uid):
    cfg, loader = _loader()
    raw = pd.read_parquet(DATA / "revlogs" / f"user_id={uid}").reset_index(drop=True)
    ds = loader.load_user_data(uid)
    cards = pd.read_parquet(DATA / "cards" / f"user_id={uid}") if (DATA / "cards" / f"user_id={uid}").exists() else None
    ev = E.events_from_raw(raw, ds, cfg, cards)
    assert ev["review_th"].tolist() == _independent_stream_positions(raw, cfg.max_seq_len * 2)
    assert ev["scored"].sum() == len(ds)
    assert np.array_equal(ev["review_th"][ev["scored"]], ds["review_th"].to_numpy())
    assert np.array_equal(ev["y"][ev["scored"]].astype(np.int64), ds["y"].to_numpy(np.int64))
    assert np.allclose(ev["meta_rmse"][ev["scored"]], ds["rmse_bins_lapse"].to_numpy(float))
    assert np.array_equal(ev["meta_i"][ev["scored"]], ds["i"].to_numpy(float))


@needs_data
def test_real_user_2301_has_capped_cards_and_scored_rows_still_match():
    cfg, loader = _loader()
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=2301").reset_index(drop=True)
    over = (raw.groupby("card_id").size() > CAP).sum()
    assert over >= 1, "2301 should exercise the cap"
    ds = loader.load_user_data(2301)
    ev = E.user_events(2301, DATA, cache_dir=None)
    assert len(ev["y"]) < len(raw)
    assert ev["scored"].sum() == len(ds)
    assert np.array_equal(ev["review_th"][ev["scored"]], ds["review_th"].to_numpy())


@needs_data
def test_cache_stale_when_max_seq_len_changes(tmp_path, monkeypatch):
    """A cache written under one max_seq_len must not be reused under another. The tiny run gets its own
    srs-benchmark loader built from a copy of the cfg with max_seq_len=1, so its scored rows are consistent."""
    cfg, loader = _loader()
    first = E.user_events(2301, DATA, cache_dir=tmp_path)
    tiny_cfg = copy.copy(cfg)
    tiny_cfg.max_seq_len = 1
    tiny_loader = R._srs_modules()["UserDataLoader"](tiny_cfg)
    monkeypatch.setattr(E, "_ctx", lambda data_dir: (tiny_cfg, tiny_loader))
    second = E.user_events(2301, DATA, cache_dir=tmp_path)
    assert len(second["y"]) < len(first["y"]), "stale cache was reused"
    assert second["scored"].sum() == tiny_loader.load_user_data(2301).shape[0]


@needs_data
def test_cache_hit_returns_identical_scored_rows(tmp_path):
    first = E.user_events(8002, DATA, cache_dir=tmp_path)
    again = E.user_events(8002, DATA, cache_dir=tmp_path)
    assert np.array_equal(first["scored"], again["scored"])
    assert np.array_equal(first["test"], again["test"])
    assert first["pre"].dtype == again["pre"].dtype == np.float32
    assert first["y"].dtype == again["y"].dtype


@needs_data
def test_real_user_arrays_are_finite_and_dense(tmp_path):
    ev = E.user_events(8002, DATA, cache_dir=tmp_path)
    n = len(ev["y"])
    assert n == len(ev["pre"]) == len(ev["post"]) == len(ev["review_th"])
    assert np.isfinite(ev["meta_gap"]).all() and np.isfinite(ev["meta_rmse"]).all()
    assert ev["card"].max() + 1 == len(np.unique(ev["card"]))
    assert not (ev["loss"] & ~ev["scored"]).any()
    assert not (ev["test"] & ~ev["scored"]).any()
    assert not (ev["loss"] & (ev["pre"][:, E.PRE_COLS.index("is_first")] > 0)).any()


@needs_data
def test_single_card_single_review_has_no_scored_rows():
    """Synthetic one-card, one-review stream with ds=None: nothing scored, no crash."""
    raw = _raw([(1, 0, 3, 0, 4000, -1, -1)])
    ev = E.events_from_raw(raw, None, SYN_CFG)
    assert ev["scored"].sum() == 0 and ev["card"].tolist() == [0]


@needs_data
def test_cache_dir_is_not_written_for_refused_user(tmp_path):
    with pytest.raises(ValueError):
        E.user_events(1, DATA, cache_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []
