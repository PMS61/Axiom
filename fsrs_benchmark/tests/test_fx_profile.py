"""Tests for the "profile" feature group (plan Phase 2, task 2.8): running learner-style features checked against a
brute-force reference and hand values on an 8-row toy stream (pairs count only once their next review is before t,
user fail-rate smoothing), the k-means label against the centroid file, the all-NaN label without the file, the
centroid fit (tiny: users 2001-2010 into tmp_path), the cache key following the file, the past-only leak test on the
toy stream and on real user 2001, alignment with the base cache on user 8002, and a timing check on user 2001.
Only train users 2001-2010 and validation user 8002 are read."""
import json
import time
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
FIT_USERS = range(2001, 2011)


def _raw_toy():
    """8 reviews in time order. Columns: card_id, day_offset, rating, state, duration (ms), elapsed_seconds,
    elapsed_days. Card 1: p1 (first), p3, p6, p8. Card 2: p2 (first), p4, p7. Card 3: p5 (first).
    Durations are 1000 * position."""
    rows = [
        (1, 0, 3, 0, 1000, -1, -1),
        (2, 0, 2, 0, 2000, -1, -1),
        (1, 1, 3, 1, 3000, 86400, 1),
        (2, 2, 2, 1, 4000, 172800, 2),
        (3, 2, 4, 0, 5000, -1, -1),
        (1, 3, 1, 1, 6000, 172800, 2),
        (2, 5, 4, 1, 7000, 259200, 3),
        (1, 5, 2, 1, 8000, 172800, 2),
    ]
    return pd.DataFrame(rows, columns=["card_id", "day_offset", "rating", "state", "duration",
                                       "elapsed_seconds", "elapsed_days"])


def _toy_stream():
    return R.review_stream(_raw_toy(), max_card_reviews=X.MAX_CARD_REVIEWS)


def _ref(stream):
    """Brute-force reference for PROFILE_FEAT_COLS, straight from the spec (no cumulative sums)."""
    rows = [dict(card=int(c), rating=int(r), first=bool(f), el=float(e), dur=float(d))
            for c, r, f, e, d in zip(stream["card_id"], stream["rating"], stream["is_first"],
                                     stream["elapsed_days"], stream["duration"])]
    out = []
    for t in range(len(rows)):
        nf = [e for e in rows[:t] if not e["first"]]
        n = len(nf)
        feat = {}
        for g in (1, 2, 3, 4):
            feat[f"share_g{g}"] = sum(e["rating"] == g for e in nf) / n if n else np.nan
        ufr = sum(e["rating"] == 1 for e in nf) / n if n else 0.1
        cnt = {2: [0, 0], 3: [0, 0], 4: [0, 0]}
        for j in range(t):
            prev = [i for i in range(j) if rows[i]["card"] == rows[j]["card"]]
            if not prev:
                continue
            p = rows[prev[-1]]
            if p["first"] or p["rating"] not in (2, 3, 4):
                continue
            cnt[p["rating"]][0] += 1
            cnt[p["rating"]][1] += int(rows[j]["rating"] == 1)
        for h, name in ((2, "hard_next_fail"), (3, "good_next_fail"), (4, "easy_next_fail")):
            feat[name] = (cnt[h][1] + 5 * ufr) / (cnt[h][0] + 5)
        lx = [np.log1p(e["el"]) for e in nf]
        feat["mean_log_el_user"] = float(np.mean(lx)) if n else np.nan
        feat["sd_log_el_user"] = float(np.std(lx)) if n else np.nan
        ds = [min(e["dur"], 60000.0) for e in nf]
        feat["dur_cv_user"] = float(np.std(ds) / np.mean(ds)) if n and np.mean(ds) > 0 else np.nan
        out.append([feat[c] for c in X.PROFILE_FEAT_COLS])
    return np.array(out, np.float64)


@pytest.fixture
def centroids(tmp_path, monkeypatch):
    """A centroid file fitted on the tiny set of users 2001-2010 in tmp_path, used by the group."""
    if not all((DATA / "revlogs" / f"user_id={u}" / "data.parquet").is_file() for u in FIT_USERS):
        pytest.skip("local data for users 2001-2010 not present")
    path = tmp_path / "profile_centroids.json"
    X.fit_profile_centroids(train_uids=FIT_USERS, k=X.PROFILE_K, seed=0, data_dir=DATA, out_path=path)
    monkeypatch.setattr(X, "PROFILE_CENTROIDS_PATH", path)
    return path


# ---- running features on the toy stream -------------------------------------------------------------

def test_toy_matches_reference():
    stream = _toy_stream()
    assert list(stream.index) == list(range(1, 9))
    got = X._profile_features(stream)
    assert list(got.columns) == X.PROFILE_FEAT_COLS and got.index.equals(stream.index)
    np.testing.assert_allclose(got.to_numpy(), _ref(stream), rtol=1e-12, atol=1e-12, equal_nan=True)


def test_toy_hand_values():
    out = X._profile_features(_toy_stream())
    assert out.loc[1, "hard_next_fail"] == pytest.approx(0.1)          # no earlier rows: fail rate 0.1
    assert out.loc[4, "hard_next_fail"] == pytest.approx(0.0)          # earlier nf rows: p3 (fail rate 0)
    assert out.loc[5, "share_g3"] == pytest.approx(0.5)                # earlier nf: p3 (g3), p4 (g2)
    assert out.loc[8, "share_g1"] == pytest.approx(0.25)               # earlier nf: p3, p4, p6 (g1), p7
    assert out.loc[6, "good_next_fail"] == pytest.approx(0.0)          # the good pair completes AT 6, not before
    assert out.loc[7, "good_next_fail"] == pytest.approx(4 / 9)        # pair (p3 -> p6 fail) now counts: (1+5/3)/6
    assert out.loc[7, "hard_next_fail"] == pytest.approx(1 / 3)        # hard pair completes at 7, not before
    assert out.loc[8, "hard_next_fail"] == pytest.approx(1.25 / 6)     # pair (p4 -> p7 pass): (0 + 5/4)/6
    assert out.loc[8, "good_next_fail"] == pytest.approx(0.375)        # (1 + 5/4)/6
    assert out.loc[8, "easy_next_fail"] == pytest.approx(0.25)         # no easy pairs: the fail rate 1/4


def test_toy_leak_free():
    X.assert_past_only(lambda s, c, d: X._profile_features(s), _toy_stream())


def test_leak_helper_catches_current_row_leak():
    def leaky(stream, cards, decks):
        out = X._profile_features(stream)
        out["peek_next_fail"] = (stream["rating"].shift(-1).to_numpy(float) == 1).astype(float)
        return out
    with pytest.raises(AssertionError):
        X.assert_past_only(leaky, _toy_stream())


# ---- the label, the file, the fit ---------------------------------------------------------------

def test_label_matches_centroid_file(centroids):
    stream = _toy_stream()
    out = X._profile(stream)
    assert list(out.columns) == X.PROFILE_COLS
    cen = json.loads(Path(centroids).read_text())
    mean, sd, C = np.array(cen["mean"]), np.array(cen["sd"]), np.array(cen["centroids"])
    V_ = X._profile_features(stream)[X.PROFILE_VEC_COLS].to_numpy(np.float64)
    for i in range(len(V_)):
        if not np.isfinite(V_[i]).all():
            assert np.isnan(out.iloc[i]["prof_k"]) and out.iloc[i][[f"prof_d{j}" for j in range(6)]].isna().all()
            continue
        d = np.sqrt((((V_[i] - mean) / sd - C) ** 2).sum(axis=1))
        assert out.iloc[i]["prof_k"] == d.argmin()
        np.testing.assert_allclose(out.iloc[i][[f"prof_d{j}" for j in range(6)]].to_numpy(float), d, rtol=1e-10)


def test_absent_file_gives_nan_label(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "PROFILE_CENTROIDS_PATH", tmp_path / "missing.json")
    out = X._profile(_toy_stream())
    assert out[["prof_k"] + [f"prof_d{j}" for j in range(6)]].isna().all().all()
    np.testing.assert_allclose(out[X.PROFILE_FEAT_COLS].to_numpy(), _ref(_toy_stream()), equal_nan=True, rtol=1e-12)


def test_fit_writes_file_and_is_deterministic(tmp_path):
    if not all((DATA / "revlogs" / f"user_id={u}" / "data.parquet").is_file() for u in FIT_USERS):
        pytest.skip("local data for users 2001-2010 not present")
    a = X.fit_profile_centroids(train_uids=FIT_USERS, k=6, seed=0, data_dir=DATA, out_path=tmp_path / "a.json")
    b = X.fit_profile_centroids(train_uids=FIT_USERS, k=6, seed=0, data_dir=DATA, out_path=tmp_path / "b.json")
    assert a["centroids"] == b["centroids"] and a["mean"] == b["mean"]
    assert a["k"] == 6 and len(a["centroids"]) == 6 and all(len(c) == 8 for c in a["centroids"])
    assert a["feature_names"] == X.PROFILE_VEC_COLS and a["n_users"] == len(a["train_uids"]) == 10
    assert json.loads((tmp_path / "a.json").read_text()) == a
    with pytest.raises(ValueError):
        X.fit_profile_centroids(train_uids=FIT_USERS, k=5, data_dir=DATA, out_path=tmp_path / "c.json")


def test_cache_key_follows_centroid_file(tmp_path, monkeypatch):
    p = tmp_path / "c.json"
    monkeypatch.setattr(X, "PROFILE_CENTROIDS_PATH", p)
    ratios_before = X.group_code_hash("ratios")
    k_absent = X.group_code_hash("profile")
    p.write_text(json.dumps({"v": 1}))
    k_one = X.group_code_hash("profile")
    p.write_text(json.dumps({"v": 2}))
    k_two = X.group_code_hash("profile")
    assert len({k_absent, k_one, k_two}) == 3
    assert X.group_code_hash("ratios") == ratios_before          # other groups do not depend on the file


# ---- real users -----------------------------------------------------------------------------------

def test_real_user_2001_leak_free(centroids):
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=2001" / "data.parquet")
    X.assert_past_only(X._profile, R.review_stream(raw, X.MAX_CARD_REVIEWS))


def test_alignment_with_base_cache_8002(tmp_path, centroids):
    uid = 8002
    base_path = V.cache_dir_for(DATA) / f"u{uid}.npz"
    seq_path = DATA / "seq_cache" / f"u{uid}.npz"
    if not (base_path.is_file() and seq_path.is_file()):
        pytest.skip("base feature cache or seq cache not built locally")
    with np.load(base_path) as z:
        base_n = len(z["y"])
    got = X.user_group_table(uid, "profile", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert got.shape == (base_n, len(X.group_columns("profile")))
    assert got.dtype == np.float32
    np.testing.assert_array_equal(
        got, X.user_group_table(uid, "profile", data_dir=DATA, cache_dir=tmp_path / "cache"))


def test_timing_user_2001(tmp_path, centroids):
    t0 = time.perf_counter()
    X.user_group_table(2001, "profile", data_dir=DATA, cache_dir=tmp_path / "cache")
    assert time.perf_counter() - t0 < 10.0
