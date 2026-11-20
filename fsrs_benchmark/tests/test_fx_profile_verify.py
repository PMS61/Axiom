"""Verifier tests for the "profile" group (plan Phase 2, task 2.8). Own 9-row toy with two cards (a pair whose next review
is row t must not count at t, a pair whose next review is strictly before t counts from t+1, an easy pair and a good
pair, first rows, a 70000 ms duration that is capped, a 0 ms duration). Expected values are explicit: shares, smoothed
next-review fail rates and moments written out from the rules. Also: k-means label wiring against a temporary
centroid file (current running vector, saved standardization), past-only on toy and real user 8002, row-t
independence, the centroid file (fit on train users 2001-2300 only), cache key following the file and other groups'
keys unchanged vs their commits, timing on user 2060 (longest local train user in 2001-2300), and 8002 statistics.
Reads only users 2060 and 8002 (and the centroid file)."""
import json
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
CENTROIDS = REPO / "results" / "srsb_fx" / "profile_centroids.json"

RATIOS_HASH_AT_3E79318 = "808280db2707297c"
CARDDEPTH_HASH_AT_C07A987 = "dfd4b914cecbbf94"
TOD_HASH_AT_E046CBE = "5ad243849c1f6480"
INTERF_HASH_AT_2170081 = "5816298064ed87eb"
WEEKDAY_HASH_AT_CFF4DB8 = "e3ddc78edd578703"
SESSION_HASH_AT_FC06D19 = "4d38fddd99f4cbdb"
DECKRECENT_HASH_AT_1315D5A = "e3d2218bc2d91cd2"

# (card_id, rating, duration ms, elapsed_days); card 1 and card 2 alternate; first reviews: rows 1 and 2
_ROWS = [
    (1, 3, 1000, -1),      # r1 first (card 1)
    (2, 2, 2000, -1),      # r2 first (card 2)
    (1, 2, 70000, 1),      # r3 nf, grade 2 (hard): its next review is r4
    (1, 1, 4000, 2),       # r4 nf, grade 1 (fail): next review of card 1 is r6
    (2, 4, 6000, 3),       # r5 nf, grade 4 (easy): next review of card 2 is r7
    (1, 4, 0, 1),          # r6 nf, grade 4 (easy): next review r8
    (2, 3, 3000, 1),       # r7 nf, grade 3 (good): next review r9
    (1, 1, 8000, 2),       # r8 nf, grade 1 (fail)
    (2, 2, 1000, 1),       # r9 nf, grade 2 (hard)
]


def _raw_toy():
    rows = [(c, 0 if i < 2 else i - 1, g, 0, d, -1 if el < 0 else 86400 * el, el)
            for i, (c, g, d, el) in enumerate(_ROWS)]
    return pd.DataFrame(rows, columns=["card_id", "day_offset", "rating", "state", "duration",
                                       "elapsed_seconds", "elapsed_days"])


def _toy_stream():
    return R.review_stream(_raw_toy(), max_card_reviews=X.MAX_CARD_REVIEWS)


_L1, _L2, _L3 = np.log1p(1), np.log1p(2), np.log1p(3)


def _pop(vals):
    a = np.asarray(vals, float)
    return float(a.mean()), float(a.std(ddof=0))


# Hand-derived rows r1..r9, columns: share_g1..4, hard, good, easy, mean_log_el, sd_log_el, dur_cv.
#  Shares over earlier non-first rows (r3 g2; r4 g1; r5 g4; r6 g4; r7 g3; r8 g1).
#  u = earlier fail rate over non-first rows (0.1 if none): r3 0.1; r4 0 (r3 not a fail); r5 1/2; r6 1/3; r7 1/4;
#      r8 1/5; r9 2/6 (fails r4, r8).
#  Pairs (earlier row, next row of the same card): (r3,r4) hard, next fail; (r6,r8) easy, next fail; (r5,r7) easy,
#      next OK; (r7,r9) good, next OK. A pair counts only when its next row is strictly before t.
#      (r3,r4) counts from r5; (r5,r7) from r8; (r6,r8) from r9; (r7,r9) never in this toy.
#  hard  = (fails + 5u)/(n + 5): r3 .1; r4 0 (the pair with next r4 is NOT counted at r4); r5 (1+2.5)/6 = 7/12;
#          r6 (1+5/3)/6 = 4/9; r7 (1+5/4)/6 = 3/8; r8 (1+1)/6 = 1/3; r9 (1+5/3)/6 = 4/9.
#  good  = u (no counted good pair): .1, 0, 1/2, 1/3, 1/4, 1/5, 1/3.
#  easy  = u for r3..r7; r8 (0+5*1/5)/(1+5) = 1/6 (the r6->r8 pair is not counted at r8);
#          r9 (1+5/3)/(2+5) = 8/21.
#  mean/sd of log1p(el) and cv of capped duration over the earlier non-first rows (computed from the lists below).
_NF_EL = [1, 2, 3, 1, 1, 2, 1]                          # el of r3..r9 (all non-first)
_NF_DUR = [60000, 4000, 6000, 0, 3000, 8000, 1000]       # capped duration of r3..r9
_SHARE_HARD_GOOD_EASY = {
    1: ([NAN, NAN, NAN, NAN], 0.1, 0.1, 0.1),
    2: ([NAN, NAN, NAN, NAN], 0.1, 0.1, 0.1),
    3: ([NAN, NAN, NAN, NAN], 0.1, 0.1, 0.1),
    4: ([0, 1, 0, 0], 0.0, 0.0, 0.0),
    5: ([.5, .5, 0, 0], 7 / 12, .5, .5),
    6: ([1 / 3, 1 / 3, 0, 1 / 3], 4 / 9, 1 / 3, 1 / 3),
    7: ([.25, .25, 0, .5], 3 / 8, .25, .25),
    8: ([.2, .2, .2, .4], 1 / 3, .2, 1 / 6),
    9: ([1 / 3, 1 / 6, 1 / 6, 1 / 3], 4 / 9, 1 / 3, 8 / 21),
}


def _expected_row(t):
    """Explicit expected PROFILE_FEAT_COLS row for row r_t (t = 1..9)."""
    sh, hard, good, easy = _SHARE_HARD_GOOD_EASY[t]
    if t <= 3:
        ml = sl = cv = NAN
    else:
        k = t - 3                                     # earlier non-first rows r3..r_{t-1}
        logs = [np.log1p(e) for e in _NF_EL[:k]]
        m, s = _pop(logs)
        ml, sl = m, s
        dm, ds = _pop(_NF_DUR[:k])
        cv = ds / dm if dm > 0 else NAN
    return np.array([*sh, hard, good, easy, ml, sl, cv], dtype=float)


EXPECTED = np.array([_expected_row(t) for t in range(1, 10)])


def test_toy_feature_values():
    stream = _toy_stream()
    assert list(stream.index) == list(range(1, 10))
    assert stream["is_first"].tolist()[:2] == [True, True] and not stream["is_first"].tolist()[2]
    out = X._profile_features(stream)
    assert list(out.columns) == X.PROFILE_FEAT_COLS and out.index.equals(stream.index)
    np.testing.assert_allclose(out.to_numpy(), EXPECTED, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_pair_with_next_review_at_row_t_does_not_count_at_t(monkeypatch, tmp_path):
    """(r3, r4): at r4 the pair's next review is row t, so hard_next_fail(r4) must be u(r4) = 0, not the 1/6 a leak
    would give (r4 is a fail). Flipping r4's own outcome must not change any r4 feature."""
    stream = _toy_stream()
    base = X._profile_features(stream)
    assert base.loc[4, "hard_next_fail"] == 0.0
    raw = _raw_toy()
    raw.loc[3, "rating"] = 3                            # r4 becomes a success
    out = X._profile_features(R.review_stream(raw, X.MAX_CARD_REVIEWS))
    np.testing.assert_array_equal(base.loc[4].to_numpy(), out.loc[4].to_numpy())


def test_toy_past_only_and_row_t_independence(monkeypatch, tmp_path):
    monkeypatch.setattr(X, "PROFILE_CENTROIDS_PATH", tmp_path / "absent.json")
    X.assert_past_only(X._profile, _toy_stream())
    raw = _raw_toy()
    base = X._profile(R.review_stream(raw, X.MAX_CARD_REVIEWS), None, None)
    for pos in range(len(raw)):
        r2 = raw.copy()
        r2.loc[pos, "rating"] = 1 if r2.loc[pos, "rating"] >= 2 else 3
        r2.loc[pos, "duration"] = r2.loc[pos, "duration"] + 4321
        out = X._profile(R.review_stream(r2, X.MAX_CARD_REVIEWS), None, None)
        np.testing.assert_array_equal(base.iloc[pos].to_numpy(), out.iloc[pos].to_numpy(),
                                      err_msg=f"row {pos + 1} changed when its own outcome changed")


def test_leak_helper_catches_next_row_peek(monkeypatch, tmp_path):
    monkeypatch.setattr(X, "PROFILE_CENTROIDS_PATH", tmp_path / "absent.json")

    def leaky(stream, cards, decks):
        out = X._profile(stream, cards, decks)
        out["peek_next_rating"] = stream["rating"].shift(-1).to_numpy(float)
        return out
    with pytest.raises(AssertionError):
        X.assert_past_only(leaky, _toy_stream())


def _write_centroids(path, mean, sd, centroids):
    path.write_text(json.dumps({"feature_names": X.PROFILE_VEC_COLS, "k": X.PROFILE_K, "seed": 0,
                                "train_uids": [2001], "n_users": 1, "mean": list(mean), "sd": list(sd),
                                "centroids": [list(c) for c in centroids], "inertia": 0.0}))


def test_label_wiring_uses_current_vector_and_saved_standardization(monkeypatch, tmp_path):
    mean = np.full(8, 0.5)
    sd = np.full(8, 2.0)
    cents = [np.full(8, (j - 2.5) * 0.3) for j in range(X.PROFILE_K)]
    path = tmp_path / "c.json"
    _write_centroids(path, mean, sd, cents)
    monkeypatch.setattr(X, "PROFILE_CENTROIDS_PATH", path)
    out = X._profile(_toy_stream(), None, None)
    for t in range(1, 10):
        row = _expected_row(t)
        vec = row[[0, 1, 2, 3, 4, 7, 8, 9]]            # share_g1..4, hard, mean_log, sd_log, dur_cv
        if not np.isfinite(vec).all():
            assert np.isnan(out.loc[t, "prof_k"]) and out.loc[t, [f"prof_d{j}" for j in range(6)]].isna().all()
            continue
        z = (vec - mean) / sd
        d = np.array([np.sqrt(((z - c) ** 2).sum()) for c in cents])
        np.testing.assert_allclose(out.loc[t, [f"prof_d{j}" for j in range(6)]].to_numpy(), d, rtol=1e-12)
        assert out.loc[t, "prof_k"] == int(np.argmin(d))


def test_absent_centroid_file_gives_nan_label(monkeypatch, tmp_path):
    monkeypatch.setattr(X, "PROFILE_CENTROIDS_PATH", tmp_path / "absent.json")
    out = X._profile(_toy_stream(), None, None)
    assert out[["prof_k"] + [f"prof_d{j}" for j in range(6)]].isna().all().all()
    assert list(out.columns) == X.PROFILE_COLS


def test_centroid_file_fit_on_train_users_only():
    d = json.loads(CENTROIDS.read_text())
    uids = d["train_uids"]
    assert d["feature_names"] == X.PROFILE_VEC_COLS and d["k"] == X.PROFILE_K == 6
    assert len(d["centroids"]) == 6 and all(len(c) == 8 for c in d["centroids"])
    assert d["n_users"] == len(uids) == len(set(uids))
    assert min(uids) >= 2001 and max(uids) <= 2300           # no validation (8001+) and no 1-2000 users
    assert all(2001 <= u <= 2300 for u in uids)


def test_cache_key_follows_centroid_file_and_others_do_not(monkeypatch, tmp_path):
    p1, p2 = tmp_path / "a.json", tmp_path / "b.json"
    _write_centroids(p1, np.zeros(8), np.ones(8), [np.zeros(8)] * 6)
    _write_centroids(p2, np.zeros(8), np.ones(8), [np.ones(8)] * 6)
    monkeypatch.setattr(X, "PROFILE_CENTROIDS_PATH", p1)
    k1 = X.group_code_hash("profile")
    monkeypatch.setattr(X, "PROFILE_CENTROIDS_PATH", p2)
    k2 = X.group_code_hash("profile")
    monkeypatch.setattr(X, "PROFILE_CENTROIDS_PATH", tmp_path / "absent.json")
    k3 = X.group_code_hash("profile")
    assert len({k1, k2, k3}) == 3
    monkeypatch.setattr(X, "PROFILE_CENTROIDS_PATH", p1)
    assert X.group_code_hash("ratios") == RATIOS_HASH_AT_3E79318
    assert X.group_code_hash("session") == SESSION_HASH_AT_FC06D19


def test_other_group_keys_unchanged_vs_their_commits():
    assert X.group_code_hash("ratios") == RATIOS_HASH_AT_3E79318
    assert X.group_code_hash("carddepth") == CARDDEPTH_HASH_AT_C07A987
    assert X.group_code_hash("tod") == TOD_HASH_AT_E046CBE
    assert X.group_code_hash("interference") == INTERF_HASH_AT_2170081
    assert X.group_code_hash("weekday") == WEEKDAY_HASH_AT_CFF4DB8
    assert X.group_code_hash("session") == SESSION_HASH_AT_FC06D19
    assert X.group_code_hash("deckrecent") == DECKRECENT_HASH_AT_1315D5A


def _load_8002():
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=8002" / "data.parquet")
    return R.review_stream(raw, X.MAX_CARD_REVIEWS)


def test_real_user_8002_past_only_and_row_t_independence(monkeypatch):
    monkeypatch.setattr(X, "PROFILE_CENTROIDS_PATH", CENTROIDS)
    stream = _load_8002()
    X.assert_past_only(X._profile, stream)
    base = X._profile(stream, None, None)
    labels = list(stream.index)
    rng = np.random.default_rng(0)
    for pos in sorted(rng.choice(len(labels), size=25, replace=False)):
        th = labels[pos]
        s2 = stream.copy()
        s2.loc[th, "rating"] = s2.loc[th, "rating"] % 4 + 1
        s2.loc[th, "y"] = int(s2.loc[th, "rating"] >= 2)
        s2.loc[th, "duration"] = s2.loc[th, "duration"] + 999
        out = X._profile(s2, None, None)
        np.testing.assert_array_equal(base.loc[th].to_numpy(), out.loc[th].to_numpy(),
                                      err_msg=f"review_th {th} changed when its own outcome changed")


def test_timing_longest_train_user_2060(tmp_path, monkeypatch):
    # 2060 has the most revlog rows (587,551) among local train users 2001-2300 (pyarrow metadata)
    monkeypatch.setattr(X, "PROFILE_CENTROIDS_PATH", CENTROIDS)
    t0 = time.perf_counter()
    X.user_group_table(2060, "profile", data_dir=DATA, cache_dir=tmp_path / "cache")
    elapsed = time.perf_counter() - t0
    print(f"\nuser 2060 profile user_group_table (cold cache dir): {elapsed:.2f}s")
    assert elapsed < 10.0


def test_8002_statistics(monkeypatch, capsys):
    monkeypatch.setattr(X, "PROFILE_CENTROIDS_PATH", CENTROIDS)
    stream = _load_8002()
    out = X._profile(stream, None, None)
    k = out["prof_k"].to_numpy()
    fin = np.isfinite(k)
    kk = k[fin].astype(int)
    switches = int(np.sum(np.diff(k[fin]) != 0))
    counts = np.bincount(kk, minlength=6)
    with capsys.disabled():
        print(f"\nuser 8002 rows={len(out)}")
        for c in X.PROFILE_COLS:
            print(f"  {c}: NaN={int(out[c].isna().sum())} ({out[c].isna().mean():.4f})")
        print(f"  prof_k counts: {counts.tolist()}  finite rows={int(fin.sum())}")
        print(f"  label changes along the stream (between consecutive finite rows): {switches}")
    # features are NaN only before the user's first non-first row (or while the vector has a NaN)
    assert (out["hard_next_fail"].notna()).all() and (out["easy_next_fail"].notna()).all()
    assert ((out["hard_next_fail"] >= 0) & (out["hard_next_fail"] <= 1)).all()
    assert set(np.unique(kk)) <= set(range(6))
