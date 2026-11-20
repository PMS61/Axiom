"""Verifier tests for fsrs_benchmark/srsb/fx_eval.py (plan task 1.2). Small: one tiny run on local data (train 2001-2010,
eval 8002, max_rounds 20) plus cheap checks. Writes only to tmp_path. """
import json
from pathlib import Path

import numpy as np
import pytest

from fsrs_benchmark.srsb import features_x as FX
from fsrs_benchmark.srsb import fx_eval as E
from fsrs_benchmark.srsb import grade_target as GT
from fsrs_benchmark.srsb import val_plus as V

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "anki10k"
TRAIN = list(range(2001, 2011))
EVAL = [8002]
NB = 78


def _have_data():
    feat = V.cache_dir_for(DATA)
    need = [feat / f"u{u}.npz" for u in TRAIN + EVAL] + [DATA / "seq_cache" / f"u{u}.npz" for u in TRAIN + EVAL]
    return all(p.is_file() for p in need)


needs_data = pytest.mark.skipif(not _have_data(), reason="local base and seq caches not present")


def _run(out, fx, base_cache=None, groups=("ratios",), max_train_rows=50_000, max_rounds=20, train=TRAIN):
    return E.run(list(groups), train, EVAL, out, DATA, DATA / "seq_cache", fx, max_train_rows=max_train_rows,
                 max_rounds=max_rounds, patience=50, workers=1, base_cache=base_cache)


# ---- paired bootstrap sign and users -----------------------------------------------------------------

def test_paired_boot_is_new_minus_base():
    base = {1: {"metrics": {"LogLoss": 0.50}, "size": 10}, 2: {"metrics": {"LogLoss": 0.60}, "size": 30}}
    new = {1: {"metrics": {"LogLoss": 0.40}, "size": 10}, 2: {"metrics": {"LogLoss": 0.60}, "size": 30}}
    d = GT.paired_boot(base, new)       # a = base, b = new
    assert d["diff"] == pytest.approx((10 * (0.40 - 0.50) + 30 * 0) / 40, abs=1e-5)
    assert d["diff"] < 0 and d["n_users"] == 2 and d["wins_b"] == 1
    assert d["lo"] <= d["diff"] <= d["hi"]


def test_paired_boot_uses_common_users_only():
    base = {1: {"metrics": {"LogLoss": 0.5}, "size": 5}, 2: {"metrics": {"LogLoss": 0.5}, "size": 5}}
    new = {1: {"metrics": {"LogLoss": 0.4}, "size": 5}, 9: {"metrics": {"LogLoss": 9.0}, "size": 5}}
    d = GT.paired_boot(base, new)
    assert d["n_users"] == 1 and d["diff"] == pytest.approx(-0.1, abs=1e-5)


@pytest.mark.parametrize("train,eval_", [
    ([1500, 2001], [8002]),      # train user in 1-2000
    ([2001, 9500], [8002]),      # train user >= 9000
    ([2001, 8050], [8002]),      # validation user used as a train user
    ([2001, 2002], [2001]),      # eval user outside 8001-8100
    ([2001, 2002], [8101]),      # eval user above the validation range
    ([2001], [8002]),            # a single train user (no holdout)
])
def test_fx_eval_guard_rejects(train, eval_):
    with pytest.raises(ValueError):
        E._guard_users(train, eval_)


def test_fx_eval_guard_accepts_plan_ranges():
    E._guard_users([2001, 2002, 8000], [8001, 8100])


# ---- alignment of the new table with the base cache (real user 8002) -----------------------------------

@needs_data
def test_user_rows_align_base_and_group_columns(tmp_path):
    ri = json.loads(E.FINAL_RUN_INFO.read_text())
    cols = list(ri["features"])
    feat, seq = V.cache_dir_for(DATA), DATA / "seq_cache"
    t = E._user(8002, cols, ["ratios"], DATA, feat, seq, tmp_path / "fx")
    with np.load(feat / "u8002.npz") as z:
        base_X, base_y = z["X"][:, [V.ALL_COLS.index(c) for c in cols]], z["y"].astype(np.int64)
    assert t["Xn"].shape == (len(base_y), NB + len(FX.group_columns("ratios")))
    assert t["Xn"].dtype == np.float32
    np.testing.assert_array_equal(t["Xn"][:, :NB], base_X)          # base columns unchanged and in order
    np.testing.assert_array_equal(t["y"], base_y)
    G = FX.user_group_table(8002, "ratios", data_dir=DATA, cache_dir=tmp_path / "fx")
    np.testing.assert_array_equal(t["Xn"][:, NB:], G)               # group columns appended in row order


# ---- one tiny run: identical rows for base and new, eval on the test mask only ---------------------------

@needs_data
def test_base_and_new_fit_on_identical_rows(tmp_path, monkeypatch):
    calls = []
    real_fit = E._fit

    def spy(Xf, yf, Xh, yh, names, params, max_rounds, patience):
        calls.append(dict(Xf=Xf.copy(), yf=yf.copy(), Xh=Xh.copy(), yh=yh.copy(), names=list(names)))
        return real_fit(Xf, yf, Xh, yh, names, params, max_rounds, patience)

    monkeypatch.setattr(E, "_fit", spy)
    out = tmp_path / "out"
    s = _run(out, tmp_path / "fx")
    assert len(calls) == 2                                          # base, then new
    b, n = calls
    assert b["names"] == n["names"][:NB] and n["names"][NB:] == FX.group_columns("ratios")
    assert b["Xf"].shape[1] == NB and n["Xf"].shape[1] == NB + 4
    np.testing.assert_array_equal(b["Xf"], n["Xf"][:, :NB])         # same rows, same base values
    np.testing.assert_array_equal(b["yf"], n["yf"])
    np.testing.assert_array_equal(b["Xh"], n["Xh"][:, :NB])         # same holdout rows
    np.testing.assert_array_equal(b["yh"], n["yh"])
    assert s["fit_rows"] == len(n["yf"]) and s["hold_rows"] == len(n["yh"])
    assert s["fit_rows"] + s["hold_rows"] <= 50_000 + len(TRAIN)     # sample capped, not all users kept


@needs_data
def test_eval_scores_only_test_mask_rows(tmp_path):
    out = tmp_path / "out"
    _run(out, tmp_path / "fx")
    with np.load(V.cache_dir_for(DATA) / "u8002.npz") as z:
        n_test = int(z["test"].sum())
    for name in ("base.jsonl", "new.jsonl"):
        line = json.loads((out / name).read_text().splitlines()[0])
        assert line["user"] == 8002 and line["size"] == n_test > 0


@needs_data
def test_base_reuse_when_settings_match_and_not_otherwise(tmp_path):
    out = tmp_path / "out"
    s = _run(out, tmp_path / "fx")
    out2 = tmp_path / "out2"
    s2 = _run(out2, tmp_path / "fx", base_cache=out)
    assert s2["base"]["reused"] is True                             # positive control: same settings
    assert (out2 / "base.jsonl").read_text() == (out / "base.jsonl").read_text()
    out3 = tmp_path / "out3"
    s3 = _run(out3, tmp_path / "fx", base_cache=out, max_train_rows=40_000)
    assert s3["base"]["reused"] is False                            # different rows: must refit
    assert s["base"]["reused"] is False


@needs_data
def test_base_not_reused_when_max_rounds_differs(tmp_path):
    out = tmp_path / "out"
    _run(out, tmp_path / "fx", max_rounds=20)
    s2 = _run(tmp_path / "out2", tmp_path / "fx", base_cache=out, max_rounds=21)
    assert s2["base"]["reused"] is False


@pytest.mark.parametrize("train,eval_", [([1500], [8002]), ([2001], [9500]), ([2001], [8002, 8500]),
                                         ([8001], [8002]), ([2001], [8050, 9000]), ([2001], [])])
def test_fx_eval_guard_refuses_out_of_range(train, eval_):
    with pytest.raises(ValueError):
        E._guard_users(train, eval_)


def test_fx_eval_guard_accepts_plan_ranges():
    E._guard_users([2001, 2002], [8001, 8100])            # no exception
