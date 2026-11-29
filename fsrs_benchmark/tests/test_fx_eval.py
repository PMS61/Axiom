"""End-to-end test of fsrs_benchmark/srsb/fx_eval.py (plan task 1.2) on local data: a tiny run with train users
2001-2010, eval user 8002, the ratios group, spawn workers and a few boosting rounds. Checks the outputs, the summary
keys, the base-model reuse and that the paired bootstrap difference is finite. Writes only to tmp_path."""
import json
from pathlib import Path

import numpy as np
import pytest

from fsrs_benchmark.srsb import fx_eval as E
from fsrs_benchmark.srsb import features_x as FX
from fsrs_benchmark.srsb import val_plus as V

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "anki10k"
TRAIN = list(range(2001, 2011))
EVAL = [8002]


def _have_data():
    feat = V.cache_dir_for(DATA)
    need = [feat / f"u{u}.npz" for u in TRAIN + EVAL] + [DATA / "seq_cache" / f"u{u}.npz" for u in TRAIN + EVAL]
    return all(p.is_file() for p in need)


@pytest.mark.skipif(not _have_data(), reason="local base and seq caches not present")
def test_fx_eval_tiny_end_to_end(tmp_path):
    out = tmp_path / "out"
    s = E.run(["ratios"], TRAIN, EVAL, out, DATA, DATA / "seq_cache", tmp_path / "fx",
              max_train_rows=50_000, max_rounds=20, patience=50, workers=2, base_cache=None)
    for name in ("base.jsonl", "new.jsonl", "summary.json"):
        assert (out / name).is_file(), name
    lines = [json.loads(x) for x in (out / "new.jsonl").read_text().splitlines()]
    assert [x["user"] for x in lines] == EVAL and lines[0]["size"] > 0
    for key in ("groups", "new_columns", "train_users", "eval_users", "fit_rows", "hold_rows", "base", "new",
                "new_minus_base", "gain_new", "gain_rank_new", "n_columns"):
        assert key in s, key
    assert s["new_columns"] == FX.group_columns("ratios")
    assert s["base"]["best_iter"] >= 1 and s["new"]["best_iter"] >= 1
    d = s["new_minus_base"]
    assert np.isfinite(d["diff"]) and np.isfinite(d["lo"]) and np.isfinite(d["hi"])
    assert set(s["gain_rank_new"]) == set(s["new_columns"])
    assert all(1 <= r <= s["n_columns"] for r in s["gain_rank_new"].values())
    assert json.loads((out / "summary.json").read_text())["groups"] == ["ratios"]

    # base reuse: same settings, so base.jsonl is copied and the base model is not refit
    out2 = tmp_path / "out2"
    s2 = E.run(["ratios"], TRAIN, EVAL, out2, DATA, DATA / "seq_cache", tmp_path / "fx",
               max_train_rows=50_000, max_rounds=20, patience=50, workers=1, base_cache=out)
    assert s2["base"]["reused"] is True
    assert (out2 / "base.jsonl").read_text() == (out / "base.jsonl").read_text()
    assert s2["base"]["best_iter"] == s["base"]["best_iter"]


def test_unknown_group_rejected(tmp_path):
    with pytest.raises(KeyError):
        E.main(["--groups", "nope", "--out", str(tmp_path / "x")])
