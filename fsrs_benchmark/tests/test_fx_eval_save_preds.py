"""fx_eval --save_preds (Task 3): on train users 2001-2002 and eval user 8002 with --base_groups lags --groups sibwin,
new.preds.npz holds one array for user 8002 whose length is the number of its test rows (GT.load_user order)."""
import json
from pathlib import Path

import numpy as np
import pytest

from fsrs_benchmark.srsb import fx_eval as E
from fsrs_benchmark.srsb import grade_target as GT
from fsrs_benchmark.srsb import val_plus as V

DATA = Path(__file__).resolve().parents[2] / "data" / "anki10k"
TRAIN, EVAL = "2001-2002", "8002"


def _have_data():
    feat = V.cache_dir_for(DATA)
    ids = [2001, 2002, 8002]
    return all((feat / f"u{u}.npz").is_file() and (DATA / "seq_cache" / f"u{u}.npz").is_file() for u in ids)


@pytest.mark.skipif(not _have_data(), reason="local base and seq caches not present")
def test_save_preds_writes_npz_with_test_row_lengths(tmp_path):
    out = tmp_path / "out"
    rc = E.main(["--groups", "sibwin", "--base_groups", "lags", "--train_users", TRAIN, "--eval_users", EVAL,
                 "--max_rounds", "20", "--workers", "1", "--out", str(out), "--data", str(DATA),
                 "--seq_cache", str(DATA / "seq_cache"), "--fx_cache", str(tmp_path / "fx"), "--save_preds"])
    assert rc == 0
    with np.load(out / "new.preds.npz") as z:
        assert z.files == [EVAL]
        p = z[EVAL]
    t = GT.load_user(8002, DATA, V.cache_dir_for(DATA), DATA / "seq_cache", json.loads(GT.FINAL_RUN_INFO.read_text())["features"])
    n_test = int(t["test"].sum())
    assert len(p) == n_test > 0
    assert np.all((p > 0) & (p < 1))
    lines = [json.loads(x) for x in (out / "new.jsonl").read_text().splitlines()]
    assert lines[0]["size"] == n_test


@pytest.mark.skipif(not _have_data(), reason="local base and seq caches not present")
def test_no_npz_without_flag(tmp_path):
    out = tmp_path / "out"
    E.main(["--groups", "sibwin", "--train_users", TRAIN, "--eval_users", EVAL, "--max_rounds", "5",
            "--workers", "1", "--out", str(out), "--data", str(DATA), "--seq_cache", str(DATA / "seq_cache"),
            "--fx_cache", str(tmp_path / "fx")])
    assert not (out / "new.preds.npz").exists()
