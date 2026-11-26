"""seq/blend.py --gbdt_preds (Task 3): argument validation (exactly one of --gbdt and --gbdt_preds), the length
check of the GBDT predictions, and a blend run on user 8002 with synthetic GBDT and sequence predictions of the right
length. The blend's user list is narrowed to 8002 for these tests."""
import json
from pathlib import Path

import numpy as np
import pytest

from fsrs_benchmark.srsb import grade_target as GT
from fsrs_benchmark.srsb import val_plus as V
from fsrs_benchmark.srsb.seq import blend as B

DATA = Path(__file__).resolve().parents[2] / "data" / "anki10k"
COLS = None


def _n_test(uid=8002):
    global COLS
    COLS = json.loads(GT.FINAL_RUN_INFO.read_text())["features"]
    t = GT.load_user(uid, DATA, V.cache_dir_for(DATA), DATA / "seq_cache", COLS)
    return int(t["test"].sum())


def _have():
    return (DATA / "revlogs" / "user_id=8002").exists() and (DATA / "seq_cache" / "u8002.npz").exists()


def test_exactly_one_gbdt_source_is_required(tmp_path):
    with pytest.raises(SystemExit):
        B.main(["--seq", "c=x.npz", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        B.main(["--gbdt", "m.txt", "--gbdt_preds", "p.npz", "--seq", "c=x.npz", "--out", str(tmp_path)])


@pytest.mark.skipif(not _have(), reason="local data for user 8002 not present")
def test_gbdt_preds_length_is_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "SEL", range(8002, 8003))
    monkeypatch.setattr(B, "REP", range(8002, 8003))
    n = _n_test()
    g, c = tmp_path / "g.npz", tmp_path / "c.npz"
    np.savez(g, **{"8002": np.full(n - 1, 0.5)})
    np.savez(c, **{"8002": np.full(n, 0.5)})
    with pytest.raises(RuntimeError, match="GBDT predictions"):
        B.main(["--gbdt_preds", str(g), "--seq", f"c={c}", "--data", str(DATA),
                "--seq_cache", str(DATA / "seq_cache"), "--out", str(tmp_path / "blend")])


@pytest.mark.skipif(not _have(), reason="local data for user 8002 not present")
def test_gbdt_preds_blend_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "SEL", range(8002, 8003))
    monkeypatch.setattr(B, "REP", range(8002, 8003))
    n = _n_test()
    rng = np.random.default_rng(0)
    pg = np.clip(rng.uniform(0.2, 0.9, n), 0.01, 0.99)
    pc = np.clip(pg * 0.9 + 0.05, 0.01, 0.99)
    g, c = tmp_path / "g.npz", tmp_path / "c.npz"
    np.savez(g, **{"8002": pg})
    np.savez(c, **{"8002": pc})
    out = tmp_path / "blend"
    assert B.main(["--gbdt_preds", str(g), "--seq", f"c={c}", "--data", str(DATA),
                   "--seq_cache", str(DATA / "seq_cache"), "--out", str(out)]) == 0
    summary = json.loads(next(out.glob("summary_*.json")).read_text())
    assert summary["names"] == ["gbdt", "c"]
    assert len(summary["weights"]) == 2
