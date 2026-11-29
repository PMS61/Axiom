"""Tests for seq/model_c.py and seq/run_c.py (Task 2 of the transformer kill test): shapes, padding, parameter budget,
stored-window rows only, the past-only leak test on real user 8002, device-safe mean_bce, and a smoke CLI run on
local users 2001-2002 / 8002-8003."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fsrs_benchmark.srsb.seq import model_c as MC
from fsrs_benchmark.srsb.seq import run_c as RC
from fsrs_benchmark.srsb.seq import windows as W

DATA = Path(__file__).resolve().parents[2] / "data" / "anki10k"


def _has(*uids):
    return all((DATA / "revlogs" / f"user_id={u}").exists() for u in uids)


def _tables(parts, need=None):
    """parts: list of (uid, windows dict). need: None = store every row, else {uid: local rows}."""
    n_ev = sum(len(w["y"]) for _, w in parts)
    n_need = sum(len(w["y"]) for _, w in parts) if need is None else sum(len(v) for v in need.values())
    T = MC.Tables(n_ev, n_need)
    s = 0
    for uid, w in parts:
        T.add_user(uid, w, s, None if need is None else need[uid])
        s += len(w["y"])
    return T


def test_forward_shape_and_params():
    m = MC.new_model(0)
    assert MC.n_params(m) < MC.MAX_PARAMS
    m.eval()
    tok = torch.randn(4, W.N_WIN, MC.N_TOK)
    mask = torch.zeros(4, W.N_WIN, dtype=torch.bool)
    mask[:, 10:] = True
    out = m(tok, mask, torch.randn(4, MC.N_Q))
    assert out.shape == (4,)
    assert torch.isfinite(out).all()


def test_padding_only_windows_give_finite_output():
    m = MC.new_model(0).eval()
    tok = torch.zeros(3, W.N_WIN, MC.N_TOK)
    mask = torch.ones(3, W.N_WIN, dtype=torch.bool)
    out = m(tok, mask, torch.zeros(3, MC.N_Q))
    assert torch.isfinite(out).all()


def _mk(n, idx, card):
    return dict(idx=np.array(idx, np.int32), clk=np.arange(n, dtype=float) * 10, day=np.zeros(n),
                es=np.array([-1.0] + [5.0] * (n - 1)), pre=np.ones((n, MC.N_PRE), np.float32),
                post=np.zeros((n, MC.N_POST), np.float32), card=np.array(card), y=np.ones(n),
                loss=np.ones(n, bool), test=np.ones(n, bool))


def test_toy_tables_and_batch_inputs():
    # user 7: 3 events (card 1, 2, 1); user 9: 2 events (card 1, 1). Event 2 of user 7 sees event 0 (same card).
    pad = [-1] * W.N_WIN
    w7 = _mk(3, [pad, pad, [0] + [-1] * (W.N_WIN - 1)], [1, 2, 1])
    w9 = _mk(2, [pad, [0] + [-1] * (W.N_WIN - 1)], [1, 1])
    T = _tables([(7, w7), (9, w9)])
    assert T.starts == {7: 0, 9: 3} and T.N == 5
    tok, mask, qf, _ = MC.batch_inputs(T, torch.tensor([2, 4]))
    assert tok.shape == (2, W.N_WIN, MC.N_TOK) and qf.shape == (2, MC.N_Q)
    assert not bool(mask[0, 0]) and bool(mask[0, 1])
    assert tok[0, 0, -1].item() == 1.0                          # same card
    assert abs(tok[0, 0, -3].item() - np.log1p(20 / 60)) < 1e-6  # clk 20 s earlier
    assert not bool(mask[1, 0]) and int(T.t["idx"][T.t["pos"][4]][0]) == 3


def test_only_needed_rows_store_windows():
    pad = [-1] * W.N_WIN
    w = _mk(4, [pad, [0] + [-1] * (W.N_WIN - 1), pad, pad], [1, 1, 1, 1])
    T = _tables([(5, w)], need={5: np.array([1, 3])})
    assert len(T.idx) == 2
    assert (T.pos[[0, 2]] == -1).all() and (T.pos[[1, 3]] >= 0).all()
    with pytest.raises(ValueError):
        MC.predict_rows(MC.new_model(0), T, np.array([0]))


def test_tables_stay_on_cpu_and_only_batches_move():
    # The model may sit on another device; the tables must not move. A "meta" device stands in for it: batches sent
    # there are meta tensors, while every stored table tensor is still on the CPU afterwards.
    pad = [-1] * W.N_WIN
    w = _mk(4, [pad, [0] + [-1] * (W.N_WIN - 1), pad, pad], [1, 1, 1, 1])
    T = _tables([(5, w)])
    tok, mask, qf, y = MC.batch_inputs(T, torch.tensor([0, 1, 2]), torch.device("meta"))
    assert tok.device.type == "meta" and mask.device.type == "meta"
    assert qf.device.type == "meta" and y.device.type == "meta"
    for k, v in T.t.items():
        assert v.device.type == "cpu", k
    assert all(isinstance(v, torch.Tensor) and v.device.type == "cpu" for v in T.t.values())


def test_mean_bce_matches_numpy_on_cpu():
    pad = [-1] * W.N_WIN
    w = _mk(6, [pad] * 6, [1] * 6)
    w["y"] = np.array([1, 0, 1, 1, 0, 0], np.int8)
    T = _tables([(3, w)])
    m = MC.new_model(0)
    p = MC.predict_rows(m, T, np.arange(6))
    y = w["y"].astype(float)
    want = float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))
    got = MC.mean_bce(m, T, np.arange(6))
    assert abs(got - want) < 1e-4


@pytest.mark.skipif(not _has(8002), reason="local data for user 8002 not present")
def test_leak_free_on_real_user_8002(tmp_path):
    uid = 8002
    w = W.user_windows(uid, DATA, tmp_path / "seq_cache")
    torch.manual_seed(1)
    m = MC.new_model(1).eval()
    n = len(w["y"])
    rows = [n // 3, n // 2, n - 5]
    T1 = _tables([(uid, w)])
    for t in rows:
        w2 = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in w.items()}
        rng = np.random.default_rng(t)
        w2["post"][t:] = rng.random(w2["post"][t:].shape).astype(np.float32)
        w2["y"][t:] = 1 - w2["y"][t:]
        p1 = MC.predict_rows(m, T1, np.array([t]))
        p2 = MC.predict_rows(m, _tables([(uid, w2)]), np.array([t]))
        assert abs(p2[0] - p1[0]) < 1e-7, (t, p1, p2)


@pytest.mark.skipif(not _has(2001, 2002, 8002, 8003), reason="local data for 2001-2002 and 8002-8003 not present")
def test_smoke_cli_writes_all_three_files(tmp_path):
    out = tmp_path / "c.jsonl"
    rc = RC.main(["--train_users", "2001-2002", "--eval_users", "8002-8003", "--epochs", "1",
                  "--max_train_rows", "20000", "--threads", "2", "--out", str(out),
                  "--cache_dir", str(DATA / "seq_cache")])
    assert rc == 0
    lines = [json.loads(x) for x in out.read_text().splitlines() if x.strip()]
    assert lines and all("metrics" in x for x in lines)
    with np.load(str(out) + ".preds.npz") as z:
        assert len(z.files) == len(lines)
    info = json.loads(Path(str(out) + ".run_info.json").read_text())
    assert info["n_params"] < MC.MAX_PARAMS and info["epochs"] and info["peak_rss_mb"] > 0
