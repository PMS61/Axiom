"""Verifier tests for seq/run.py and seq/speed.py (Task 6): guards for users 9000-9999, every knob reaching the
trainer and the model, --load reproducing the trained predictions, avg with a missing user, LiveFeatures against
events on user 2301 too, and the timing loop's calls and thread count. Real data: 2301 (train) and 8002 (eval) only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fsrs_benchmark.srsb.seq import events as E
from fsrs_benchmark.srsb.seq import run as RUN
from fsrs_benchmark.srsb.seq import speed as S
from fsrs_benchmark.srsb.seq import train as T

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "anki10k"
needs_data = pytest.mark.skipif(not all((DATA / "revlogs" / f"user_id={u}").exists() for u in (2301, 8002)),
                                reason="local anki10k data for 2301 and 8002 not present")


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("seq_cache_run_verify")


def _no_download(monkeypatch):
    calls = []
    monkeypatch.setattr(RUN.D, "download_revlogs", lambda *a, **k: calls.append("revlogs") or ([], []))
    monkeypatch.setattr(RUN.D, "download_side_tables", lambda *a, **k: calls.append("side") or {"missing": []})
    return calls


def test_final_range_refused_without_final_before_download(monkeypatch, tmp_path):
    calls = _no_download(monkeypatch)
    with pytest.raises(ValueError, match="9000-9999"):
        RUN.main(["--model", "a", "--train_users", "2301", "--eval_users", "9000", "--download",
                  "--data", str(tmp_path), "--out", str(tmp_path / "x.jsonl")])
    assert calls == []


def test_final_range_refused_with_final_unless_prereg_is_committed(monkeypatch, tmp_path):
    calls = _no_download(monkeypatch)
    if E._prereg_committed():
        pytest.skip("PREREG-SEQ.md is committed; the refusal path does not apply")
    with pytest.raises(ValueError, match="9000-9999"):
        RUN.main(["--model", "a", "--train_users", "2301", "--eval_users", "9000", "--final", "--download",
                  "--data", str(tmp_path), "--out", str(tmp_path / "x.jsonl")])
    assert calls == []


def test_leak_range_refused_in_training_list_before_download(monkeypatch, tmp_path):
    calls = _no_download(monkeypatch)
    with pytest.raises(ValueError, match="1-2000"):
        RUN.main(["--model", "a", "--train_users", "2301,1999", "--eval_users", "8002", "--final", "--download",
                  "--data", str(tmp_path), "--out", str(tmp_path / "x.jsonl")])
    assert calls == []


def test_speed_cli_refuses_final_range_without_final(tmp_path):
    model = RUN.build_model("a", "S", {})
    path = tmp_path / "m.pt"
    RUN.save_model(model, path, {"kind": "a", "size": "S", "switches": {}})
    with pytest.raises(ValueError, match="9000-9999"):
        S.main(["--model_path", str(path), "--users", "9000", "--data", str(tmp_path)])


@needs_data
def test_every_knob_reaches_trainer_and_model_and_run_info(monkeypatch, tmp_path, cache):
    seen = {}

    def fake_train(model, users, **kw):
        seen["model"], seen["kw"], seen["n_users"] = model, kw, len(users)
        return [0.5]

    monkeypatch.setattr(RUN.T, "train", fake_train)
    out = tmp_path / "a.jsonl"
    RUN.main(["--model", "a", "--size", "M", "--train_users", "2301", "--eval_users", "8002",
              "--epochs", "3", "--lr", "0.002", "--batch_users", "4", "--chunk", "123", "--max_events", "777",
              "--seed", "9", "--grade_head", "--deck_slot", "--time_cycles", "--train_all_rows",
              "--data", str(DATA), "--cache_dir", str(cache), "--out", str(out)])
    kw = seen["kw"]
    assert (kw["epochs"], kw["lr"], kw["batch_users"], kw["chunk"], kw["max_events"], kw["seed"], kw["device"],
            kw["train_all_rows"]) == (3, 0.002, 4, 123, 777, 9, "cpu", True)
    m = seen["model"]
    assert m.grade_head and m.deck_slot and m.time_cycles and m.out_grade is not None and m.deck_gru is not None
    info = json.loads(Path(str(out) + ".run_info.json").read_text())
    assert info["args"]["chunk"] == 123 and info["args"]["max_events"] == 777 and info["args"]["seed"] == 9
    assert info["switches"] == {"grade_head": True, "deck_slot": True, "time_cycles": True}
    assert info["n_params"] == RUN.n_params(m)
    assert info["epoch_losses"] == [0.5] and info["train_users_used"] == [2301]


@needs_data
def test_load_scores_the_same_predictions_as_the_trained_run(tmp_path, cache):
    common = ["--eval_users", "8002", "--data", str(DATA), "--cache_dir", str(cache)]
    out1 = tmp_path / "trained.jsonl"
    RUN.main(["--model", "a", "--size", "S", "--train_users", "2301", "--epochs", "1", "--chunk", "200",
              "--max_events", "500", "--batch_users", "1", "--seed", "2", "--out", str(out1)] + common)
    out2 = tmp_path / "loaded.jsonl"
    model_file = Path(str(out1) + ".model.pt")
    assert model_file.exists()
    RUN.main(["--model", "a", "--load", str(model_file), "--out", str(out2)] + common)
    assert not Path(str(out2) + ".model.pt").exists()        # scoring-only does not write a model
    p1 = np.load(str(out1) + ".preds.npz")["8002"]
    p2 = np.load(str(out2) + ".preds.npz")["8002"]
    assert np.array_equal(p1, p2)
    info2 = json.loads(Path(str(out2) + ".run_info.json").read_text())
    assert info2["loaded_from"] == str(model_file) and info2["switches"] == {
        "grade_head": False, "deck_slot": False, "time_cycles": False}
    assert json.loads(out1.read_text().splitlines()[0])["metrics"] == json.loads(out2.read_text().splitlines()[0])["metrics"]


def test_avg_with_a_user_missing_from_one_file_is_skipped(tmp_path):
    fa, fb = tmp_path / "a.preds.npz", tmp_path / "b.preds.npz"
    np.savez(fa, **{"8002": np.array([0.2, 0.7])})
    np.savez(fb, **{"8003": np.array([0.4])})
    out = tmp_path / "avg.jsonl"
    if not (DATA / "revlogs" / "user_id=8002").exists():
        pytest.skip("needs local user 8002 for the eval list")
    RUN.main(["--model", "avg", "--avg_of", str(fa), str(fb), "--eval_users", "8002", "--data", str(DATA),
              "--out", str(out)])
    assert out.read_text() == ""
    info = json.loads(Path(str(out) + ".run_info.json").read_text())
    assert info["eval_users_skipped"] == [8002] and info["eval_users_used"] == []


def test_average_logits_is_symmetric_and_finite_at_the_ends():
    p = np.array([0.0, 1.0, 0.3, 0.5])
    avg = RUN.average_logits(p, 1 - p)
    assert np.isfinite(avg).all()
    assert avg[3] == pytest.approx(0.5)                       # p and 1-p average to 0.5
    assert avg[2] == pytest.approx(0.5)
    q = RUN.average_logits(np.array([0.9]), np.array([0.9]))
    assert q[0] == pytest.approx(0.9)                         # averaging a value with itself returns it


@needs_data
def test_live_features_match_events_on_user_2301(cache):
    ev = E.user_events(2301, DATA, cache)
    raw = pd.read_parquet(DATA / "revlogs" / "user_id=2301")
    cfg, _ = E._ctx(DATA)
    lf = S.LiveFeatures(cfg.max_seq_len * 2)
    pre, post = [], []
    for row in S.rows_from_raw(raw):
        if lf.accept(row):
            pre.append(lf.pre_row(row))
            post.append(lf.post_row(row))
    assert len(pre) == len(ev["y"])
    assert np.allclose(np.stack(pre), ev["pre"], rtol=0, atol=1e-6)
    assert np.allclose(np.stack(post), ev["post"], rtol=0, atol=1e-6)


def test_timing_loop_calls_features_step_and_update_once_per_kept_review_on_one_thread(monkeypatch):
    import torch
    from fsrs_benchmark.srsb.seq import model_a as A
    rows = [(c, 3, 0 if i < 3 else 1, i, 1, 2000, 86400) for i, c in enumerate([1, 2, 1, 3, 2, 1, 4, 4])]
    rows.append((9, 0, 0, 20, 0, 1, 0))                       # invalid rating: dropped, not timed
    model = A.build_a("S")
    counts = {"step": 0, "update": 0, "threads": []}
    step0, update0 = model.step, model.update

    def step(*a, **k):
        counts["step"] += 1
        counts["threads"].append(torch.get_num_threads())
        return step0(*a, **k)

    def update(*a, **k):
        counts["update"] += 1
        return update0(*a, **k)

    monkeypatch.setattr(model, "step", step)
    monkeypatch.setattr(model, "update", update)
    before = torch.get_num_threads()
    ms = S.time_per_review(model, rows, max_card_reviews=128, n_cards=4, n_warm=0)
    assert counts["step"] == counts["update"] == 8
    assert set(counts["threads"]) == {1}
    assert torch.get_num_threads() == before                  # thread count restored afterwards
    assert ms > 0 and np.isfinite(ms)


def test_timing_refuses_when_nothing_survives_the_filter():
    from fsrs_benchmark.srsb.seq import model_a as A
    with pytest.raises(ValueError, match="nothing to time"):
        S.time_per_review(A.build_a("S"), [(1, 0, 0, 0, 0, 0, 0)], 128, 1, n_warm=0)


def test_final_flag_must_not_allow_training_on_the_final_range(monkeypatch, tmp_path):
    # --final is meant to unlock the final test users for scoring only. Training on 9000-9999 would leak them.
    from fsrs_benchmark.tests.test_seq_model_a import make_user
    seen = {}

    def fake_train(model, users, **kw):
        seen["n"] = len(users)
        return [0.5]

    rng = np.random.default_rng(0)
    monkeypatch.setattr(E, "_prereg_committed", lambda: True)
    monkeypatch.setattr(RUN, "missing_users", lambda ids, d: [])
    monkeypatch.setattr(RUN.T, "train", fake_train)
    monkeypatch.setattr(E, "user_events", lambda uid, *a, **k: make_user(rng, 60))
    RUN.main(["--model", "a", "--size", "S", "--train_users", "9000", "--eval_users", "9001", "--final",
              "--epochs", "1", "--out", str(tmp_path / "x.jsonl")])
    info = json.loads(Path(str(tmp_path / "x.jsonl") + ".run_info.json").read_text())
    assert info["train_users_used"] == [], info["train_users_used"]
