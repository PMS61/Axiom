"""Tests for seq/run.py (Task 6): id guards before any download, mocked downloads, missing-user errors, the
train-and-score path on tiny local users, the logit average of two preds files, and run_info.json.
Real data: train 2301-2302, eval 8002 only (the cache is shared within this module). Downloads are always mocked."""
import json
from pathlib import Path

import numpy as np
import pytest

from fsrs_benchmark.srsb.seq import events as E
from fsrs_benchmark.srsb.seq import run as RUN

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "anki10k"
needs_data = pytest.mark.skipif(not all((DATA / "revlogs" / f"user_id={u}").exists() for u in (2301, 2302, 8002)),
                                reason="local anki10k data for 2301, 2302, 8002 not present")


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("seq_cache")


def test_parse_ids_ranges_lists_and_dedupe():
    assert RUN.parse_ids("2301-2303,8002") == [2301, 2302, 2303, 8002]
    assert RUN.parse_ids("8002 8002 8001") == [8002, 8001]


def test_guard_refuses_leak_users_before_any_download(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(RUN.D, "download_revlogs", lambda *a, **k: calls.append(a) or ([], []))
    monkeypatch.setattr(RUN.D, "download_side_tables", lambda *a, **k: calls.append(a) or {"missing": []})
    with pytest.raises(ValueError):
        RUN.main(["--model", "a", "--train_users", "2301", "--eval_users", "1-10", "--download",
                  "--data", str(tmp_path), "--out", str(tmp_path / "x.jsonl")])
    assert calls == []
    assert not (tmp_path / "x.jsonl").exists()


def test_missing_users_are_named_without_download(tmp_path):
    with pytest.raises(SystemExit, match="revlogs missing for 11 users, first 10: \\[2301"):
        RUN.main(["--model", "a", "--train_users", "2301-2310", "--eval_users", "8002",
                  "--data", str(tmp_path), "--out", str(tmp_path / "x.jsonl")])


def test_download_is_mocked_and_gets_all_users(monkeypatch, tmp_path):
    seen = {}

    def fake_revlogs(user_ids, out_dir):
        seen["revlogs"] = (list(user_ids), out_dir)
        return [], [2301]

    def fake_side(user_ids, out_dir):
        seen["side"] = list(user_ids)
        return {"missing": []}

    monkeypatch.setattr(RUN.D, "download_revlogs", fake_revlogs)
    monkeypatch.setattr(RUN.D, "download_side_tables", fake_side)
    with pytest.raises(SystemExit, match="missing"):           # the mock writes nothing, so data stays missing
        RUN.main(["--model", "a", "--train_users", "2301-2302", "--eval_users", "8002", "--download",
                  "--data", str(tmp_path), "--out", str(tmp_path / "x.jsonl")])
    assert seen["revlogs"] == ([2301, 2302, 8002], str(tmp_path))
    assert seen["side"] == [2301, 2302, 8002]


def test_switches_refused_for_model_b(tmp_path):
    for flag in ("--deck_slot", "--time_cycles"):
        with pytest.raises(ValueError, match="model A switches"):
            RUN.main(["--model", "b", flag, "--train_users", "2301", "--eval_users", "8002",
                      "--data", str(tmp_path), "--out", str(tmp_path / "x.jsonl")])


def test_avg_needs_two_preds_files(tmp_path):
    with pytest.raises(SystemExit, match="--avg_of"):
        RUN.main(["--model", "avg", "--eval_users", "8002", "--out", str(tmp_path / "x.jsonl")])


@needs_data
def test_end_to_end_small_model_a(cache, tmp_path):
    out = tmp_path / "a.jsonl"
    rc = RUN.main(["--model", "a", "--size", "S", "--train_users", "2301-2302", "--eval_users", "8002",
                   "--epochs", "1", "--lr", "0.01", "--chunk", "300", "--max_events", "2000",
                   "--batch_users", "2", "--seed", "1", "--grade_head", "--train_all_rows",
                   "--data", str(DATA), "--cache_dir", str(cache), "--out", str(out)])
    assert rc == 0
    for path in (out, Path(str(out) + ".preds.npz"), Path(str(out) + ".model.pt"),
                 Path(str(out) + ".run_info.json")):
        assert path.exists(), path
    info = json.loads(Path(str(out) + ".run_info.json").read_text())
    a = info["args"]
    assert (a["chunk"], a["max_events"], a["batch_users"], a["lr"], a["epochs"], a["seed"]) == (300, 2000, 2, 0.01, 1, 1)
    assert a["grade_head"] is True and a["train_all_rows"] is True
    assert a["deck_slot"] is False and a["time_cycles"] is False
    assert info["switches"] == {"grade_head": True, "deck_slot": False, "time_cycles": False}
    assert info["n_params"] == RUN.n_params(RUN.build_a("S", grade_head=True))
    assert all(np.isfinite(x) for x in info["epoch_losses"]) and len(info["epoch_losses"]) == 1
    assert info["train_users_used"] == [2301, 2302] and info["train_users_skipped"] == []
    assert info["eval_users_used"] == [8002]
    assert isinstance(info["compare"], dict)                    # a result or an {"error": ...}, never missing
    line = json.loads(out.read_text().splitlines()[0])
    ev = E.user_events(8002, DATA, cache)
    assert line["user"] == 8002 and line["size"] == int(ev["test"].sum())
    assert isinstance(line["metrics"], dict) and line["metrics"]


@needs_data
def test_avg_equals_manual_logit_average(cache, tmp_path):
    n = int(E.user_events(8002, DATA, cache)["test"].sum())
    rng = np.random.default_rng(3)
    pa = rng.uniform(0.05, 0.95, n)
    pb = rng.uniform(0.05, 0.95, n)
    fa, fb = tmp_path / "a.preds.npz", tmp_path / "b.preds.npz"
    np.savez(fa, **{"8002": pa})
    np.savez(fb, **{"8002": pb})
    out = tmp_path / "avg.jsonl"
    RUN.main(["--model", "avg", "--avg_of", str(fa), str(fb), "--eval_users", "8002",
              "--data", str(DATA), "--cache_dir", str(cache), "--out", str(out)])
    saved = np.load(str(out) + ".preds.npz")["8002"]
    z = 0.5 * (np.log(pa / (1 - pa)) + np.log(pb / (1 - pb)))
    expected = 1.0 / (1.0 + np.exp(-z))
    assert np.allclose(saved, expected, rtol=0, atol=1e-9)
    assert json.loads(out.read_text().splitlines()[0])["size"] == n


def test_train_and_eval_overlap_is_refused(tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        RUN.main(["--model", "a", "--train_users", "2301-2302", "--eval_users", "2302",
                  "--data", str(tmp_path), "--out", str(tmp_path / "x.jsonl")])


def test_load_refuses_flags_that_disagree_with_the_file(monkeypatch, tmp_path):
    model = RUN.build_model("a", "S", {})
    path = tmp_path / "m.pt"
    RUN.save_model(model, path, {"kind": "a", "size": "S", "switches": {}})
    monkeypatch.setattr(RUN, "missing_users", lambda ids, d: [])
    with pytest.raises(SystemExit, match="--size M but the file is S"):
        RUN.main(["--model", "a", "--size", "M", "--load", str(path), "--eval_users", "8002",
                  "--data", str(tmp_path), "--out", str(tmp_path / "x.jsonl")])
    with pytest.raises(SystemExit, match="--grade_head is True but the file has False"):
        RUN.main(["--model", "a", "--grade_head", "--load", str(path), "--eval_users", "8002",
                  "--data", str(tmp_path), "--out", str(tmp_path / "x.jsonl")])
