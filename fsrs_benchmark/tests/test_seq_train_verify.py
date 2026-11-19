"""Verifier tests for fsrs_benchmark/srsb/seq/train.py (Task 2). Complements test_seq_train.py.

Leakage (step before update, nothing after t read at t), loss rows only, chunk detaching, max_events cut,
test-row-only scoring with srs-benchmark metrics, the p clip, guards, and a speed check.
Real data only from allowed ranges (8002 for the scorer). Never 1-2000 or 9000-9999.
"""
import json
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from fsrs_benchmark.srsb import run_gbdt as R
from fsrs_benchmark.srsb.seq import events as E
from fsrs_benchmark.srsb.seq import train as T
from fsrs_benchmark.tests.test_seq_train import EMAModel, synth_user

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "anki10k"
silent = dict(log=lambda *_: None)


class SpyModel(nn.Module):
    """Records the call order and the arguments that reach step(). Learns nothing; logit is a fixed 0."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))
        self.events = []
        self.step_post_seen = []

    def init_state(self, batch_size, n_cards, n_notes, n_decks, device):
        return {"z": torch.zeros(batch_size, 1, device=device)}

    def step(self, state, pre_t, card_t, note_t, deck_t):
        self.events.append("step")
        return self.w.expand(pre_t.shape[0])

    def update(self, state, pre_t, post_t, card_t, note_t, deck_t, active):
        self.events.append("update")
        return {"z": state["z"] + 1.0}


class GradModel(nn.Module):
    """State depends on a parameter, so the state carries a graph unless the trainer detaches it.
    Records requires_grad of the incoming state at each step."""

    def __init__(self):
        super().__init__()
        self.k = nn.Parameter(torch.tensor(0.1))
        self.seen_requires_grad = []

    def init_state(self, batch_size, n_cards, n_notes, n_decks, device):
        return {"h": torch.zeros(batch_size, 1, device=device)}

    def step(self, state, pre_t, card_t, note_t, deck_t):
        self.seen_requires_grad.append(bool(state["h"].requires_grad))
        return state["h"].squeeze(1) * 0.0 + self.k

    def update(self, state, pre_t, post_t, card_t, note_t, deck_t, active):
        return {"h": (state["h"] + self.k * post_t[:, 4:5])}


class LogitModel(nn.Module):
    """Predicts a fixed logit (for clip and NaN checks)."""

    def __init__(self, value):
        super().__init__()
        self.value = value
        self.dummy = nn.Parameter(torch.zeros(1))

    def init_state(self, batch_size, n_cards, n_notes, n_decks, device):
        return {"z": torch.zeros(batch_size, 1, device=device)}

    def step(self, state, pre_t, card_t, note_t, deck_t):
        return torch.full((pre_t.shape[0],), float(self.value))

    def update(self, state, pre_t, post_t, card_t, note_t, deck_t, active):
        return state


# ---- leakage -------------------------------------------------------------------------------------

def test_step_precedes_update_per_review():
    model = SpyModel()
    rng = np.random.default_rng(0)
    u = synth_user(rng, 5)
    batch = T._pad_batch([u], None, "cpu")
    state = T._init_state(model, batch, "cpu")
    T.run_chunk(model, state, batch, 0, batch["T"])
    assert model.events == ["step", "update"] * 5


def test_predictions_do_not_see_current_or_future_answers():
    """Rewrite post (answers) of rows >= k and pre of rows > k: predictions for rows <= k must not move."""
    rng = np.random.default_rng(1)
    u = synth_user(rng, 300, p=0.6, n_cards=7)
    model = EMAModel()
    base = T.predict_user(model, u)
    for k in (0, 1, 50, 150, 299):
        mut = {key: (v.copy() if isinstance(v, np.ndarray) else v) for key, v in u.items()}
        mut["post"][k:, 4] = 1 - mut["post"][k:, 4]
        mut["y"][k:] = 1 - mut["y"][k:]
        mut["pre"][k + 1:, 0] = rng.random(len(mut["pre"]) - k - 1).astype(np.float32)
        out = T.predict_user(model, mut)
        assert np.allclose(out[:k + 1], base[:k + 1], atol=1e-6), f"future answer leaks at k={k}"


def test_post_of_row_t_affects_only_later_predictions():
    rng = np.random.default_rng(2)
    u = synth_user(rng, 50, p=0.5, n_cards=3)
    model = EMAModel()
    base = T.predict_user(model, u)
    mut = {key: (v.copy() if isinstance(v, np.ndarray) else v) for key, v in u.items()}
    mut["post"][10, 4] = 1 - mut["post"][10, 4]
    out = T.predict_user(model, mut)
    assert np.allclose(out[:11], base[:11], atol=1e-6)
    assert not np.allclose(out[11:], base[11:])


# ---- loss rows ----------------------------------------------------------------------------------

def test_training_ignores_answers_on_non_loss_rows():
    """Flipping y on rows that are not loss rows (first reviews) must not change the trained model."""
    rng = np.random.default_rng(3)
    users = [synth_user(rng, 120, p=0.7, n_cards=4) for _ in range(4)]
    flipped = []
    for u in users:
        v = {key: (val.copy() if isinstance(val, np.ndarray) else val) for key, val in u.items()}
        nl = ~v["loss"]
        v["y"][nl] = 1 - v["y"][nl]
        flipped.append(v)
    a = T.ConstModel()
    b = T.ConstModel()
    la = T.train(a, users, epochs=3, lr=0.05, batch_users=2, chunk=40, **silent)
    lb = T.train(b, flipped, epochs=3, lr=0.05, batch_users=2, chunk=40, **silent)
    assert torch.allclose(a.bias, b.bias)
    assert np.allclose(la, lb)


def test_train_counts_only_loss_rows_in_log():
    rng = np.random.default_rng(4)
    u = synth_user(rng, 200, p=0.8, n_cards=5)
    lines = []
    T.train(T.ConstModel(), [u], epochs=1, lr=0.05, log=lines.append)
    expected = int(u["loss"].sum())
    assert f"rows {expected}" in lines[0]


def test_user_with_no_loss_rows_does_not_crash():
    rng = np.random.default_rng(5)
    u = synth_user(rng, 30)
    u["loss"][:] = False
    losses = T.train(T.ConstModel(), [u], epochs=1, lr=0.05, **silent)
    assert np.isnan(losses[0])


def test_max_events_cut_trains_on_prefix_only():
    rng = np.random.default_rng(6)
    u = synth_user(rng, 200, p=0.8, n_cards=5)
    lines = []
    T.train(T.ConstModel(), [u], epochs=1, lr=0.05, max_events=50, log=lines.append)
    assert f"rows {int(u['loss'][:50].sum())}" in lines[0]
    # prediction still covers the whole stream
    assert len(T.predict_user(T.ConstModel(), u)) == 200


# ---- chunks and detaching -----------------------------------------------------------------------

def test_state_is_detached_between_chunks():
    """At each chunk start the incoming state must not require grad (truncated BPTT)."""
    rng = np.random.default_rng(7)
    u = synth_user(rng, 300, p=0.6, n_cards=4)
    model = GradModel()
    T.train(model, [u], epochs=1, lr=0.01, chunk=64, **silent)
    # the first step of each chunk is at t = 0, 64, 128, ...: the state there must be detached
    chunk_starts = [i for i in range(len(model.seen_requires_grad)) if i % 64 == 0]
    assert chunk_starts and not any(model.seen_requires_grad[i] for i in chunk_starts)


def test_chunk_one_equals_unchunked_prediction():
    rng = np.random.default_rng(8)
    u = synth_user(rng, 400, p=0.7, n_cards=9)
    model = EMAModel()
    a = T.predict_user(model, u, chunk=1)
    b = T.predict_user(model, u, chunk=100000)
    assert np.allclose(a, b, atol=1e-6)


def test_train_chunk_larger_than_stream_equals_single_chunk():
    rng = np.random.default_rng(9)
    users = [synth_user(rng, 90, p=0.8, n_cards=3) for _ in range(3)]
    a, b = T.ConstModel(), T.ConstModel()
    la = T.train(a, users, epochs=2, lr=0.05, chunk=10000, **silent)
    lb = T.train(b, users, epochs=2, lr=0.05, chunk=90, **silent)
    assert np.allclose(la, lb)
    assert torch.allclose(a.bias, b.bias)


# ---- p clip and NaN -----------------------------------------------------------------------------

def test_p_is_clipped_to_open_interval():
    u = synth_user(np.random.default_rng(10), 5)
    hi = T.predict_user(LogitModel(60.0), u)
    lo = T.predict_user(LogitModel(-60.0), u)
    assert np.allclose(hi, 1 - T.P_CLIP) and np.allclose(lo, T.P_CLIP)
    assert hi.dtype == np.float64


@pytest.mark.xfail(strict=True, reason="a NaN logit passes through predict_user and reaches the metrics silently")
def test_nan_logit_is_refused():
    u = synth_user(np.random.default_rng(11), 5)
    with pytest.raises(ValueError):
        T.predict_user(LogitModel(float("nan")), u)


# ---- scoring -----------------------------------------------------------------------------------

def test_score_uses_only_test_rows_and_matches_direct_metrics(tmp_path, monkeypatch):
    rng = np.random.default_rng(12)
    u = synth_user(rng, 260, p=0.75, n_cards=6, test_from=120)
    monkeypatch.setattr(E, "user_events", lambda uid, *a, **k: u)
    model = EMAModel()
    out = tmp_path / "s.jsonl"
    T.score_users(model, [8002], DATA, None, out)
    line = json.loads(out.read_text())
    m = u["test"]
    p = T.predict_user(model, u)[m]
    y = u["y"][m].astype(np.int64)
    meta = dict(y=y.astype(float), elapsed_days=u["meta_gap"][m], i=u["meta_i"][m],
                rmse_bins_lapse=u["meta_rmse"][m])
    import pandas as pd
    direct = R.user_metrics(y, p, pd.DataFrame(meta))
    assert line["size"] == int(m.sum())
    assert line["user"] == 8002
    for key in ("RMSE", "LogLoss", "AUC"):
        assert line["metrics"][key] == pytest.approx(direct[key], abs=1e-6)


def test_score_refuses_final_range_before_writing(tmp_path):
    out = tmp_path / "final.jsonl"
    with pytest.raises(ValueError):
        T.score_users(T.ConstModel(), [9500], DATA, None, out)


def test_score_users_partial_file_on_refused_user_is_not_left_behind(tmp_path):
    """Expected: a run that refuses a user does not leave a truncated jsonl that looks like a result.
    Today score_users opens the output before the loop, so the file exists (empty) after a refusal."""
    out = tmp_path / "bad.jsonl"
    with pytest.raises(ValueError):
        T.score_users(T.ConstModel(), [1500], DATA, None, out)
    assert not out.exists()


# ---- speed -------------------------------------------------------------------------------------

def test_predict_speed_per_review_is_reported():
    """Per-review cost of the Python time loop with a trivial model (informational bound only)."""
    rng = np.random.default_rng(13)
    u = synth_user(rng, 20000, p=0.7, n_cards=50)
    model = EMAModel()
    t = time.time()
    T.predict_user(model, u)
    per_review_us = (time.time() - t) / 20000 * 1e6
    assert per_review_us < 2000, f"{per_review_us:.0f} us per review"
