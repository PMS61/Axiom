"""Tests for fsrs_benchmark/srsb/seq/train.py: the model interface, chunked == unchunked prediction,
padding that leaves states unchanged, ConstModel learning the base rate, and score_users writing
srs-benchmark style lines. Real data: local users 2302 and 8002 only (small streams, to keep the run short)."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from fsrs_benchmark.srsb.seq import events as E
from fsrs_benchmark.srsb.seq import train as T

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "anki10k"
REAL = [2302, 8002]
needs_data = pytest.mark.skipif(not all((DATA / "revlogs" / f"user_id={u}").exists() for u in REAL),
                                reason="local anki10k data not present")


def synth_user(rng, n, p=0.8, n_cards=5, test_from=None):
    """A user dict shaped like seq/events.py output (no srs-benchmark loader needed)."""
    card = rng.integers(0, n_cards, n).astype(np.int64)
    first = np.zeros(n, bool)
    seen = set()
    for i, c in enumerate(card):
        if c not in seen:
            first[i] = True
            seen.add(c)
    y = (rng.random(n) < p).astype(np.int8)
    pre = np.zeros((n, len(E.PRE_COLS)), np.float32)
    pre[:, 0] = rng.random(n).astype(np.float32)
    pre[:, 2] = first
    post = np.zeros((n, len(E.POST_COLS)), np.float32)
    post[:, 4] = y
    test = ~first.copy()
    if test_from is not None:
        test[:] = False
        test[test_from:] = ~first[test_from:]
    return dict(card=card, note=(card // 2).astype(np.int64), deck=(card // 3).astype(np.int64),
                pre=pre, post=post, y=y, scored=~first, loss=~first, test=test,
                meta_gap=rng.integers(1, 30, n).astype(np.float64),
                meta_i=np.arange(1, n + 1, dtype=np.float64),
                meta_rmse=rng.random(n) * 0.1, review_th=np.arange(1, n + 1, dtype=np.int64))


def _logit(p):
    p = torch.clamp(p, 1e-4, 1 - 1e-4)
    return torch.log(p) - torch.log1p(-p)


class EMAModel(nn.Module):
    """Toy stateful model: a per-user and a per-card exponential moving average of y feed the logit."""

    def __init__(self, alpha=0.2):
        super().__init__()
        self.alpha = alpha
        self.a = nn.Parameter(torch.tensor(1.0))
        self.b = nn.Parameter(torch.tensor(0.0))
        self.c = nn.Parameter(torch.tensor(0.0))

    def init_state(self, batch_size, n_cards, n_notes, n_decks, device):
        return {"user": torch.full((batch_size, 1), 0.5, device=device),
                "card": torch.full((batch_size, n_cards), 0.5, device=device)}

    def step(self, state, pre_t, card_t, note_t, deck_t):
        cm = state["card"].gather(1, card_t[:, None]).squeeze(1)
        um = state["user"].squeeze(1)
        return self.a * _logit(cm) + self.b * _logit(um) + self.c * pre_t[:, 0]

    def update(self, state, pre_t, post_t, card_t, note_t, deck_t, active):
        y = post_t[:, 4]
        um = state["user"].squeeze(1)
        cm = state["card"].gather(1, card_t[:, None]).squeeze(1)
        um2 = torch.where(active, um + self.alpha * (y - um), um)
        cm2 = torch.where(active, cm + self.alpha * (y - cm), cm)
        card2 = state["card"].scatter(1, card_t[:, None], cm2[:, None])
        return {"user": um2[:, None], "card": card2}


def test_const_model_learns_base_rate():
    rng = np.random.default_rng(0)
    users = [synth_user(rng, 300, p=0.8) for _ in range(20)]
    model = T.ConstModel()
    losses = T.train(model, users, epochs=100, lr=0.1, log=lambda *_: None)
    assert len(losses) == 100 and np.isfinite(losses).all()
    rate = np.concatenate([u["y"][u["loss"]] for u in users]).mean()
    p = T.predict_user(model, users[0])
    assert abs(p.mean() - rate) < 0.02


def test_chunked_equals_unchunked():
    rng = np.random.default_rng(1)
    ev = synth_user(rng, 5000, p=0.7, n_cards=30)
    model = EMAModel()
    a = T.predict_user(model, ev, chunk=97)
    b = T.predict_user(model, ev, chunk=5000)
    assert a.shape == (5000,)
    assert np.allclose(a, b, atol=1e-5)
    assert np.isfinite(a).all() and (a > 0).all() and (a < 1).all()


def test_padding_does_not_change_state_or_predictions():
    """A short and a long user in one padded batch give the same states and predictions as each alone."""
    rng = np.random.default_rng(2)
    short = synth_user(rng, 40, n_cards=5)
    long = synth_user(rng, 90, n_cards=5)
    model = EMAModel()
    alone_short = T.predict_user(model, short)
    alone_long = T.predict_user(model, long)
    both = T.predict_users(model, [short, long])
    assert np.allclose(both[0], alone_short, atol=1e-6)
    assert np.allclose(both[1], alone_long, atol=1e-6)

    for u in (short, long):
        batch_alone = T._pad_batch([u], None, "cpu")
        st_alone = T._init_state(model, batch_alone, "cpu")
        _, st_alone = T.run_chunk(model, st_alone, batch_alone, 0, batch_alone["T"])
        batch_pair = T._pad_batch([short, long], None, "cpu")
        st_pair = T._init_state(model, batch_pair, "cpu")
        _, st_pair = T.run_chunk(model, st_pair, batch_pair, 0, batch_pair["T"])
        b = 0 if u is short else 1
        n_c = st_alone["card"].shape[1]
        assert torch.allclose(st_pair["user"][b], st_alone["user"][0])
        assert torch.allclose(st_pair["card"][b, :n_c], st_alone["card"][0])


def test_update_with_inactive_row_keeps_state():
    model = EMAModel()
    state = model.init_state(2, 4, 1, 1, "cpu")
    state = {k: v + torch.rand_like(v) for k, v in state.items()}
    pre = torch.zeros(2, 9)
    post = torch.zeros(2, 7)
    post[:, 4] = 1.0
    card = torch.tensor([1, 2])
    zero = torch.zeros(2, dtype=torch.long)
    new = model.update(state, pre, post, card, zero, zero, torch.tensor([True, False]))
    assert torch.equal(new["user"][1], state["user"][1]) and torch.equal(new["card"][1], state["card"][1])
    assert not torch.equal(new["user"][0], state["user"][0])


def test_train_with_small_chunks_runs_and_improves():
    rng = np.random.default_rng(3)
    users = [synth_user(rng, 300, p=0.9, n_cards=6) for _ in range(6)]
    model = EMAModel()
    before = [p.detach().clone() for p in model.parameters()]
    losses = T.train(model, users, epochs=3, lr=0.05, batch_users=4, chunk=64, log=lambda *_: None)
    assert np.isfinite(losses).all()
    assert losses[-1] < losses[0]
    assert any(not torch.equal(b, a) for b, a in zip(before, model.parameters()))


def test_train_rejects_empty_user_list():
    with pytest.raises(ValueError):
        T.train(T.ConstModel(), [], epochs=1, lr=0.1)


def test_score_users_skips_no_test_rows_and_refuses_1_2000(tmp_path, monkeypatch):
    rng = np.random.default_rng(4)
    no_test = synth_user(rng, 50)
    no_test["test"][:] = False
    with_test = synth_user(rng, 200, test_from=100)
    fake = {8001: no_test, 8002: with_test}
    def fake_events(uid, *a, **k):
        E.check_user(uid)                        # the real guard still runs first
        return fake[uid]
    monkeypatch.setattr(E, "user_events", fake_events)
    out = tmp_path / "score.jsonl"
    res = T.score_users(T.ConstModel(), [8001, 8002], DATA, None, out)
    assert res == {"written": [8002], "skipped": [8001]}
    lines = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(lines) == 1 and {"user", "size", "metrics"} <= set(lines[0])
    assert lines[0]["size"] == int(with_test["test"].sum())
    assert {"RMSE", "LogLoss", "AUC"} <= set(lines[0]["metrics"])
    with pytest.raises(ValueError):
        T.score_users(T.ConstModel(), [1500], DATA, None, tmp_path / "bad.jsonl")


@needs_data
def test_real_users_smoke(tmp_path, monkeypatch):
    """Phase-1 smoke: ConstModel trained 1 epoch on local users 2301-2303, scored on 8002 and 8052. A
    synthetic user in 8001-8100 with no scored rows is skipped, not raised."""
    cache = tmp_path / "cache"
    model = T.ConstModel()
    T.train(model, [E.user_events(u, DATA, cache) for u in (2301, 2302, 2303)], epochs=1, lr=0.05,
            log=lambda *_: None)
    empty = synth_user(np.random.default_rng(5), 30)
    empty["test"][:] = False
    empty["scored"][:] = False
    real = {8002: E.user_events(8002, DATA, cache), 8052: E.user_events(8052, DATA, cache)}

    def fake_events(uid, *a, **k):
        E.check_user(uid)
        return empty if uid == 8099 else real[uid]
    monkeypatch.setattr(E, "user_events", fake_events)
    out = tmp_path / "smoke.jsonl"
    res = T.score_users(model, [8002, 8099, 8052], DATA, cache, out)
    assert res == {"written": [8002, 8052], "skipped": [8099]}
    lines = [json.loads(l) for l in out.read_text().splitlines()]
    assert [l["user"] for l in lines] == [8002, 8052]
    for l in lines:
        assert l["size"] > 0
        assert all(np.isfinite(v) for v in l["metrics"].values() if v is not None)


def test_batched_prediction_matches_one_user_at_a_time():
    """predict_users on a group gives the same p as predict_user per user (padding never leaks)."""
    import numpy as np
    import torch
    from fsrs_benchmark.srsb.seq import train as T
    from fsrs_benchmark.srsb.seq.model_a import build_a
    from fsrs_benchmark.srsb.seq.model_b import build_b
    rng = np.random.default_rng(3)
    def fake(n):
        return dict(pre=rng.normal(size=(n, 9)).astype(np.float32), post=rng.normal(size=(n, 7)).astype(np.float32),
                    card=rng.integers(0, 30, n), note=rng.integers(0, 20, n), deck=rng.integers(0, 3, n),
                    y=(rng.random(n) < .9).astype(np.float32), loss=rng.random(n) < .5)
    evs = [fake(n) for n in (5, 40, 17)]
    for m in (build_a("S"), build_b("S")):
        torch.manual_seed(0)
        group = T.predict_users(m, evs)
        for ev, g in zip(evs, group):
            np.testing.assert_allclose(g, T.predict_user(m, ev), rtol=1e-5, atol=1e-6)
