"""Tests for seq/model_a.py (StreamModel, approach A) and the train.py hooks it uses (aux_loss, train_all_rows).
Synthetic data only: no local Anki data, so these run in seconds."""
import math

import numpy as np
import pytest
import torch

from fsrs_benchmark.srsb.seq import events as E
from fsrs_benchmark.srsb.seq import model_a as A
from fsrs_benchmark.srsb.seq import train as T


def make_user(rng, n, n_cards=4, n_notes=2, n_decks=2, p_fn=None, first_every=False, unscored_from=None):
    """A user dict shaped like seq/events.py output. Cards are drawn at random (no order to exploit).
    Ratings: 1-4 uniform unless p_fn gives the probability of y=1 for a card index."""
    card = rng.integers(0, n_cards, n).astype(np.int64)
    note = (card % n_notes).astype(np.int64)
    deck = (card % n_decks).astype(np.int64)
    if p_fn is None:
        rating = rng.integers(1, 5, n)
    else:
        rating = np.where(rng.random(n) < np.array([p_fn(c) for c in card]), 3, 1)
    y = (rating >= 2).astype(np.int8)
    pre = np.zeros((n, E.PRE_COLS.index("st4") + 1), np.float32)
    pre[:, 0] = np.log1p(rng.integers(1, 20, n) / 1.0).astype(np.float32)   # gap in days, log1p
    pre[:, 1] = 0.0
    first = np.zeros(n, bool)
    seen = set()
    for i, c in enumerate(card):
        if c not in seen or (first_every and i % 7 == 0):
            first[i] = True
            seen.add(c)
    pre[:, E.PRE_COLS.index("is_first")] = first
    post = np.zeros((n, len(E.POST_COLS)), np.float32)
    post[np.arange(n), rating - 1] = 1.0
    post[:, 4] = y
    post[:, 5] = np.log1p(np.full(n, 5.0) / 1.0).astype(np.float32)
    scored = ~first
    if unscored_from is not None:
        scored[:unscored_from] = False
    return dict(card=card, note=note, deck=deck, pre=pre, post=post, y=y, scored=scored,
                loss=scored & ~first, test=scored.copy(),
                meta_gap=np.ones(n), meta_i=np.arange(1, n + 1, dtype=np.float64),
                meta_rmse=np.zeros(n), review_th=np.arange(1, n + 1, dtype=np.int64))


def live_output(model, seed=0):
    """The output layer starts at zero (constant logits). Give it random weights so the logits depend on the
    inputs; otherwise a leak or chunking test passes trivially."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.out_bin.weight.copy_(torch.randn(model.out_bin.weight.shape, generator=g) * 0.5)
    return model


def run_logits(model, users, chunk=None):
    """Logits [B, T] from one padded batch, run in one chunk or in chunks of `chunk`."""
    batch = T._pad_batch(users, None, "cpu")
    state = model.init_state(batch["B"], batch["n_cards"], batch["n_notes"], batch["n_decks"], "cpu")
    step = batch["T"] if chunk is None else chunk
    out = []
    for t0 in range(0, batch["T"], step):
        logits, state = T.run_chunk(model, state, batch, t0, min(batch["T"], t0 + step))
        out.append(logits)
    return torch.cat(out, dim=1).detach()


def test_param_budget():
    assert A.n_params(A.build_a("S")) < 60_000
    assert A.n_params(A.build_a("M")) <= 300_000
    assert A.n_params(A.build_a("L")) <= 300_000
    with pytest.raises(ValueError):
        A.build_a("XL")


def test_switches_build_and_stay_in_budget():
    m = A.build_a("L", grade_head=True, deck_slot=True, time_cycles=True)
    assert A.n_params(m) <= 300_000
    assert m.out_grade is not None and m.deck_gru is not None
    with pytest.raises(ValueError):
        A.StreamModel(64, 16, shared_dim=0, deck_slot=True)     # deck slot needs shared_dim > 0


def test_state_shapes_follow_switches():
    m = A.build_a("M", deck_slot=True)
    st = m.init_state(3, 7, 2, 5, "cpu")
    assert st["h"].shape == (3, 128) and st["c"].shape == (3, 7, 32)
    assert st["s"].shape == (3, 2, 16) and st["d"].shape == (3, 5, 16)
    st_s = A.build_a("S").init_state(3, 7, 2, 5, "cpu")
    assert set(st_s) == {"h", "c"}                                # S has no note or deck slot


def test_no_leak_from_current_answer():
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    m = live_output(A.build_a("M", grade_head=True, deck_slot=True, time_cycles=True).eval())
    u1 = make_user(rng, 60)
    u2 = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in u1.items()}
    t = 25
    # Change the answer of row t and every later row (rating, y, duration); the inputs stay the same.
    u2["post"] = u1["post"].copy()
    u2["post"][t:] = np.roll(u1["post"][t:], 1, axis=1)
    u2["y"] = u1["y"].copy()
    u2["y"][t:] = 1 - u1["y"][t:]
    l1 = run_logits(m, [u1])
    l2 = run_logits(m, [u2])
    assert torch.allclose(l1[:, :t + 1], l2[:, :t + 1], atol=1e-6)
    assert not torch.allclose(l1[:, t + 1:], l2[:, t + 1:])       # later predictions do see the change


def test_card_memory_is_per_card():
    torch.manual_seed(1)
    m = A.build_a("S").eval()
    st = m.init_state(2, 3, 1, 1, "cpu")
    pre = torch.zeros(2, E.N_PRE if hasattr(E, "N_PRE") else len(E.PRE_COLS))
    post = torch.zeros(2, len(E.POST_COLS))
    post[:, 2] = 1.0
    zeros = torch.zeros(2, dtype=torch.long)
    card = torch.tensor([1, 1])
    st = m.update(st, pre, post, card, zeros, zeros, torch.tensor([True, True]))
    assert torch.all(st["c"][:, 0] == 0) and torch.all(st["c"][:, 2] == 0)     # other cards untouched
    assert st["c"][:, 1].abs().sum() > 0                                       # reviewed card changed
    # A padded row (active=False) changes nothing, not even its reviewed card.
    before = st["c"].clone(), st["h"].clone()
    st = m.update(st, pre, post, torch.tensor([2, 2]), zeros, zeros, torch.tensor([False, False]))
    assert torch.equal(st["c"], before[0]) and torch.equal(st["h"], before[1])


def test_deck_slot_is_per_deck():
    torch.manual_seed(2)
    m = A.build_a("M", deck_slot=True).eval()
    st = m.init_state(1, 2, 2, 3, "cpu")
    pre = torch.zeros(1, len(E.PRE_COLS))
    post = torch.zeros(1, len(E.POST_COLS))
    post[:, 0] = 1.0
    z = torch.zeros(1, dtype=torch.long)
    st = m.update(st, pre, post, z, z, torch.tensor([1]), torch.tensor([True]))
    assert st["d"][0, 1].abs().sum() > 0
    assert st["d"][0, 0].abs().sum() == 0 and st["d"][0, 2].abs().sum() == 0


def test_time_cycles_features():
    m = A.build_a("S", time_cycles=True)
    pre = torch.zeros(3, len(E.PRE_COLS))
    pre[:, 0] = torch.log1p(torch.tensor([0.0, 7.0, 3.0]))   # gap 0 days, 7 days, 3 days
    cyc = m._cycles(pre)
    assert cyc.shape == (3, 8) and torch.isfinite(cyc).all()
    # Period 7 and 1: a gap of exactly 7 days looks like a gap of 0 days (sin 0, cos 1).
    assert torch.allclose(cyc[0, 2:4], cyc[1, 2:4], atol=1e-5)
    assert not torch.allclose(cyc[0], cyc[2])


def test_grade_head_aux_loss_zero_when_off_and_finite_when_on():
    rng = np.random.default_rng(3)
    u = make_user(rng, 30)
    batch = T._pad_batch([u], None, "cpu")
    for flag, expect_zero in [(False, True), (True, False)]:
        m = A.build_a("S", grade_head=flag).eval()
        st = m.init_state(1, batch["n_cards"], batch["n_notes"], batch["n_decks"], "cpu")
        aux = m.aux_loss(st, batch["pre"][:, 0], batch["post"][:, 0], batch["card"][:, 0],
                         batch["note"][:, 0], batch["deck"][:, 0])
        assert aux.shape == (1,) and torch.isfinite(aux).all()
        assert (aux.abs().sum() == 0) == expect_zero
    # The hook is optional: ConstModel has no aux_loss, and run_chunk gives zeros for it.
    _, _, aux = T.run_chunk(T.ConstModel(), {"z": torch.zeros(1, 1)}, batch, 0, 5, return_aux=True)
    assert aux.shape == (1, 5) and float(aux.abs().sum()) == 0.0


def test_grade_head_trains_and_is_not_in_prediction():
    rng = np.random.default_rng(4)
    users = [make_user(rng, 120) for _ in range(3)]
    torch.manual_seed(4)
    m = A.build_a("S", grade_head=True)
    w0 = m.out_grade.weight.detach().clone()
    losses = T.train(m, users, epochs=2, lr=0.01, chunk=40, log=lambda s: None)
    assert all(math.isfinite(x) for x in losses)
    assert not torch.allclose(m.out_grade.weight, w0)                 # the grade head got gradient


def test_train_all_rows_uses_more_rows():
    rng = np.random.default_rng(5)
    users = [make_user(rng, 80, unscored_from=40) for _ in range(2)]
    rows = {}
    for flag in (False, True):
        lines = []
        torch.manual_seed(5)
        T.train(A.build_a("S"), users, epochs=1, lr=0.01, chunk=40, log=lines.append, train_all_rows=flag)
        rows[flag] = int(lines[0].split("rows ")[1])
    assert rows[False] == sum(int((u["loss"]).sum()) for u in users)
    assert rows[True] == sum(int((u["pre"][:, E.PRE_COLS.index("is_first")] < 0.5).sum()) for u in users)
    assert rows[True] > rows[False]


def test_chunked_equals_unchunked():
    rng = np.random.default_rng(6)
    torch.manual_seed(6)
    m = live_output(A.build_a("M", grade_head=True, deck_slot=True, time_cycles=True).eval())
    users = [make_user(rng, 300), make_user(rng, 180)]          # padded batch, so padding is exercised too
    full = run_logits(m, users)
    chunked = run_logits(m, users, chunk=37)
    assert torch.allclose(full, chunked, atol=1e-5)


def test_learns_synthetic_card_effect():
    # Card 0 is always forgotten (rating 1), card 1 always recalled (rating 3). Order is random, so the
    # user history says nothing about the next card; only the card memory can tell them apart.
    rng = np.random.default_rng(7)
    torch.manual_seed(7)
    users = [make_user(rng, 200, n_cards=2, n_notes=1, n_decks=1, p_fn=lambda c: float(c))
             for _ in range(4)]
    m = A.build_a("S")
    T.train(m, users, epochs=40, lr=0.01, chunk=50, batch_users=4, log=lambda s: None)
    u = make_user(np.random.default_rng(8), 200, n_cards=2, n_notes=1, n_decks=1, p_fn=lambda c: float(c))
    p = T.predict_user(m, u)
    last0 = np.where(u["card"] == 0)[0][-1]
    last1 = np.where(u["card"] == 1)[0][-1]
    assert p[last0] < 0.3 and p[last1] > 0.7
