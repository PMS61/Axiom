"""Tests for seq/model_b.py (MemoryModel, approach B). Synthetic data only, generated from the FSRS-6 forgetting
curve with a known per-card stability, so the trained model can be compared with the generator's true probabilities."""
import math

import numpy as np
import pytest
import torch
from fsrs.scheduler import DEFAULT_PARAMETERS

from fsrs_benchmark.srsb.seq import events as E
from fsrs_benchmark.srsb.seq import model_b as B
from fsrs_benchmark.srsb.seq import train as T

DECAY = DEFAULT_PARAMETERS[20]                      # FSRS-6 default forgetting-curve decay (0.1542)
FACTOR = 0.9 ** (-1.0 / DECAY) - 1.0
S_BY_FIRST_GRADE = np.array([0.5, 2.0, 8.0, 30.0])  # true stability (days) by the card's first grade
P_FIRST = 0.75                                      # P(y=1) on a first review (grade 2-4 of 4)


def true_recall(t_days, s):
    return (1.0 + FACTOR * t_days / s) ** (-DECAY)


def synth_users(rng, n_users, n_reviews, n_cards):
    """Users whose cards each have a fixed stability S (set by the first grade). Later reviews are recalled
    with the FSRS-6 probability at the card gap. Returns (users, oracle q per row, grade per row)."""
    users, qs = [], []
    for _ in range(n_users):
        card = rng.integers(0, n_cards, n_reviews).astype(np.int64)
        first_grade = rng.integers(0, 4, n_cards)
        last_day = np.full(n_cards, -1.0)
        day = 0.0
        pre = np.zeros((n_reviews, E.PRE_COLS.index("st4") + 1), np.float32)
        post = np.zeros((n_reviews, len(E.POST_COLS)), np.float32)
        y = np.zeros(n_reviews, np.int8)
        q = np.zeros(n_reviews)
        first = np.zeros(n_reviews, bool)
        for i, c in enumerate(card):
            day += rng.integers(0, 3)
            if last_day[c] < 0:                       # first review of this card
                first[i] = True
                rating = first_grade[c] + 1
                yy = int(rating >= 2)
                q[i] = P_FIRST
                gap = 0.0
            else:
                gap = day - last_day[c] + rng.integers(1, 40)
                day = max(day, last_day[c] + gap)
                s = S_BY_FIRST_GRADE[first_grade[c]]
                q[i] = true_recall(gap, s)
                yy = int(rng.random() < q[i])
                rating = 3 if yy else 1
            last_day[c] = day
            y[i] = yy
            pre[i, 0] = np.log1p(gap)
            pre[i, E.PRE_COLS.index("is_first")] = float(first[i])
            post[i, rating - 1] = 1.0
            post[i, E.POST_COLS.index("y")] = yy
        users.append(dict(card=card, note=card.copy(), deck=card.copy(), pre=pre, post=post, y=y,
                          scored=np.ones(n_reviews, bool), loss=~first, test=np.ones(n_reviews, bool),
                          meta_gap=np.ones(n_reviews), meta_i=np.arange(1, n_reviews + 1, dtype=np.float64),
                          meta_rmse=np.zeros(n_reviews), review_th=np.arange(1, n_reviews + 1, dtype=np.int64)))
        qs.append(q)
    return users, qs


def run_logits(model, users, chunk=None):
    batch = T._pad_batch(users, None, "cpu")
    state = model.init_state(batch["B"], batch["n_cards"], batch["n_notes"], batch["n_decks"], "cpu")
    step = batch["T"] if chunk is None else chunk
    out = []
    for t0 in range(0, batch["T"], step):
        logits, state = T.run_chunk(model, state, batch, t0, min(batch["T"], t0 + step))
        out.append(logits)
    return torch.cat(out, dim=1).detach()


def live(model, seed=0):
    """Random output weights so the logits depend on the inputs (the zero init would make leak tests trivial)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.pred.weight.copy_(torch.randn(model.pred.weight.shape, generator=g) * 0.3)
        model.card_mlp[2].weight.copy_(torch.randn(model.card_mlp[2].weight.shape, generator=g) * 0.3)
        model.card_mlp[2].bias.copy_(torch.randn(2, generator=g) * 0.1)
    return model


def test_param_budget():
    counts = {s: B.n_params(B.build_b(s)) for s in ("S", "M", "L")}
    assert 1_500 <= counts["S"] <= 2_500                       # about 2k
    assert 8_000 <= counts["M"] <= 12_000                      # about 10k
    assert 35_000 <= counts["L"] <= 40_000                     # 35-40k, inside the 40k budget
    assert counts["S"] < counts["M"] < counts["L"]
    with pytest.raises(ValueError):
        B.build_b("XL")


def test_recall_falls_with_time():
    m = B.MemoryModel(8, 16)
    t = torch.linspace(0.0, 400.0, 200)
    r = m.recall(math.log(5.0), t)
    assert torch.isfinite(r).all()
    assert torch.all(r[1:] <= r[:-1] + 1e-7)                     # non-increasing in t
    assert float(r[0].detach()) > 0.99 and float(r[-1].detach()) < 0.5


def test_r_equals_0_9_at_t_equals_s():
    m = B.MemoryModel(8, 16)
    for s in (0.5, 3.0, 40.0, 900.0):
        assert abs(float(m.recall(math.log(s), s).detach()) - 0.9) < 1e-5


def test_zero_gap_logit_is_finite():
    m = B.MemoryModel(8, 16)
    st = m.init_state(1, 2, 1, 1, "cpu")
    pre = torch.zeros(1, len(E.PRE_COLS))                     # t = 0, not first
    logit = m.step(st, pre, torch.tensor([0]), torch.tensor([0]), torch.tensor([0]))
    assert torch.isfinite(logit).all()


def test_no_leak_from_current_answer():
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    m = live(B.build_b("M")).eval()
    users, _ = synth_users(rng, 1, 60, 6)
    u1 = users[0]
    u2 = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in u1.items()}
    t = 25
    u2["post"] = u1["post"].copy()
    u2["post"][t:] = np.roll(u1["post"][t:], 1, axis=1)
    u2["y"] = u1["y"].copy()
    u2["y"][t:] = 1 - u1["y"][t:]
    l1, l2 = run_logits(m, [u1]), run_logits(m, [u2])
    assert torch.allclose(l1[:, :t + 1], l2[:, :t + 1], atol=1e-6)
    assert not torch.allclose(l1[:, t + 1:], l2[:, t + 1:])


def test_first_review_sets_card_from_table_by_grade():
    m = live(B.build_b("S")).eval()
    st = m.init_state(1, 3, 1, 1, "cpu")
    pre = torch.zeros(1, len(E.PRE_COLS))
    pre[:, E.PRE_COLS.index("is_first")] = 1.0
    post = torch.zeros(1, len(E.POST_COLS))
    post[:, 3] = 1.0                                              # rating 4 (Easy)
    post[:, E.POST_COLS.index("y")] = 1.0
    z = torch.zeros(1, dtype=torch.long)
    st = m.update(st, pre, post, torch.tensor([2]), z, z, torch.tensor([True]))
    assert torch.allclose(st["c"][0, 2], torch.stack([m.init_log_s[3], m.init_d[3]]).detach(), atol=1e-6)
    assert st["c"][0, 0].abs().sum() == 0 and st["c"][0, 1].abs().sum() == 0   # other cards untouched


def test_padding_keeps_state_and_other_cards_untouched():
    torch.manual_seed(1)
    m = live(B.build_b("S")).eval()
    st = m.init_state(2, 3, 1, 1, "cpu")
    pre = torch.zeros(2, len(E.PRE_COLS))
    pre[:, 0] = 1.0
    post = torch.zeros(2, len(E.POST_COLS))
    post[:, 1] = 1.0
    z = torch.zeros(2, dtype=torch.long)
    st = m.update(st, pre, post, torch.tensor([1, 1]), z, z, torch.tensor([True, False]))
    assert st["c"][0, 1].abs().sum() > 0                          # active row: its card changed
    assert st["c"][1].abs().sum() == 0                            # padded row: nothing changed
    assert st["l"][1].abs().sum() == 0 and st["l"][0].abs().sum() > 0
    assert st["c"][0, 0].abs().sum() == 0 and st["c"][0, 2].abs().sum() == 0


def test_chunked_equals_unchunked():
    rng = np.random.default_rng(2)
    m = live(B.build_b("M")).eval()
    users, _ = synth_users(rng, 2, 150, 8)
    users[1] = {k: (v[:90] if hasattr(v, "__len__") else v) for k, v in users[1].items()}
    full = run_logits(m, users)
    chunked = run_logits(m, users, chunk=23)
    assert torch.allclose(full, chunked, atol=1e-5)


def spacing_gap(seed: int):
    """The shared spacing recipe: train S on 30 synthetic users (300 reviews, 15 cards each), then compare the
    log loss on 8 held-out users with the generator's true probabilities. Returns (model_ll, oracle_ll, gap).
    Recipe (chosen on seeds 3-5, see the verifier report): lr 0.03 for 20 epochs, then 0.01 for 8; batch 10
    users; chunk 300 = the whole stream, so no truncated BPTT. Shorter chunks (75, 150) and bigger batches (15, 30)
    gave gaps above 0.01 on some seeds."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    train_users, _ = synth_users(rng, 30, 300, 15)
    test_users, test_q = synth_users(rng, 8, 300, 15)
    m = B.build_b("S")
    T.train(m, train_users, epochs=20, lr=0.03, batch_users=10, chunk=300, log=lambda s: None)
    T.train(m, train_users, epochs=8, lr=0.01, batch_users=10, chunk=300, log=lambda s: None)
    p = np.concatenate(T.predict_users(m, test_users))
    q = np.clip(np.concatenate(test_q), 1e-6, 1 - 1e-6)
    y = np.concatenate([u["y"] for u in test_users]).astype(float)
    model_ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    oracle_ll = -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    return model_ll, oracle_ll, model_ll - oracle_ll, y


def test_learns_synthetic_spacing():
    model_ll, oracle_ll, gap, y = spacing_gap(3)
    # Measured with this recipe: seed 3 gap 0.0047 (seeds 4, 5: 0.0045, 0.0096).
    base = -np.mean(y * np.log(y.mean()) + (1 - y) * np.log(1 - y.mean()))
    assert gap < 0.01, (model_ll, oracle_ll)
    assert model_ll < base


def test_b_grade_head_aux_loss():
    """Off: zeros. On: finite, >= 0, zero on Again rows; post_t is used only as the target (logits unchanged)."""
    import torch
    from fsrs_benchmark.srsb.seq import events as E
    from fsrs_benchmark.srsb.seq import model_b as MB
    torch.manual_seed(0)
    B = 6
    pre = torch.randn(B, len(E.PRE_COLS))
    pre[:, E.PRE_COLS.index("is_first")] = 0.0
    post = torch.zeros(B, len(E.POST_COLS))
    grades = torch.tensor([0, 1, 2, 3, 0, 2])
    post[torch.arange(B), grades] = 1.0
    card = torch.zeros(B, dtype=torch.long)
    for flag in (False, True):
        m = MB.build_b("S", grade_head=flag).eval()
        st = m.init_state(B, 3, 1, 1, "cpu")
        aux = m.aux_loss(st, pre, post, card, card, card)
        assert aux.shape == (B,) and torch.isfinite(aux).all()
        if not flag:
            assert (aux == 0).all()
        else:
            assert (aux[grades == 0] == 0).all() and (aux[grades > 0] > 0).all()
            other = torch.zeros_like(post)
            other[torch.arange(B), (grades + 1) % 4] = 1.0
            l1 = m.step(st, pre, card, card, card)
            m.aux_loss(st, pre, other, card, card, card)
            assert torch.equal(l1, m.step(st, pre, card, card, card))
    assert MB.n_params(MB.build_b("L", grade_head=True)) <= 40_000
