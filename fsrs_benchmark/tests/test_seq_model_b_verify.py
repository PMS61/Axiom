"""Verifier tests for seq/model_b.py (Task 5): recall formula and t from log_card_gap_days, first reviews,
extreme gaps and long Again chains (finite values and gradients), gradient flow to every parameter group,
padding, chunking, and the robustness of the spacing test across seeds. Synthetic data only."""
import math
import time

import numpy as np
import torch

from fsrs_benchmark.srsb.seq import events as E
from fsrs_benchmark.srsb.seq import model_b as B
from fsrs_benchmark.srsb.seq import train as T
from fsrs_benchmark.tests.test_seq_model_b import live, run_logits, synth_users, true_recall, DECAY


def _logit_of(m, pre_row, card, state):
    return m.step(state, pre_row, torch.tensor([card]), torch.tensor([0]), torch.tensor([0]))


def _pre(gap_days, first=0.0):
    pre = torch.zeros(1, len(E.PRE_COLS))
    pre[0, 0] = math.log1p(gap_days)
    pre[0, E.PRE_COLS.index("is_first")] = first
    return pre


def _post(grade, y=None):
    post = torch.zeros(1, len(E.POST_COLS))
    post[0, grade] = 1.0
    post[0, E.POST_COLS.index("y")] = float(grade >= 1) if y is None else y
    return post


def test_recall_matches_closed_form_and_equals_0_9_at_s_for_many_decays():
    for raw in (-3.0, -1.5, 0.0, 1.0, 3.0):
        m = B.MemoryModel(8, 16)
        with torch.no_grad():
            m.decay_raw.fill_(raw)
        d = float(m.decay().detach())
        f = 0.9 ** (-1.0 / d) - 1.0
        # t = 0 is excluded: the model caps log R at LOGR_MAX = -1e-4, so R(0) = 0.9999 instead of 1 (see report).
        for s, t in ((0.5, 0.5), (3.0, 10.0), (40.0, 40.0), (900.0, 5.0), (30.0, 365.0)):
            got = float(m.recall(math.log(s), t).detach())
            want = (1.0 + f * t / s) ** (-d)
            assert abs(got - want) < 1e-5, (raw, s, t, got, want)
        assert abs(float(m.recall(math.log(7.0), 7.0).detach()) - 0.9) < 1e-5


def test_t_is_expm1_of_log_card_gap():
    # With the output layer at zero, logit = logit(R(t)) with t = expm1(pre[0]) (the inverse of log1p).
    m = B.MemoryModel(8, 16).eval()
    st = m.init_state(1, 1, 1, 1, "cpu")
    with torch.no_grad():
        st["c"][0, 0, 0] = math.log(4.0)
    for gap in (0.0, 1.0, 4.0, 30.0, 36500.0):
        logit = float(_logit_of(m, _pre(gap), 0, st).detach())
        r = float(m.recall(math.log(4.0), gap).detach())
        assert abs(logit - math.log(r / (1 - r))) < 1e-3 * max(1.0, abs(logit)), (gap, logit, r)


def test_first_review_uses_learner_state_only():
    m = live(B.build_b("S")).eval()
    st = m.init_state(1, 2, 1, 1, "cpu")
    pre = _pre(0.0, first=1.0)
    base = _logit_of(m, pre, 0, st)
    with torch.no_grad():                                   # give the card a huge state; a first review ignores it
        st["c"][0, 0] = torch.tensor([math.log(1e4), 5.0])
    assert torch.equal(base, _logit_of(m, pre, 0, st))
    lin = m.pred(torch.cat([st["l"], pre], dim=1)).squeeze(1)
    assert torch.allclose(base, lin.detach(), atol=1e-6)


def test_extreme_gaps_and_again_chain_stay_finite_with_gradients():
    torch.manual_seed(20)
    m = live(B.build_b("L")).train()
    with torch.no_grad():
        m.decay_raw.fill_(-30.0)                            # decay at its floor
    st = m.init_state(1, 1, 1, 1, "cpu")
    z = torch.zeros(1, dtype=torch.long)
    # Long chain of Again (grade 0) on one card with gap 0 and then huge gaps, with gradients on.
    gaps = [0.0] * 300 + [36500.0] * 50 + [1.0] * 200
    loss_terms = []
    for i, g in enumerate(gaps):
        pre = _pre(g, first=1.0 if i == 0 else 0.0)
        post = _post(0)
        logit = m.step(st, pre, z, z, z)
        assert torch.isfinite(logit).all(), (i, g, logit)
        loss_terms.append(torch.nn.functional.binary_cross_entropy_with_logits(logit, torch.zeros(1)))
        st = m.update(st, pre, post, z, z, z, torch.tensor([True]))
        assert torch.isfinite(st["c"]).all() and torch.isfinite(st["l"]).all()
        s_now = float(st["c"][0, 0, 0].detach().exp())
        assert 0.01 * (1 - 1e-5) <= s_now <= 36500.0 * (1 + 1e-5)     # float32 exp of the clamp is 36500.01
        assert abs(float(st["c"][0, 0, 1].detach())) <= 5.0 + 1e-6
    loss = torch.stack(loss_terms).mean()
    loss.backward()
    for n, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n


def test_gradients_flow_to_every_parameter_group():
    rng = np.random.default_rng(21)
    torch.manual_seed(21)
    m = live(B.build_b("M"), seed=21).train()
    users, _ = synth_users(rng, 2, 80, 6)
    batch = T._pad_batch(users, None, "cpu")
    st = m.init_state(batch["B"], batch["n_cards"], batch["n_notes"], batch["n_decks"], "cpu")
    logits, st = T.run_chunk(m, st, batch, 0, batch["T"])
    mask = batch["loss"]
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[mask], batch["y"][mask])
    loss.backward()
    groups = ["learner_gru", "card_mlp", "pred", "init_log_s", "init_d", "decay_raw"]
    for name, p in m.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert float(p.grad.abs().sum()) > 0.0, f"zero gradient: {name}"
    assert all(any(n.startswith(g) for n, _ in m.named_parameters()) for g in groups)


def test_padded_user_state_unchanged_after_its_length():
    torch.manual_seed(22)
    rng = np.random.default_rng(22)
    m = live(B.build_b("M"), seed=22).eval()
    users, _ = synth_users(rng, 2, 60, 5)
    users[0] = {k: (v[:12] if hasattr(v, "__len__") else v) for k, v in users[0].items()}
    batch = T._pad_batch(users, None, "cpu")
    st = m.init_state(batch["B"], batch["n_cards"], batch["n_notes"], batch["n_decks"], "cpu")
    _, st12 = T.run_chunk(m, st, batch, 0, 12)
    snap = {k: v.clone() for k, v in st12.items()}
    _, st_end = T.run_chunk(m, {k: v.clone() for k, v in snap.items()}, batch, 12, batch["T"])
    for key in ("c", "l"):
        assert torch.equal(snap[key][0], st_end[key][0]), key


def test_chunk_sizes_agree_on_padded_batch():
    rng = np.random.default_rng(23)
    m = live(B.build_b("M"), seed=23).eval()
    users, _ = synth_users(rng, 3, 120, 7)
    users[2] = {k: (v[:50] if hasattr(v, "__len__") else v) for k, v in users[2].items()}
    full = run_logits(m, users)
    for chunk in (1, 17, 64):
        assert torch.allclose(full, run_logits(m, users, chunk=chunk), atol=1e-5), chunk


def test_spacing_robust_across_seeds():
    # Same recipe as test_learns_synthetic_spacing, other seeds. Gap must stay under 0.01 for each.
    gaps = {}
    for seed in (4, 5):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        train_users, _ = synth_users(rng, 30, 300, 15)
        test_users, test_q = synth_users(rng, 8, 300, 15)
        m = B.build_b("S")
        T.train(m, train_users, epochs=25, lr=0.03, batch_users=10, chunk=150, log=lambda s: None)
        p = np.concatenate(T.predict_users(m, test_users))
        q = np.clip(np.concatenate(test_q), 1e-6, 1 - 1e-6)
        y = np.concatenate([u["y"] for u in test_users]).astype(float)
        model_ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        oracle_ll = -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
        gaps[seed] = model_ll - oracle_ll
    print(f"\nspacing gap by seed (model - oracle, log loss): {gaps}")
    assert all(g < 0.01 for g in gaps.values()), gaps


def test_size_report_and_speed():
    sizes = {s: B.n_params(B.build_b(s)) for s in ("S", "M", "L")}
    print(f"\nmodel B param counts: {sizes}")
    m = B.build_b("M").eval()
    rng = np.random.default_rng(24)
    users, _ = synth_users(rng, 1, 5000, 200)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        t0 = time.perf_counter()
        p = T.predict_user(m, users[0])
        dt = time.perf_counter() - t0
    finally:
        torch.set_num_threads(threads)
    assert np.isfinite(p).all()
    print(f"model B M predict, 1 thread: {dt / 5000 * 1e6:.1f} us/review")
