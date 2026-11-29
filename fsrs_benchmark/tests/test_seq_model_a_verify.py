"""Verifier tests for seq/model_a.py (Task 4): leakage, in-place state writes under autograd, padding masks,
switches, budget, train_all_rows. Synthetic users only (no local Anki data). Runs in well under a minute."""
import math
import time

import numpy as np
import torch

from fsrs_benchmark.srsb.seq import events as E
from fsrs_benchmark.srsb.seq import model_a as A
from fsrs_benchmark.srsb.seq import train as T
from fsrs_benchmark.tests.test_seq_model_a import make_user, live_output, run_logits

ALL_SWITCHES = dict(grade_head=True, deck_slot=True, time_cycles=True)
PARAM_GROUPS = ["user_gru", "card_gru", "note_gru", "deck_gru", "trunk", "out_bin", "out_grade"]


def _run_states(model, batch, t0, t1, state):
    # run_chunk mutates and returns the same dict, so snapshot before continuing.
    _, state = T.run_chunk(model, state, batch, t0, t1)
    return {k: v.clone() for k, v in state.items()}


def test_all_parameter_groups_get_gradient_with_all_switches():
    # live output so the gradient can reach the GRUs (the zero-initialised output layer blocks it at step 0).
    torch.manual_seed(10)
    rng = np.random.default_rng(10)
    m = live_output(A.build_a("M", **ALL_SWITCHES), seed=10)
    users = [make_user(rng, 80, n_cards=5, n_notes=3, n_decks=3), make_user(rng, 50, n_cards=5, n_notes=3, n_decks=3)]
    batch = T._pad_batch(users, None, "cpu")
    state = m.init_state(batch["B"], batch["n_cards"], batch["n_notes"], batch["n_decks"], "cpu")
    logits, state, aux = T.run_chunk(m, state, batch, 0, batch["T"], return_aux=True)
    m_loss = batch["loss"]
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[m_loss], batch["y"][m_loss]) \
        + aux[m_loss].mean()
    loss.backward()
    grads = {n: p.grad for n, p in m.named_parameters()}
    for group in PARAM_GROUPS:
        gs = [g for n, g in grads.items() if n.startswith(group + ".") or n.startswith(group + "_")]
        assert gs, f"no parameters named {group}"
        for g in gs:
            assert g is not None and torch.isfinite(g).all()
            assert float(g.abs().sum()) > 0.0, f"zero gradient in {group}"


def test_inplace_state_writes_survive_chunked_backward():
    # Two chunks with a detach in between, the real trainer path, all switches on, and a clean backward each time.
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    m = live_output(A.build_a("M", **ALL_SWITCHES), seed=11)
    users = [make_user(rng, 90, n_cards=4, n_notes=2, n_decks=2)]
    batch = T._pad_batch(users, None, "cpu")
    state = m.init_state(batch["B"], batch["n_cards"], batch["n_notes"], batch["n_decks"], "cpu")
    for t0 in range(0, batch["T"], 30):
        t1 = min(batch["T"], t0 + 30)
        logits, state, aux = T.run_chunk(m, state, batch, t0, t1, return_aux=True)
        loss = logits.pow(2).mean() + aux.mean()
        m.zero_grad()
        loss.backward()                                  # must not raise "modified by an inplace operation"
        state = {k: v.detach() for k, v in state.items()}
    assert all(not v.requires_grad for v in state.values())


def test_training_loss_falls_on_card_memory_task_with_all_switches():
    # Card 0 is always forgotten, card 1 always recalled; order is random, so only card memory can tell them apart.
    rng = np.random.default_rng(12)
    torch.manual_seed(12)
    users = [make_user(rng, 160, n_cards=2, n_notes=2, n_decks=2, p_fn=lambda c: float(c)) for _ in range(4)]
    m = A.build_a("M", **ALL_SWITCHES)
    losses = T.train(m, users, epochs=12, lr=0.01, chunk=40, batch_users=4, log=lambda s: None)
    assert all(math.isfinite(x) for x in losses)
    assert losses[-1] < losses[0] - 0.1, losses
    u = make_user(np.random.default_rng(13), 200, n_cards=2, n_notes=2, n_decks=2, p_fn=lambda c: float(c))
    p = T.predict_user(m, u)
    assert p[np.where(u["card"] == 0)[0][-1]] < p[np.where(u["card"] == 1)[0][-1]]


def test_padded_users_keep_every_state_part():
    # Short user (10 reviews) batched with a long one (60). After its last real row, the short user's state
    # (h, c, s, d) must not change for the rest of the batch.
    torch.manual_seed(14)
    rng = np.random.default_rng(14)
    m = live_output(A.build_a("M", **ALL_SWITCHES).eval(), seed=14)
    short = make_user(rng, 10, n_cards=3, n_notes=3, n_decks=3)
    long_ = make_user(rng, 60, n_cards=3, n_notes=3, n_decks=3)
    batch = T._pad_batch([short, long_], None, "cpu")
    st = m.init_state(batch["B"], batch["n_cards"], batch["n_notes"], batch["n_decks"], "cpu")
    st10 = _run_states(m, batch, 0, 10, st)
    st_end = _run_states(m, batch, 10, batch["T"], {k: v.clone() for k, v in st10.items()})
    for key in ("h", "c", "s", "d"):
        assert key in st10
        assert torch.equal(st10[key][0], st_end[key][0]), f"padded user changed state part {key}"
    # Sanity: the long user did change, so the test is not vacuous.
    assert not torch.equal(st10["h"][1], st_end["h"][1])


def test_grade_head_aux_uses_post_only_as_target():
    torch.manual_seed(15)
    rng = np.random.default_rng(15)
    m = live_output(A.build_a("S", grade_head=True).eval(), seed=15)
    u = make_user(rng, 30)
    batch = T._pad_batch([u], None, "cpu")
    st = m.init_state(1, batch["n_cards"], batch["n_notes"], batch["n_decks"], "cpu")
    st = _run_states(m, batch, 0, 12, st)
    args = (batch["pre"][:, 12], None, batch["card"][:, 12], batch["note"][:, 12], batch["deck"][:, 12])
    post = batch["post"][:, 12].clone()
    base = m.aux_loss(st, args[0], post, args[2], args[3], args[4])
    # Columns 4-6 (y, log duration, cap flag) are not the grade target: changing them must not change the loss.
    post_alt = post.clone()
    post_alt[:, 4:] = torch.tensor([1.0, 9.0, 1.0])
    assert torch.equal(base, m.aux_loss(st, args[0], post_alt, args[2], args[3], args[4]))
    # The rating does change the target, so the loss changes.
    post_other = torch.zeros_like(post)
    post_other[:, (int(post[0, :4].argmax()) + 1) % 4] = 1.0
    assert not torch.equal(base, m.aux_loss(st, args[0], post_other, args[2], args[3], args[4]))


def test_grade_head_and_switches_do_not_change_binary_path_when_off_or_given_same_weights():
    torch.manual_seed(16)
    rng = np.random.default_rng(16)
    u = make_user(rng, 40, n_cards=4, n_notes=2, n_decks=2)
    base = live_output(A.build_a("M", deck_slot=True).eval(), seed=16)
    with_grade = A.build_a("M", deck_slot=True, grade_head=True).eval()
    sd = {k: v for k, v in base.state_dict().items()}
    with_grade.load_state_dict({**sd, **{k: v for k, v in with_grade.state_dict().items() if k.startswith("out_grade")}})
    assert torch.allclose(run_logits(base, [u]), run_logits(with_grade, [u]), atol=1e-6)


def test_deck_slot_changes_predictions_only_when_on():
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    u = make_user(rng, 40, n_cards=4, n_notes=2, n_decks=3)
    u2 = dict(u)
    u2["deck"] = np.zeros_like(u["deck"])                  # all reviews in one deck: a different partition
    off = live_output(A.build_a("M").eval(), seed=17)
    assert torch.allclose(run_logits(off, [u]), run_logits(off, [u2]), atol=1e-6)
    on = live_output(A.build_a("M", deck_slot=True).eval(), seed=17)
    assert not torch.allclose(run_logits(on, [u]), run_logits(on, [u2]), atol=1e-4)


def test_time_cycles_adds_exactly_eight_inputs_and_only_when_on():
    base_in = A.build_a("M").trunk[0].in_features
    assert A.build_a("M", time_cycles=True).trunk[0].in_features == base_in + 2 * len(A.PERIODS)
    assert A.build_a("M", grade_head=True).trunk[0].in_features == base_in
    assert A.build_a("M", grade_head=True).out_grade is not None and A.build_a("M").out_grade is None


def test_switch_param_costs_and_budget():
    sizes = {}
    for size in ("S", "M", "L"):
        sizes[size] = A.n_params(A.build_a(size))
        for sw in ("grade_head", "deck_slot", "time_cycles"):
            kw = {sw: True}
            if sw == "deck_slot" and A.SIZES_A[size][2] == 0:
                continue
            sizes[f"{size}+{sw}"] = A.n_params(A.build_a(size, **kw))
        if A.SIZES_A[size][2] > 0:
            sizes[f"{size}+all"] = A.n_params(A.build_a(size, **ALL_SWITCHES))
    print("\nmodel A param counts:", sizes)
    assert sizes["L+all"] <= 300_000
    assert sizes["M+all"] <= 300_000
    assert sizes["S"] < 60_000
    assert all(v > 0 for v in sizes.values())


def test_train_all_rows_changes_training_only_on_unscored_rows():
    rng = np.random.default_rng(18)
    users = [make_user(rng, 60, unscored_from=30) for _ in range(2)]
    # Perturb only the training target (y) of the unscored, non-first rows. State is driven by post, so the
    # inputs of later rows are untouched; scored rows' targets are untouched too.
    pert = []
    for u in users:
        v = dict(u)
        y2 = u["y"].copy()
        unscored_nonfirst = (~u["scored"]) & (u["pre"][:, E.PRE_COLS.index("is_first")] < 0.5)
        y2[unscored_nonfirst] = 1 - y2[unscored_nonfirst]
        v["y"] = y2
        pert.append(v)

    def fit(users_, flag):
        torch.manual_seed(18)
        m = A.build_a("S")
        losses = T.train(m, users_, epochs=2, lr=0.01, chunk=20, log=lambda s: None, train_all_rows=flag)
        return losses, torch.cat([p.detach().flatten() for p in m.parameters()])

    l_a, p_a = fit(users, False)
    l_b, p_b = fit(pert, False)
    assert l_a == l_b and torch.equal(p_a, p_b)            # scored-only training ignores unscored targets
    l_c, p_c = fit(users, True)
    l_d, p_d = fit(pert, True)
    assert not torch.equal(p_c, p_d)                       # all-rows training sees them


def test_speed_report_model_m_cpu():
    torch.manual_seed(19)
    rng = np.random.default_rng(19)
    m = A.build_a("M", **ALL_SWITCHES).eval()
    u = make_user(rng, 20000, n_cards=500, n_notes=300, n_decks=20)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)                               # the budget is one CPU thread
    try:
        t0 = time.perf_counter()
        p = T.predict_user(m, u)
        dt = time.perf_counter() - t0
        assert np.isfinite(p).all()
        print(f"\nmodel M (all switches) predict, 1 thread: {dt / len(u['y']) * 1e6:.1f} us/review "
              f"over {len(u['y'])} reviews")
        m.train()
        small = make_user(rng, 400, n_cards=50, n_notes=30, n_decks=5)
        t0 = time.perf_counter()
        T.train(m, [small], epochs=1, lr=1e-3, chunk=200, batch_users=1, log=lambda s: None)
        dt = time.perf_counter() - t0
        print(f"model M train, 1 thread: {dt / len(small['y']) * 1e6:.1f} us/review (one epoch, incl. backward)")
    finally:
        torch.set_num_threads(threads)
