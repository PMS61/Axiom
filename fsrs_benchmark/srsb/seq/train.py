"""Shared chunked trainer and evaluator for the cheap sequence models (approaches A and B).

Input: per-user event dicts from seq/events.py (user_events). Every model implements one interface:

  init_state(batch_size, n_cards, n_notes, n_decks, device) -> dict of tensors
  step(state, pre_t, card_t, note_t, deck_t) -> logit_t [B]        prediction, no state change
  update(state, pre_t, post_t, card_t, note_t, deck_t, active) -> state
        state after the answer of review t; rows with active=False are padding and keep their state

Batches pad users to the longest stream in the batch. Time runs in chunks: each chunk is one truncated-BPTT
segment (states are detached between chunks), and the loss is BCE on the loss rows of that chunk. Prediction
runs the same chunks with no gradient, so the chunk size never changes the predictions.

Evaluation: score_users writes one srs-benchmark style jsonl line per user for the user's test rows, with
R.user_metrics, and lists users that have no test rows as skipped.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from fsrs_benchmark.srsb import run_gbdt as R
from fsrs_benchmark.srsb.seq import events as E

P_CLIP = 1e-6
N_PRE = len(E.PRE_COLS)
N_POST = len(E.POST_COLS)


def _pad_batch(users: list[dict], max_events: int | None, device) -> dict:
    """Stack users into [B, T] tensors. Streams longer than max_events keep their first max_events rows."""
    cut = [len(u["y"]) if max_events is None else min(len(u["y"]), max_events) for u in users]
    B, T = len(users), max(max(cut), 1)
    pre = np.zeros((B, T, N_PRE), np.float32)
    post = np.zeros((B, T, N_POST), np.float32)
    card = np.zeros((B, T), np.int64)
    note = np.zeros((B, T), np.int64)
    deck = np.zeros((B, T), np.int64)
    y = np.zeros((B, T), np.float32)
    loss = np.zeros((B, T), bool)
    nonfirst = np.zeros((B, T), bool)
    active = np.zeros((B, T), bool)
    first_col = E.PRE_COLS.index("is_first")
    for b, (u, n) in enumerate(zip(users, cut)):
        pre[b, :n] = u["pre"][:n]
        post[b, :n] = u["post"][:n]
        card[b, :n] = u["card"][:n]
        note[b, :n] = u["note"][:n]
        deck[b, :n] = u["deck"][:n]
        y[b, :n] = u["y"][:n]
        loss[b, :n] = u["loss"][:n]
        nonfirst[b, :n] = u["pre"][:n, first_col] < 0.5
        active[b, :n] = True
    sizes = dict(
        n_cards=max(1, max(int(u["card"][:n].max()) + 1 if n else 1 for u, n in zip(users, cut))),
        n_notes=max(1, max(int(u["note"][:n].max()) + 1 if n else 1 for u, n in zip(users, cut))),
        n_decks=max(1, max(int(u["deck"][:n].max()) + 1 if n else 1 for u, n in zip(users, cut))),
    )
    to = lambda a: torch.as_tensor(a, device=device)
    return dict(pre=to(pre), post=to(post), card=to(card), note=to(note), deck=to(deck), y=to(y),
                loss=to(loss), nonfirst=to(nonfirst), active=to(active), lengths=cut, T=T, B=B, **sizes)


def run_chunk(model, state: dict, batch: dict, t0: int, t1: int, return_aux: bool = False):
    """Run reviews t0..t1-1 of a padded batch. Returns (logits [B, t1-t0], state after t1-1).

    With return_aux=True also returns aux [B, t1-t0]: the model's optional auxiliary loss per row
    (model.aux_loss(state, pre_t, post_t, card_t, note_t, deck_t), computed before the update, so it
    may use the current answer as a target but not as an input). Models without aux_loss get zeros.
    """
    B = batch["B"]
    device = batch["pre"].device
    if t1 <= t0:
        empty = torch.zeros(B, 0, device=device)
        return (empty, state, empty) if return_aux else (empty, state)
    aux_fn = getattr(model, "aux_loss", None) if return_aux else None
    logits, aux = [], []
    for t in range(t0, t1):
        pre_t = batch["pre"][:, t]
        post_t = batch["post"][:, t]
        card_t = batch["card"][:, t]
        note_t = batch["note"][:, t]
        deck_t = batch["deck"][:, t]
        logits.append(model.step(state, pre_t, card_t, note_t, deck_t))
        if return_aux:
            aux.append(aux_fn(state, pre_t, post_t, card_t, note_t, deck_t) if aux_fn is not None
                       else torch.zeros(B, device=device))
        state = model.update(state, pre_t, post_t, card_t, note_t, deck_t, batch["active"][:, t])
    if return_aux:
        return torch.stack(logits, dim=1), state, torch.stack(aux, dim=1)
    return torch.stack(logits, dim=1), state


def _init_state(model, batch: dict, device) -> dict:
    return model.init_state(batch["B"], batch["n_cards"], batch["n_notes"], batch["n_decks"], device)


def _batches(users: list[dict], batch_users: int, max_events: int, rng) -> list[np.ndarray]:
    """Shuffled batches of user indices. Users are sorted by length inside blocks of 8 batches, so a batch
    holds users of similar length (less padding), while the epoch order stays random."""
    order = rng.permutation(len(users))
    block = batch_users * 8
    lengths = np.array([min(len(u["y"]), max_events) for u in users])
    grouped = []
    for i in range(0, len(order), block):
        part = order[i:i + block]
        grouped.append(part[np.argsort(lengths[part], kind="stable")])
    order = np.concatenate(grouped)
    batches = [order[i:i + batch_users] for i in range(0, len(order), batch_users)]
    return [batches[k] for k in rng.permutation(len(batches))]


def train(model, users: list[dict], epochs: int, lr: float, batch_users: int = 32, chunk: int = 2048,
          max_events: int = 32768, seed: int = 0, device="cpu", log=print,
          train_all_rows: bool = False) -> list[float]:
    """Train with AdamW (gradient clip 1.0). Returns the mean loss-row BCE of each epoch (weighted by rows).

    The loss uses the loss rows (scored and not first). With train_all_rows=True it uses every non-first
    row, including unscored ones. The model's optional aux_loss (see run_chunk) is added to the loss on the
    same rows; the returned and logged numbers are the BCE part only."""
    if not users:
        raise ValueError("no users to train on")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    epoch_losses = []
    import time as _time
    t_start = _time.time()
    for ep in range(epochs):
        tot, n_rows = 0.0, 0
        ep_batches = _batches(users, batch_users, max_events, rng)
        for bi, idx in enumerate(ep_batches):
            if bi and bi % 8 == 0:
                log(f"  epoch {ep + 1} batch {bi}/{len(ep_batches)} loss {tot / max(n_rows, 1):.6f} "
                    f"elapsed {(_time.time() - t_start) / 60:.1f} min")
            batch = _pad_batch([users[j] for j in idx], max_events, device)
            state = _init_state(model, batch, device)
            for t0 in range(0, batch["T"], chunk):
                t1 = min(batch["T"], t0 + chunk)
                logits, state, aux = run_chunk(model, state, batch, t0, t1, return_aux=True)
                key = "nonfirst" if train_all_rows else "loss"
                m = batch[key][:, t0:t1]
                cnt = int(m.sum())
                if cnt > 0:
                    y = batch["y"][:, t0:t1][m]
                    l_sum = F.binary_cross_entropy_with_logits(logits[m], y, reduction="sum")
                    total = l_sum + aux[m].sum()
                    opt.zero_grad()
                    (total / cnt).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    tot += float(l_sum.detach())
                    n_rows += cnt
                state = {k: v.detach() for k, v in state.items()}
        mean = tot / n_rows if n_rows else float("nan")
        epoch_losses.append(mean)
        log(f"epoch {ep + 1}/{epochs} loss {mean:.6f} rows {n_rows}")
    model.eval()
    return epoch_losses


@torch.no_grad()
def predict_users(model, evs: list[dict], device="cpu", chunk: int = 4096) -> list[np.ndarray]:
    """p for every row of each stream (full length), computed as one padded batch in chunks."""
    was_training = model.training
    model.to(device)
    model.eval()
    batch = _pad_batch(evs, None, device)
    state = _init_state(model, batch, device)
    out = []
    for t0 in range(0, batch["T"], chunk):
        t1 = min(batch["T"], t0 + chunk)
        logits, state = run_chunk(model, state, batch, t0, t1)
        out.append(torch.sigmoid(logits).double().cpu().numpy())
    p = np.concatenate(out, axis=1) if out else np.zeros((len(evs), 0))
    model.train(was_training)
    if not np.isfinite(p).all():
        raise ValueError("model produced non-finite predictions (NaN or inf logit)")
    return [np.clip(p[b, :n], P_CLIP, 1 - P_CLIP) for b, n in enumerate(batch["lengths"])]


def predict_user(model, ev: dict, device="cpu", chunk: int = 4096) -> np.ndarray:
    """p for every row of one user's stream (see predict_users)."""
    return predict_users(model, [ev], device, chunk)[0]


def score_users(model, uids, data_dir, cache_dir, out, device="cpu", final: bool = False) -> dict:
    """Write one jsonl line per user with srs-benchmark metrics on the user's test rows.
    Users with no test rows are not written and are returned in `skipped`."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temp file in the same directory and rename only when every user is done, so a refused or
    # failing user never leaves a partial result file behind.
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=out.name + ".", suffix=".tmp")
    written, skipped = [], []
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for uid in uids:
                ev = E.user_events(uid, data_dir, cache_dir, final=final)
                m = ev["test"]
                if not m.any():
                    skipped.append(int(uid))
                    continue
                p = predict_user(model, ev, device)[m]
                y = ev["y"][m].astype(np.int64)
                meta = pd.DataFrame({"y": y.astype(np.float64), "elapsed_days": ev["meta_gap"][m],
                                     "i": ev["meta_i"][m], "rmse_bins_lapse": ev["meta_rmse"][m]})
                metrics = R.user_metrics(y, p, meta)
                f.write(json.dumps({"user": int(uid), "size": int(m.sum()), "metrics": metrics}) + "\n")
                written.append(int(uid))
        os.replace(tmp, out)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return dict(written=written, skipped=skipped)


class ConstModel(nn.Module):
    """One learned logit for every review. Baseline and test fixture."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))

    def init_state(self, batch_size, n_cards, n_notes, n_decks, device):
        return {"z": torch.zeros(batch_size, 1, device=device)}

    def step(self, state, pre_t, card_t, note_t, deck_t):
        return self.bias.expand(pre_t.shape[0])

    def update(self, state, pre_t, post_t, card_t, note_t, deck_t, active):
        return state
