"""Small Transformer for the kill test (model C). Plan: docs/superpowers/plans/2026-11-26-transformer-kill-test.md (Task 2).

For review t the model reads the 72 window tokens of seq/windows.py (card 16, note 8, deck 16, user 32) and a query
token for t itself, and outputs one logit: the probability that t is recalled (y = rating >= 2).

Window token j, seen from query t (19 floats, computed per batch from the event tables):
  post[j] (7) + pre[j] (9) + log1p(max(clk[t]-clk[j], 0)/60) + log1p(max(day[t]-day[j], 0)) + (card[j] == card[t])
  plus a learned embedding of its block id (SEGMENT). Padding tokens (-1) are zeros and masked out.
Query token (10 floats): pre[t] (9) + log1p(es[t]/60) when es[t] >= 0 and t is not a first review, else 0.
  plus a learned vector. Only pre-answer information of t is used, so changing post or y of event t or later never
  changes the prediction for t.

Memory: Tables keeps the event fields of every event (window tokens point into them) but window indices only for
the rows the run trains on or scores. Everything is preallocated; users are copied in one at a time.
"""
from __future__ import annotations

import contextlib
import math

import numpy as np
import torch
import torch.nn as nn

from fsrs_benchmark.srsb.seq import events as E
from fsrs_benchmark.srsb.seq import windows as W

P_CLIP = 1e-6
N_PRE = len(E.PRE_COLS)
IS_FIRST = E.PRE_COLS.index("is_first")
N_POST = len(E.POST_COLS)
N_TOK = N_POST + N_PRE + 3   # post, pre, two log gaps, same-card flag
N_Q = N_PRE + 1              # pre, log elapsed seconds
D_MODEL, N_HEAD, FF, N_LAYERS, DROPOUT = 64, 4, 128, 3, 0.1
MAX_PARAMS = 500_000
SEGMENT_T = torch.from_numpy(W.SEGMENT)


def autocast(device: torch.device, enabled: bool):
    """fp16 autocast on CUDA when enabled, otherwise a no-op context."""
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


class ModelC(nn.Module):
    def __init__(self):
        super().__init__()
        d = D_MODEL
        self.tok = nn.Linear(N_TOK, d)
        self.seg = nn.Embedding(4, d)
        self.qin = nn.Linear(N_Q, d)
        self.qvec = nn.Parameter(torch.zeros(d))
        nn.init.normal_(self.qvec, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=N_HEAD, dim_feedforward=FF, dropout=DROPOUT,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=N_LAYERS, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, tok: torch.Tensor, mask: torch.Tensor, qf: torch.Tensor) -> torch.Tensor:
        """tok [B, 72, 19], mask [B, 72] (True = padding), qf [B, 10] -> logit [B]."""
        B = tok.shape[0]
        xt = self.tok(tok) + self.seg(SEGMENT_T.to(tok.device))[None]
        xq = (self.qin(qf) + self.qvec)[:, None]
        x = torch.cat([xq, xt], dim=1)
        kpm = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=tok.device), mask], dim=1)
        h = self.enc(x, src_key_padding_mask=kpm)
        return self.head(h[:, 0]).squeeze(1)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class Tables:
    """Event tables of many users in preallocated arrays, kept on the CPU (torch tensors share memory with the numpy
    arrays). Event fields (pre, post, qlog, clk, day, card, y, loss, test) exist for every event (window tokens point
    into them); window indices (idx) only for the rows passed as `need` to add_user. pos maps a global row to its slot
    in idx (-1 = not stored). Global row = starts[uid] + local row, users in the order they were added.

    The tables never move to the model's device: batch_inputs gathers and computes on the CPU and sends only the
    finished batch (tok, mask, qf, y) to the device."""

    def __init__(self, n_events: int, n_need: int):
        N = int(n_events)
        self.N = N
        self.starts, self.n = {}, {}
        self.pre = np.zeros((N, N_PRE), np.float32)
        self.post = np.zeros((N, N_POST), np.float32)
        self.qlog = np.zeros(N, np.float32)
        self.clk = np.zeros(N, np.float64)
        self.day = np.zeros(N, np.float64)
        self.card = np.zeros(N, np.int32)
        self.y = np.zeros(N, np.int8)
        self.loss = np.zeros(N, bool)
        self.test = np.zeros(N, bool)
        self.pos = np.full(N, -1, np.int32)
        self.idx = np.full((int(n_need), W.N_WIN), -1, np.int32)
        self._k = 0
        arrays = dict(pre=self.pre, post=self.post, qlog=self.qlog, clk=self.clk, day=self.day, card=self.card,
                      y=self.y, pos=self.pos, idx=self.idx)
        self.t = {k: torch.from_numpy(v) for k, v in arrays.items()}      # CPU views, no copies

    def add_user(self, uid: int, w: dict, start: int, need=None) -> None:
        """Copy one user's windows dict (seq/windows.user_windows) into rows [start, start + n)."""
        uid, start = int(uid), int(start)
        n = len(w["y"])
        s = slice(start, start + n)
        self.starts[uid], self.n[uid] = start, n
        self.pre[s] = w["pre"]
        self.post[s] = w["post"]
        es = np.asarray(w["es"], np.float64)
        first = np.asarray(w["pre"])[:, IS_FIRST] > 0.5
        valid = (~first) & (es >= 0)
        self.qlog[s] = np.where(valid, np.log1p(np.where(valid, es, 0.0) / 60.0), 0.0)
        self.clk[s] = w["clk"]
        self.day[s] = w["day"]
        self.card[s] = w["card"]
        self.y[s] = w["y"]
        self.loss[s] = w["loss"]
        self.test[s] = w["test"]
        need = np.arange(n) if need is None else np.asarray(need, np.int64)
        k = len(need)
        if self._k + k > len(self.idx):
            raise ValueError("more window rows than the table was sized for")
        ix = np.asarray(w["idx"])[need].astype(np.int64)
        self.idx[self._k:self._k + k] = np.where(ix >= 0, ix + start, -1)
        self.pos[start + need] = np.arange(self._k, self._k + k, dtype=np.int32)
        self._k += k

    def check_stored(self, rows: np.ndarray) -> None:
        rows = np.asarray(rows, np.int64)
        if len(rows) and (self.pos[rows] < 0).any():
            raise ValueError("some rows have no stored window indices (not in need)")


def batch_inputs(T: Tables, q: torch.Tensor, device=None):
    """Window tokens [B, 72, 19], padding mask [B, 72], query features [B, 10] and targets [B] for global rows q (a CPU
    long tensor). Gathering and arithmetic run on the CPU in float32 (float64 only for the clock and day differences);
    with a device given, only these four finished tensors are copied there."""
    d = T.t
    w = d["idx"][d["pos"][q].long()].long()          # [B, 72] global rows, -1 = padding
    mask = w < 0
    wj = w.clamp(min=0)
    dclk = (d["clk"][q][:, None] - d["clk"][wj]).clamp(min=0.0)
    dday = (d["day"][q][:, None] - d["day"][wj]).clamp(min=0.0)
    same = (d["card"][wj] == d["card"][q][:, None]).float()
    tok = torch.cat([d["post"][wj], d["pre"][wj], torch.log1p(dclk / 60.0).float()[..., None],
                     torch.log1p(dday).float()[..., None], same[..., None]], dim=-1)
    tok = tok.masked_fill(mask[..., None], 0.0)
    qf = torch.cat([d["pre"][q], d["qlog"][q][:, None]], dim=1)
    y = d["y"][q].float()
    if device is not None:
        tok, mask, qf, y = (x.to(device, non_blocking=True) for x in (tok, mask, qf, y))
    return tok, mask, qf, y


def predict_rows(model: ModelC, T: Tables, rows: np.ndarray, batch: int = 4096, amp: bool = False) -> np.ndarray:
    """Probabilities (clipped like the other models) for global rows, in the given order."""
    rows = np.asarray(rows, np.int64)
    T.check_stored(rows)
    device = next(model.parameters()).device
    model.eval()
    out = np.empty(len(rows), np.float64)
    with torch.no_grad(), autocast(device, amp):
        for s in range(0, len(rows), batch):
            q = torch.from_numpy(rows[s:s + batch])
            tok, mask, qf, _ = batch_inputs(T, q, device)
            logit = model(tok, mask, qf).float()
            out[s:s + batch] = torch.sigmoid(logit).double().cpu().numpy()
    return np.clip(out, P_CLIP, 1 - P_CLIP)


def mean_bce(model: ModelC, T: Tables, rows: np.ndarray, batch: int = 4096, amp: bool = False) -> float:
    """Mean binary cross-entropy (logit form, no clipping) over global rows. The sum stays on the device."""
    rows = np.asarray(rows, np.int64)
    T.check_stored(rows)
    device = next(model.parameters()).device
    model.eval()
    tot = torch.zeros((), device=device, dtype=torch.float64)
    with torch.no_grad(), autocast(device, amp):
        for s in range(0, len(rows), batch):
            q = torch.from_numpy(rows[s:s + batch])
            tok, mask, qf, y = batch_inputs(T, q, device)
            logit = model(tok, mask, qf).float()
            tot += nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="sum").double()
    return float(tot) / max(len(rows), 1)


def new_model(seed: int) -> ModelC:
    torch.manual_seed(seed)
    m = ModelC()
    if n_params(m) >= MAX_PARAMS:
        raise RuntimeError(f"model C has {n_params(m)} parameters, limit is {MAX_PARAMS}")
    return m
