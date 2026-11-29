"""Approach A: a user GRU plus per-card (and optional per-note, per-deck) memory, read from the raw review stream.

Interface: see seq/train.py (init_state, step, update, plus the optional aux_loss hook).

State (per user in the batch):
  h  [B, user_dim]              user GRU, updated on every review
  c  [B, n_cards, card_dim]     card memory, updated only for the reviewed card
  s  [B, n_notes, shared_dim]   note memory (only if shared_dim > 0), updated for the reviewed note
  d  [B, n_decks, shared_dim]   deck memory (only if deck_slot), updated for the reviewed deck

Prediction for review t uses only the state before the answer and the pre-answer features of row t.
The RWKV-inspired switches are constructor flags, all off by default:
  grade_head  a 4-way grade head on the same inputs, trained with cross-entropy (weight GRADE_W) via aux_loss
  deck_slot   a deck memory slot (needs shared_dim > 0)
  time_cycles sin/cos of the card gap in days over periods 1, 7, 30, 365 (prediction head only)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from fsrs_benchmark.srsb.seq import events as E

N_PRE = len(E.PRE_COLS)
N_POST = len(E.POST_COLS)
N_GRADES = 4
GRADE_W = 0.5
PERIODS = (1.0, 7.0, 30.0, 365.0)
LOGIT_PRIOR = math.log(0.9 / 0.1)

SIZES_A = {"S": (64, 16, 0, 64), "M": (128, 32, 16, 96), "L": (192, 48, 16, 128)}


def _gather(mem: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """mem [B, N, d], idx [B] -> [B, d] (advanced indexing, so a copy)."""
    return mem[torch.arange(mem.shape[0], device=mem.device), idx]


def _scatter(mem: torch.Tensor, idx: torch.Tensor, new: torch.Tensor, active: torch.Tensor, old: torch.Tensor):
    """Write new rows into mem[b, idx[b]] where active[b]; inactive rows keep old. In place."""
    ar = torch.arange(mem.shape[0], device=mem.device)
    mem[ar, idx] = torch.where(active[:, None], new, old)


class StreamModel(nn.Module):
    def __init__(self, user_dim: int, card_dim: int, shared_dim: int = 0, mlp_dim: int = 64,
                 grade_head: bool = False, deck_slot: bool = False, time_cycles: bool = False):
        super().__init__()
        if deck_slot and shared_dim <= 0:
            raise ValueError("deck_slot needs shared_dim > 0 (the deck slot is shared_dim wide)")
        self.user_dim, self.card_dim, self.shared_dim = user_dim, card_dim, shared_dim
        self.grade_head, self.deck_slot, self.time_cycles = grade_head, deck_slot, time_cycles
        ev_dim = N_PRE + N_POST
        self.user_gru = nn.GRUCell(ev_dim + card_dim, user_dim)
        self.card_gru = nn.GRUCell(ev_dim + user_dim, card_dim)
        self.note_gru = nn.GRUCell(ev_dim + user_dim, shared_dim) if shared_dim > 0 else None
        self.deck_gru = nn.GRUCell(ev_dim + user_dim, shared_dim) if deck_slot else None
        head_in = user_dim + card_dim + (shared_dim if shared_dim > 0 else 0) \
            + (shared_dim if deck_slot else 0) + N_PRE + (2 * len(PERIODS) if time_cycles else 0)
        self.trunk = nn.Sequential(nn.Linear(head_in, mlp_dim), nn.GELU())
        self.out_bin = nn.Linear(mlp_dim, 1)
        self.out_grade = nn.Linear(mlp_dim, N_GRADES) if grade_head else None
        # Start at the base rate: zero output weights, bias = log(0.9 / 0.1).
        nn.init.zeros_(self.out_bin.weight)
        nn.init.constant_(self.out_bin.bias, LOGIT_PRIOR)

    # ----- interface -----

    def init_state(self, batch_size, n_cards, n_notes, n_decks, device):
        st = {"h": torch.zeros(batch_size, self.user_dim, device=device),
              "c": torch.zeros(batch_size, n_cards, self.card_dim, device=device)}
        if self.shared_dim > 0:
            st["s"] = torch.zeros(batch_size, n_notes, self.shared_dim, device=device)
        if self.deck_slot:
            st["d"] = torch.zeros(batch_size, n_decks, self.shared_dim, device=device)
        return st

    def _cycles(self, pre_t: torch.Tensor) -> torch.Tensor:
        gap_days = torch.expm1(pre_t[:, 0]).clamp(min=0.0)
        feats = []
        for period in PERIODS:
            ang = 2 * math.pi * gap_days / period
            feats += [torch.sin(ang), torch.cos(ang)]
        return torch.stack(feats, dim=1)

    def _features(self, state, pre_t, card_t, note_t, deck_t) -> torch.Tensor:
        parts = [state["h"], _gather(state["c"], card_t)]
        if self.shared_dim > 0:
            parts.append(_gather(state["s"], note_t))
        if self.deck_slot:
            parts.append(_gather(state["d"], deck_t))
        parts.append(pre_t)
        if self.time_cycles:
            parts.append(self._cycles(pre_t))
        return torch.cat(parts, dim=1)

    def step(self, state, pre_t, card_t, note_t, deck_t):
        x = self.trunk(self._features(state, pre_t, card_t, note_t, deck_t))
        return self.out_bin(x).squeeze(1)

    def aux_loss(self, state, pre_t, post_t, card_t, note_t, deck_t) -> torch.Tensor:
        """Per-row grade cross-entropy [B] (weighted by GRADE_W); zeros when grade_head is off.
        Uses the state before the answer; post_t supplies only the target grade (argmax of r1..r4)."""
        B = pre_t.shape[0]
        if not self.grade_head:
            return torch.zeros(B, device=pre_t.device)
        x = self.trunk(self._features(state, pre_t, card_t, note_t, deck_t))
        target = post_t[:, :N_GRADES].argmax(dim=1)
        return GRADE_W * F.cross_entropy(self.out_grade(x), target, reduction="none")

    def update(self, state, pre_t, post_t, card_t, note_t, deck_t, active):
        ar_card = card_t
        x = torch.cat([pre_t, post_t], dim=1)
        h_old = state["h"]
        c_old = _gather(state["c"], ar_card)
        act = active[:, None]
        h_new = self.user_gru(torch.cat([x, c_old], dim=1), h_old)
        c_new = self.card_gru(torch.cat([x, h_old], dim=1), c_old)
        state["h"] = torch.where(act, h_new, h_old)
        _scatter(state["c"], card_t, c_new, active, c_old)
        if self.shared_dim > 0:
            s_old = _gather(state["s"], note_t)
            s_new = self.note_gru(torch.cat([x, h_old], dim=1), s_old)
            _scatter(state["s"], note_t, s_new, active, s_old)
        if self.deck_slot:
            d_old = _gather(state["d"], deck_t)
            d_new = self.deck_gru(torch.cat([x, h_old], dim=1), d_old)
            _scatter(state["d"], deck_t, d_new, active, d_old)
        return state


def build_a(size: str, **switches) -> StreamModel:
    """StreamModel for size S, M or L (see SIZES_A). Keyword switches pass through to StreamModel."""
    if size not in SIZES_A:
        raise ValueError(f"unknown size {size!r}; use one of {sorted(SIZES_A)}")
    user_dim, card_dim, shared_dim, mlp_dim = SIZES_A[size]
    return StreamModel(user_dim, card_dim, shared_dim, mlp_dim, **switches)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
