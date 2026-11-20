"""Approach B: a learned FSRS-like memory model, read from the raw review stream.

Card state per card: (log S, D). A first review has no card state: it is predicted from the learner state alone,
and it sets the card's (log S, D) from a learned 4-entry table by its first grade. After each later review of
the card, an MLP maps [log S, D, grade one-hot, log card gap, R at review, learner state] to (dlog S, dD).

Recall (forgetting curve, FSRS form), with t = card gap in days:
  R = (1 + factor * t / S) ** (-decay),  decay = softplus(w) (>= 0.01),  factor = 0.9 ** (-1 / decay) - 1
so R = 0.9 exactly at t = S. The logit of R is added to a linear term of the learner state and pre_t.
Numerics: log R is capped at -1e-4 (so R(0) = 0.9999 at most), which keeps logit(R) finite at t = 0.
D (difficulty) does not enter the recall formula. It acts only through the card update MLP, which
changes log S and D after each review.

Learner state: GRUCell over [y - p, grade one-hot, same_day], updated on every review (p is the prediction
of that review, detached, so it is a fixed input to the learner).

Optional grade head (grade_head=True): an auxiliary loss on WHICH grade a recalled review got. p(Again) stays
1 - sigmoid(logit); given recall, Hard / Good / Easy get a softmax from a linear head on [learner state, pre_t,
logit]. aux_loss = GRADE_W * cross-entropy of the grade on recalled rows (0 on Again rows), so the recall
prediction is unchanged in form and the extra signal only shapes the card and learner states.

Interface: see seq/train.py (init_state, step, update, aux_loss).
State: "c" [B, n_cards, 2] = (log S, D); "l" [B, learner_dim].
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from fsrs_benchmark.srsb.seq import events as E

N_PRE = len(E.PRE_COLS)
N_GRADES = 4
LOG_S_MIN = math.log(0.01)
LOG_S_MAX = math.log(36500.0)
D_CLAMP = 5.0
LOG09 = math.log(0.9)
LOGR_MAX = -1e-4          # keeps logit(R) finite when t = 0
GRADE_W = 0.5             # weight of the grade auxiliary loss (same as model A)

# (learner_dim, hidden). Parameter counts: S 2,053 | M 10,007 | L 37,601 (budget 40,000).
SIZES_B = {"S": (16, 32), "M": (38, 96), "L": (80, 180)}


def _gather(mem: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return mem[torch.arange(mem.shape[0], device=mem.device), idx]


class MemoryModel(nn.Module):
    def __init__(self, learner_dim: int, hidden: int, grade_head: bool = False):
        super().__init__()
        self.learner_dim = learner_dim
        self.grade_head = grade_head
        self.grade_lin = nn.Linear(learner_dim + N_PRE + 1, N_GRADES - 1) if grade_head else None
        self.learner_gru = nn.GRUCell(2 + N_GRADES, learner_dim)            # [y - p, grade, same_day]
        self.card_mlp = nn.Sequential(nn.Linear(2 + N_GRADES + 2 + learner_dim, hidden), nn.Tanh(),
                                      nn.Linear(hidden, 2))
        self.pred = nn.Linear(learner_dim + N_PRE, 1)
        self.init_log_s = nn.Parameter(torch.tensor([math.log(0.4), math.log(1.2), math.log(3.0), math.log(10.0)]))
        self.init_d = nn.Parameter(torch.zeros(N_GRADES))
        self.decay_raw = nn.Parameter(torch.tensor(-1.5))                    # softplus(-1.5) ~ 0.2
        with torch.no_grad():
            nn.init.zeros_(self.pred.weight)
            nn.init.zeros_(self.pred.bias)
            nn.init.zeros_(self.card_mlp[2].weight)
            nn.init.zeros_(self.card_mlp[2].bias)                              # card updates start at 0

    # ----- forgetting curve -----

    def decay(self) -> torch.Tensor:
        return F.softplus(self.decay_raw).clamp(min=0.01)

    def log_recall(self, log_s: torch.Tensor, t_days: torch.Tensor) -> torch.Tensor:
        """log R(t) for stability exp(log_s) and elapsed days t >= 0; <= LOGR_MAX so the logit is finite."""
        d = self.decay()
        factor = torch.exp(-LOG09 / d) - 1.0
        s = torch.exp(log_s)
        return torch.clamp(-d * torch.log1p(factor * t_days / s), max=LOGR_MAX)

    def recall(self, log_s, t_days):
        return torch.exp(self.log_recall(torch.as_tensor(log_s, dtype=torch.float32),
                                         torch.as_tensor(t_days, dtype=torch.float32)))

    # ----- interface -----

    def init_state(self, batch_size, n_cards, n_notes, n_decks, device):
        return {"c": torch.zeros(batch_size, n_cards, 2, device=device),
                "l": torch.zeros(batch_size, self.learner_dim, device=device)}

    def _logit(self, state, pre_t, card_t):
        is_first = pre_t[:, E.PRE_COLS.index("is_first")] > 0.5
        c = _gather(state["c"], card_t)
        t_days = torch.expm1(pre_t[:, 0]).clamp(min=0.0)
        logit_r = self.log_recall(c[:, 0], t_days)
        logit_r = logit_r - torch.log(-torch.expm1(logit_r))
        lin = self.pred(torch.cat([state["l"], pre_t], dim=1)).squeeze(1)
        return torch.where(is_first, lin, logit_r + lin)

    def step(self, state, pre_t, card_t, note_t, deck_t):
        return self._logit(state, pre_t, card_t)

    def aux_loss(self, state, pre_t, post_t, card_t, note_t, deck_t) -> torch.Tensor:
        """Per-row [B]: GRADE_W * cross-entropy of Hard/Good/Easy given recall (0 on Again rows or when off).
        Uses the state before the answer; post_t gives only the target grade."""
        B = pre_t.shape[0]
        if not self.grade_head:
            return torch.zeros(B, device=pre_t.device)
        logit = self._logit(state, pre_t, card_t)
        z = self.grade_lin(torch.cat([state["l"], pre_t, logit[:, None]], dim=1))
        grade = post_t[:, :N_GRADES].argmax(dim=1)                 # 0 = Again
        ce = F.cross_entropy(z, (grade - 1).clamp(min=0), reduction="none")
        return GRADE_W * torch.where(grade > 0, ce, torch.zeros_like(ce))

    def update(self, state, pre_t, post_t, card_t, note_t, deck_t, active):
        B = pre_t.shape[0]
        ar = torch.arange(B, device=pre_t.device)
        grade = post_t[:, :N_GRADES].argmax(dim=1)
        grade_oh = F.one_hot(grade, N_GRADES).to(pre_t.dtype)
        is_first = pre_t[:, E.PRE_COLS.index("is_first")] > 0.5
        same_day = pre_t[:, E.PRE_COLS.index("same_day")]
        y = post_t[:, E.POST_COLS.index("y")]
        act = active[:, None]

        # Learner: the prediction of this review (detached) and the answer.
        with torch.no_grad():
            p = torch.sigmoid(self._logit(state, pre_t, card_t))
        l_in = torch.stack([y - p, same_day], dim=1)
        l_new = self.learner_gru(torch.cat([l_in, grade_oh], dim=1), state["l"])
        state["l"] = torch.where(act, l_new, state["l"])

        # Card: first review -> table by grade; later reviews -> MLP update.
        c_old = _gather(state["c"], card_t)
        t_days = torch.expm1(pre_t[:, 0]).clamp(min=0.0)
        r_now = torch.exp(self.log_recall(c_old[:, 0], t_days)).detach()
        mlp_in = torch.cat([c_old, grade_oh, pre_t[:, :1], r_now[:, None], state["l"]], dim=1)
        c_mlp = c_old + self.card_mlp(mlp_in)
        c_table = torch.stack([self.init_log_s[grade], self.init_d[grade]], dim=1)
        c_new = torch.where(is_first[:, None], c_table, c_mlp)
        c_new = torch.stack([c_new[:, 0].clamp(LOG_S_MIN, LOG_S_MAX), c_new[:, 1].clamp(-D_CLAMP, D_CLAMP)], dim=1)
        c_keep = torch.where(act, c_new, c_old)
        state["c"][ar, card_t] = c_keep
        return state


def build_b(size: str, grade_head: bool = False) -> MemoryModel:
    if size not in SIZES_B:
        raise ValueError(f"unknown size {size!r}; use one of {sorted(SIZES_B)}")
    return MemoryModel(*SIZES_B[size], grade_head=grade_head)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
