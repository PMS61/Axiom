"""Event windows for the small-transformer kill test (model C). Plan: docs/superpowers/plans/2026-11-26-transformer-kill-test.md (Task 1).

For every event i of a user's stream (seq/events.py order, which is review_th order) the windows list earlier events
j < i, most recent first, -1 = padding:

  card : same card as i, last 16
  note : other cards (card != card[i]) of i's note, last 8
  deck : other cards of i's deck, last 16
  user : any card, last 32

Concatenated in that order: idx [n, 72] int32, with SEGMENT[72] giving the block id 0..3 of every column.

Past-only: every idx[i, m] is < i. The windows use only card/note/deck ids and the order of the stream.

Implementation: instead of ring buffers, each window walks a chain of earlier events with the same code
(prev_same[i] = previous event with the same code). The walk stops after k matches, so the result is exact
(a ring buffer of size k could miss the other card when the same card fills it). A walk only skips events of
i's own card, and a card has at most max_card_reviews events, so each row costs a bounded number of steps.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from fsrs_benchmark.srsb import features_x as X
from fsrs_benchmark.srsb import run_gbdt as R
from fsrs_benchmark.srsb.seq import events as E

K_CARD, K_NOTE, K_DECK, K_USER = 16, 8, 16, 32
N_WIN = K_CARD + K_NOTE + K_DECK + K_USER              # 72
SEGMENT = np.array([0] * K_CARD + [1] * K_NOTE + [2] * K_DECK + [3] * K_USER, dtype=np.int64)

MODE_ANY, MODE_SAME, MODE_OTHER = 0, 1, 2              # which earlier events a window accepts


@njit(cache=True)
def _clock_loop(prev, es, day, card_first, out):
    """Seconds clock: out[i] = max(out[i-1], day[i] * 86400), and for a non-first review also at least
    out[prev[i]] + es[i] (the card's previous review time plus the elapsed seconds)."""
    for i in range(prev.shape[0]):
        base = out[i - 1] if i > 0 else 0.0
        t = max(base, day[i] * 86400.0)
        if not card_first[i] and es[i] >= 0:
            t = max(t, out[prev[i]] + es[i])
        out[i] = t


@njit(cache=True)
def _window_loop(prev_same, card, mode, k, out):
    """out[i, m] = m-th most recent earlier event j on i's chain (prev_same) that the mode accepts:
    MODE_ANY any card, MODE_SAME card[j] == card[i], MODE_OTHER card[j] != card[i]. -1 when there are fewer.
    prev_same[i] = previous event with the same code as i (-1 none, and -1 for code < 0)."""
    for i in range(prev_same.shape[0]):
        for m in range(k):
            out[i, m] = -1
        j = prev_same[i]
        found = 0
        while j >= 0 and found < k:
            same = card[j] == card[i]
            if mode == 0 or (mode == 1 and same) or (mode == 2 and not same):
                out[i, found] = j
                found += 1
            j = prev_same[j]


def prev_same(code) -> np.ndarray:
    """prev[i] = the largest j < i with code[j] == code[i] and code >= 0, else -1."""
    code = np.asarray(code, np.int64).reshape(-1)
    prev = np.full(code.shape[0], -1, np.int64)
    order = np.argsort(code, kind="stable")              # equal codes keep their index order
    sc = code[order]
    same = (sc[1:] == sc[:-1]) & (sc[1:] >= 0)
    prev[order[1:][same]] = order[:-1][same]
    return prev


def window_arrays(card, note, deck, first, es, day) -> dict:
    """Windows and clock for one stream. card/note/deck: int64 codes per event (note or deck < 0 = no window);
    first: bool, is_first per event; es: elapsed_seconds (-1 unknown); day: day_offset.
    Returns dict(idx [n, 72] int32, clk [n] float64)."""
    card = np.asarray(card, np.int64).reshape(-1)
    n = card.shape[0]
    first = np.asarray(first, bool)
    p_card = prev_same(card)
    if np.any(~first & (p_card < 0)):
        raise ValueError("a non-first row has no earlier event of the same card")
    clk = np.empty(n, np.float64)
    _clock_loop(np.maximum(p_card, 0), np.asarray(es, np.float64), np.asarray(day, np.float64),
                np.asarray(first, bool), clk)
    blocks = []
    for code, mode, k in ((card, MODE_SAME, K_CARD), (np.asarray(note, np.int64), MODE_OTHER, K_NOTE),
                          (np.asarray(deck, np.int64), MODE_OTHER, K_DECK),
                          (np.zeros(n, np.int64), MODE_ANY, K_USER)):
        out = np.empty((n, k), np.int64)
        _window_loop(prev_same(code), card, mode, k, out)
        blocks.append(out)
    idx = np.concatenate(blocks, axis=1).astype(np.int32)
    return dict(idx=idx, clk=clk)


def _side_codes(cards, card_raw: np.ndarray, key: str) -> np.ndarray:
    """Per-row code of a card's note (or deck) from the cards table: dense 0.. for a known id, -1 when the
    card is not in the table or its id is NaN. Unknown rows get no window and are in nobody's window."""
    n = len(card_raw)
    if cards is None or key not in cards.columns:
        return np.full(n, -1, np.int64)
    side = cards.drop_duplicates("card_id").set_index("card_id")[key]
    val = side.reindex(card_raw).to_numpy(float)
    known = ~np.isnan(val)
    codes = np.full(n, -1, np.int64)
    codes[known] = pd.factorize(val[known])[0]
    return codes


def user_windows(uid: int, data_dir, seq_cache) -> dict:
    """Event arrays of events.user_events (guarded, cached in seq_cache) plus idx, clk, day, es.
    Note and deck codes come from the cards table; rows whose card is missing from it get -1 (no window)."""
    data_dir = Path(data_dir)
    ev = E.user_events(uid, data_dir, seq_cache)
    raw = pd.read_parquet(data_dir / "revlogs" / f"user_id={uid}")
    st = R.review_stream(raw, X.MAX_CARD_REVIEWS)
    if not np.array_equal(st.index.to_numpy(np.int64), np.asarray(ev["review_th"], np.int64)):
        raise RuntimeError(f"user {uid}: review stream does not match the event cache")
    n = len(st)
    cards = E._read_opt(data_dir / "cards" / f"user_id={uid}", "card_id")
    note = _side_codes(cards, st["card_id"].to_numpy(np.int64), "note_id")
    deck = _side_codes(cards, st["card_id"].to_numpy(np.int64), "deck_id")
    day = st["day_offset"].to_numpy(np.float64)
    es = st["elapsed_seconds"].to_numpy(np.float64)
    w = window_arrays(ev["card"], note, deck, st["is_first"].to_numpy(bool), es, day)
    # note/deck in the result are the window codes (-1 = unknown), not the dense ev categories
    return {**ev, "note": note, "deck": deck, "idx": w["idx"], "clk": w["clk"], "day": day, "es": es}
