"""Feature groups for the feature-engineering push (plan 2026-11-20-feature-engineering.md, Phase 1).

A feature group is a function group(stream, cards, decks) -> DataFrame indexed like `stream` (review_th),
with the columns listed in GROUP_COLUMNS[name] (float64, NaN allowed). `stream` is the frame that
run_gbdt.review_stream() builds (rows in time order, columns card_id, rating, elapsed_days, day_offset,
state, duration, elapsed_seconds, y, is_first, dt_days). cards / decks are the optional side tables
(may be None, then the features that need them are NaN).

Past-only rule: the features of row t use only rows strictly before t, plus what is shown before the answer
of t: card_id, day_offset, elapsed_days, elapsed_seconds, state and the card's note/deck/preset ids. They
never use the rating, y or duration of row t or later rows. assert_past_only() checks this for any group.

user_group_table() turns a group into the table aligned with the base GBDT feature cache (the scored rows of
the seq event cache, in stream order) and caches it per group, keyed by that group's code hash.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from fsrs_benchmark.srsb import run_gbdt as R

MAX_CARD_REVIEWS = 128          # = cfg.max_seq_len * 2, as everywhere else
DATA_DIR = Path("data/anki10k")
CACHE_DIR = Path("data/anki10k/fx_cache")


# ---- group "ratios": gap of the current review relative to the card's earlier gaps --------------------
#
# Notation: for row t of card c, el = elapsed_days of t (days since c's previous review; NaN on a first
# review), prev = c's previous row, and "earlier" means c's rows strictly before t.
#   el_over_gap1            = el / max(el of prev, 1)                  NaN if prev is a first review
#   el_over_maxgap          = el / max(max el of earlier reviews, 1)   NaN if no earlier non-first review
#   el_over_last_success_gap= el / max(el of the most recent earlier successful review, 1)
#                             (success = rating >= 2; NaN if none, or if that review is a first review)
#   gap_ratio12             = el(prev) / max(el of the review before prev, 1)   NaN if either is a first review
RATIO_COLS = ["el_over_gap1", "el_over_maxgap", "el_over_last_success_gap", "gap_ratio12"]


def _ratios(stream: pd.DataFrame, cards=None, decks=None) -> pd.DataFrame:
    """The "ratios" group (formulas in the block above)."""
    card = stream["card_id"]
    first = stream["is_first"].to_numpy(bool)
    el = stream["elapsed_days"].astype(float).where(~first)     # NaN on a card's first review
    success = stream["y"].to_numpy(np.int64) == 1
    g = el.groupby(card)

    prev = g.shift(1)
    prev2 = g.shift(2)
    gap1 = el / prev.clip(lower=1)
    max_before = g.cummax().groupby(card).shift(1)               # max over earlier rows (skipna)
    maxgap = el / max_before.clip(lower=1)

    # el of each successful review, -2 marks a successful first review (no gap, so it cannot be used)
    succ = el.fillna(-2.0).where(success)
    last_succ = succ.groupby(card).ffill().groupby(card).shift(1)  # most recent successful row before t
    last_succ = last_succ.where(last_succ != -2.0)
    lsg = el / last_succ.clip(lower=1)

    gap12 = prev / prev2.clip(lower=1)
    out = pd.DataFrame({"el_over_gap1": gap1, "el_over_maxgap": maxgap,
                        "el_over_last_success_gap": lsg, "gap_ratio12": gap12}, index=stream.index)
    return out[RATIO_COLS].astype(np.float64)


# ---- group "carddepth": the card's own history of successes and failures ----------------------------
#
# For row t of card c, "earlier" = c's rows strictly before t, prev = c's last earlier row. Success = rating >= 2,
# failure = rating 1 (first reviews count too). Every feature is NaN when c has no earlier row (t is its first).
#   streak              = consecutive successes of c ending at prev (0 if prev failed)
#   since_lapse_reviews = number of c's earlier reviews after its last failure (0 if prev failed);
#                         NaN if c has no failure before t
#   since_lapse_days    = day_offset(t) - day_offset of c's last failure; NaN if no failure before t
#   lapses_last5        = failures among the last min(5, #earlier) earlier reviews of c
#   hard_last5          = rating-2 count among those reviews; easy_last5 = rating-4 count
#   max_success_gap     = max elapsed_days over c's earlier successful non-first reviews; NaN if none
#   card_dur_trend      = mean duration of c's last min(2, #earlier) earlier reviews / mean duration of all of
#                         c's earlier reviews (NaN if that mean is 0)
CARD_COLS = ["streak", "since_lapse_reviews", "since_lapse_days", "lapses_last5", "hard_last5", "easy_last5",
             "max_success_gap", "card_dur_trend"]


def _carddepth_loop(code, rating, day, dur, el, n_cards, out):
    """Sequential pass over the stream in order (numba). code: card index 0..n_cards-1 per row; rating, day,
    dur, el per row (el NaN on a card's first review). Fills out [n, 8] in place. Each row reads the card state
    before it is updated with that row, so features of row t use only earlier rows."""
    n = code.shape[0]
    cnt = np.zeros(n_cards, np.int64)               # earlier reviews of each card
    run = np.zeros(n_cards, np.int64)               # consecutive successes ending at the card's last review
    last_idx = np.full(n_cards, -1, np.int64)       # row index of each card's last review
    prev_idx = np.full(n, -1, np.int64)             # row index of the same card's review before row i
    last_fail_ord = np.full(n_cards, -1, np.int64)  # 0-based review ordinal of the card's last failure
    last_fail_day = np.zeros(n_cards, np.float64)
    max_sg = np.full(n_cards, -1.0)                 # max el over successful reviews; -1 = none yet
    sum_dur = np.zeros(n_cards, np.float64)
    for i in range(n):
        c = code[i]
        k = cnt[c]
        if k == 0:
            for j in range(8):
                out[i, j] = np.nan
        else:
            out[i, 0] = run[c]
            if last_fail_ord[c] < 0:
                out[i, 1] = np.nan
                out[i, 2] = np.nan
            else:
                out[i, 1] = k - 1 - last_fail_ord[c]
                out[i, 2] = day[i] - last_fail_day[c]
            m = min(5, k)
            lapses = 0
            hard = 0
            easy = 0
            j = last_idx[c]
            for s in range(m):
                r = rating[j]
                if r == 1:
                    lapses += 1
                elif r == 2:
                    hard += 1
                elif r == 4:
                    easy += 1
                j = prev_idx[j]
            out[i, 3] = lapses
            out[i, 4] = hard
            out[i, 5] = easy
            out[i, 6] = max_sg[c] if max_sg[c] >= 0 else np.nan
            m2 = min(2, k)
            last2 = 0.0
            j = last_idx[c]
            for s in range(m2):
                last2 += dur[j]
                j = prev_idx[j]
            last2 /= m2
            allmean = sum_dur[c] / k
            out[i, 7] = last2 / allmean if allmean > 0 else np.nan
        # update the card's state with row i (after its features are written)
        prev_idx[i] = last_idx[c]
        last_idx[c] = i
        if rating[i] >= 2:
            run[c] += 1
            if el[i] == el[i] and el[i] > max_sg[c]:          # el is NaN on a first review
                max_sg[c] = el[i]
        else:
            run[c] = 0
            last_fail_ord[c] = k
            last_fail_day[c] = day[i]
        sum_dur[c] += dur[i]
        cnt[c] = k + 1


_carddepth_kernel = njit(cache=True)(_carddepth_loop)


def _carddepth(stream: pd.DataFrame, cards=None, decks=None) -> pd.DataFrame:
    """The "carddepth" group (formulas in the block above)."""
    code = pd.factorize(stream["card_id"])[0].astype(np.int64)
    first = stream["is_first"].to_numpy(bool)
    el = stream["elapsed_days"].astype(float).where(~first).to_numpy(np.float64)
    n_cards = int(code.max()) + 1 if len(code) else 0
    out = np.full((len(stream), len(CARD_COLS)), np.nan)
    _carddepth_kernel(code, stream["rating"].to_numpy(np.int64), stream["day_offset"].to_numpy(np.float64),
                      stream["duration"].to_numpy(np.float64), el, n_cards, out)
    return pd.DataFrame(out, index=stream.index, columns=CARD_COLS)


# ---- group "tod": time of day of the review, from elapsed_seconds (RWKV style) ---------------------
#
# es = elapsed_seconds of row t (known before the answer of t), el = elapsed_days of row t. valid = a non-first
# review with es >= 0. Angles are 2*pi*(x mod 86400)/86400.
#   tod_shift_sin/cos = sin/cos of the angle of es (time of day of t relative to the previous review)
#   tod_cum_sin/cos   = sin/cos of the angle of cum, where cum = sum of the valid es of the card's rows up to and
#                       including t (invalid es count as 0): time of day relative to the card's first review
#   es_minus_days     = es/86400 - el (fractional-day part, signed)
# All five are NaN on a card's first review and when es < 0 on row t.
TOD_COLS = ["tod_shift_sin", "tod_shift_cos", "tod_cum_sin", "tod_cum_cos", "es_minus_days"]


def _tod(stream: pd.DataFrame, cards=None, decks=None) -> pd.DataFrame:
    """The "tod" group (formulas in the block above)."""
    first = stream["is_first"].to_numpy(bool)
    es = stream["elapsed_seconds"].astype(float).to_numpy()
    el = stream["elapsed_days"].astype(float).to_numpy()
    valid = ~first & (es >= 0)
    es_v = np.where(valid, es, np.nan)
    cum = pd.Series(np.where(valid, es, 0.0), index=stream.index).groupby(stream["card_id"].to_numpy()).cumsum()
    cum = np.where(valid, cum.to_numpy(np.float64), np.nan)
    a_shift = 2 * np.pi * np.mod(es_v, 86400.0) / 86400.0
    a_cum = 2 * np.pi * np.mod(cum, 86400.0) / 86400.0
    out = pd.DataFrame({"tod_shift_sin": np.sin(a_shift), "tod_shift_cos": np.cos(a_shift),
                        "tod_cum_sin": np.sin(a_cum), "tod_cum_cos": np.cos(a_cum),
                        "es_minus_days": es_v / 86400.0 - np.where(valid, el, np.nan)}, index=stream.index)
    return out[TOD_COLS].astype(np.float64)


# ---- group "interference": other cards' first reviews and reviews between a card's reviews ---------
#
# Positions are stream positions (time order). prev = the card's previous row (position p). "today" = rows with the
# same day_offset. Counts use only rows before t; row t's own first-review flag is never counted.
#   new_since_card             = first reviews (any card) at positions strictly between p and t; NaN on a card's
#                                first review
#   log_new_since_card         = log1p(new_since_card)
#   reviews_since_card_today   = reviews today before t of OTHER cards (same day_offset, earlier positions)
#   new_today_before           = first reviews today before t (any card, row t excluded)
INTERF_COLS = ["new_since_card", "log_new_since_card", "reviews_since_card_today", "new_today_before"]


def _interference(stream: pd.DataFrame, cards=None, decks=None) -> pd.DataFrame:
    """The "interference" group (formulas in the block above). Cumulative counts, O(n)."""
    n = len(stream)
    first = stream["is_first"].to_numpy(bool)
    card = stream["card_id"].to_numpy()
    day = stream["day_offset"].to_numpy()
    pos = pd.Series(np.arange(n, dtype=np.int64))
    prevpos = pos.groupby(card).shift(1).to_numpy(np.float64)          # NaN on a card's first review

    fi = np.cumsum(first.astype(np.int64))                                # first reviews at positions <= i
    fi_before = fi - first                                                # first reviews at positions < i
    p = np.where(first, 0, np.nan_to_num(prevpos)).astype(np.int64)
    new_since = np.where(first, np.nan, (fi_before - fi[p]).astype(np.float64))
    log_new = np.log1p(new_since)

    day_cc = pd.Series(np.arange(n)).groupby(day).cumcount().to_numpy(np.float64)           # rows today before t
    card_day_cc = pd.Series(np.arange(n)).groupby([card, day]).cumcount().to_numpy(np.float64)  # own rows today
    rst_today = day_cc - card_day_cc

    new_today = pd.Series(first.astype(np.float64)).groupby(day).cumsum().to_numpy() - first   # exclusive

    out = pd.DataFrame({"new_since_card": new_since, "log_new_since_card": log_new,
                        "reviews_since_card_today": rst_today, "new_today_before": new_today.astype(np.float64)},
                       index=stream.index)
    return out[INTERF_COLS].astype(np.float64)


# ---- group "weekday": recall rate by day of the week (relative to the user's first review) ----------
#
# first_day = day_offset of the stream's first row (position 0; never a later row). d = (day_offset(t) - first_day)
# mod 7. A "scored-like" row q is a non-first review with elapsed_days >= 1 (y = rating >= 2). Only scored-like
# rows strictly before t are used. u_rate = the user's earlier overall rate over scored-like rows (0.9 if none).
#   dow     = d
#   dow_n   = number of earlier scored-like rows with the same d
#   dow_rate= (sum of their y + 2 * u_rate) / (dow_n + 2)
WEEKDAY_COLS = ["dow", "dow_rate", "dow_n"]


def _weekday(stream: pd.DataFrame, cards=None, decks=None) -> pd.DataFrame:
    """The "weekday" group (formulas in the block above). Exclusive cumulative sums, O(n)."""
    n = len(stream)
    day = stream["day_offset"].to_numpy(np.int64)
    first_day = int(day[0]) if n else 0
    d = np.mod(day - first_day, 7)
    el = stream["elapsed_days"].to_numpy(np.float64)
    first = stream["is_first"].to_numpy(bool)
    y = stream["y"].to_numpy(np.float64)
    q = ((~first) & (el >= 1)).astype(np.float64)              # scored-like rows
    yq = q * y
    cq_all = np.cumsum(q) - q                                   # earlier scored-like rows, all weekdays
    cy_all = np.cumsum(yq) - yq
    n_d = pd.Series(q).groupby(d).cumsum().to_numpy() - q      # earlier scored-like rows, same weekday
    s_d = pd.Series(yq).groupby(d).cumsum().to_numpy() - yq
    u = np.where(cq_all > 0, cy_all / np.maximum(cq_all, 1.0), 0.9)
    rate = (s_d + 2.0 * u) / (n_d + 2.0)
    out = pd.DataFrame({"dow": d.astype(np.float64), "dow_rate": rate, "dow_n": n_d}, index=stream.index)
    return out[WEEKDAY_COLS].astype(np.float64)


# ---- group "session": the user's recent rows, durations and streaks (all rows, any card) -------------
#
# "Earlier" = the user's rows at stream positions < t. cd = min(duration, 60000) ms of each row.
#   dur_today_min    = sum of cd over earlier rows with the same day_offset / 60000 (0 if none)
#   dur_last10_rel   = mean cd of the last min(10, #earlier) rows / mean cd over all earlier rows
#                      (NaN if no earlier row or that mean is 0)
#   fail_streak_user = consecutive failures (rating 1) ending at row t-1 (NaN if no earlier row)
#   succ_streak_user = consecutive successes (rating >= 2) ending at row t-1 (NaN if no earlier row)
#   fails_last20     = failures among the last min(20, #earlier) earlier rows (NaN if no earlier row)
SESSION_COLS = ["dur_today_min", "dur_last10_rel", "fail_streak_user", "succ_streak_user", "fails_last20"]
SESSION_DUR_CAP = 60000.0


def _session(stream: pd.DataFrame, cards=None, decks=None) -> pd.DataFrame:
    """The "session" group (formulas in the block above). Vectorized, O(n)."""
    n = len(stream)
    idx = np.arange(n, dtype=np.int64)
    day = stream["day_offset"].to_numpy(np.int64)
    rating = stream["rating"].to_numpy(np.int64)
    cd = np.minimum(stream["duration"].to_numpy(np.float64), SESSION_DUR_CAP)
    fail = (rating == 1).astype(np.int64)
    succ = (rating >= 2).astype(np.int64)
    has_prev = idx > 0

    dur_today = (pd.Series(cd).groupby(day).cumsum().to_numpy() - cd) / 60000.0    # earlier rows today

    C = np.concatenate([[0.0], np.cumsum(cd)])                    # C[k] = sum of the first k rows
    lo10 = np.maximum(0, idx - 10)
    cnt10 = (idx - lo10).astype(np.float64)
    mean_last = (C[idx] - C[lo10]) / np.maximum(cnt10, 1.0)
    mean_all = C[idx] / np.maximum(idx, 1).astype(np.float64)
    dur_rel = np.where(has_prev & (mean_all > 0), mean_last / np.where(mean_all > 0, mean_all, 1.0), np.nan)

    def run_end(flag):
        """Length of the run of ones of flag that ends at each position (0 where flag is 0)."""
        last_zero = np.maximum.accumulate(np.where(flag == 0, idx, -1))
        return np.where(flag == 1, idx - last_zero, 0).astype(np.float64)

    prev = np.maximum(idx - 1, 0)
    fail_streak = np.where(has_prev, run_end(fail)[prev], np.nan)
    succ_streak = np.where(has_prev, run_end(succ)[prev], np.nan)

    F = np.concatenate([[0], np.cumsum(fail)]).astype(np.float64)
    lo20 = np.maximum(0, idx - 20)
    fails20 = np.where(has_prev, F[idx] - F[lo20], np.nan)

    out = pd.DataFrame({"dur_today_min": dur_today, "dur_last10_rel": dur_rel,
                        "fail_streak_user": fail_streak, "succ_streak_user": succ_streak,
                        "fails_last20": fails20}, index=stream.index)
    return out[SESSION_COLS].astype(np.float64)


# ---- group "deckrecent": the card's deck and note, recent activity in the deck and in the note -------
#
# deck and note come from the cards side table (card_id -> note_id, deck_id). A row whose card is missing from
# the side table, or has no note or deck, is NaN and does not count in any state below. "Earlier" = stream
# positions < t, all rows (first reviews included) unless stated.
#   deck_ewm20          = EWM of y over the earlier rows of the same deck, alpha 0.1, pandas adjust=False (the first
#                         value is the first y; each new y: e = 0.1*y + 0.9*e). NaN if the deck has no earlier row.
#   deck_new_today      = first reviews today (same day_offset) in the same deck before t
#   note_reviews_today  = earlier reviews today of OTHER cards of the same note (own card excluded)
#   deck_days_since     = day_offset(t) - day_offset of the deck's previous row (NaN if none)
DECK_COLS = ["deck_ewm20", "deck_new_today", "note_reviews_today", "deck_days_since"]
DECK_EWM_ALPHA = 0.1


def _deck_ewm_loop(code, y, n_codes, alpha, out):
    """Sequential EWM per deck (numba). code: deck index per row, -1 = unknown (output NaN, no state). Each row
    reads the deck state before it is updated with that row's y."""
    ewm = np.zeros(n_codes, np.float64)
    cnt = np.zeros(n_codes, np.int64)
    for i in range(code.shape[0]):
        d = code[i]
        if d < 0:
            out[i] = np.nan
            continue
        out[i] = ewm[d] if cnt[d] > 0 else np.nan
        if cnt[d] == 0:
            ewm[d] = y[i]
        else:
            ewm[d] = alpha * y[i] + (1.0 - alpha) * ewm[d]
        cnt[d] += 1


_deck_ewm_kernel = njit(cache=True)(_deck_ewm_loop)


def _deckrecent(stream: pd.DataFrame, cards=None, decks=None) -> pd.DataFrame:
    """The "deckrecent" group (formulas in the block above). cards: side table with card_id, note_id, deck_id."""
    n = len(stream)
    out = pd.DataFrame(np.nan, index=stream.index, columns=DECK_COLS, dtype=np.float64)
    if cards is None or n == 0:
        return out
    side = cards.drop_duplicates("card_id").set_index("card_id")
    card = stream["card_id"].to_numpy()
    note = side["note_id"].reindex(card).to_numpy()
    deck = side["deck_id"].reindex(card).to_numpy()
    known = pd.notna(note) & pd.notna(deck)
    dcode = np.where(known, pd.factorize(deck)[0], -1).astype(np.int64)
    ncode = np.where(known, pd.factorize(note)[0], -1).astype(np.int64)
    day = stream["day_offset"].to_numpy(np.int64)
    first = stream["is_first"].to_numpy(bool)
    y = stream["y"].to_numpy(np.float64)

    ewm = np.empty(n, np.float64)
    _deck_ewm_kernel(dcode, y, int(dcode.max()) + 1 if dcode.max() >= 0 else 0, DECK_EWM_ALPHA, ewm)

    kf = (first & known).astype(np.float64)
    new_today = pd.Series(kf).groupby([dcode, day]).cumsum().to_numpy() - kf          # exclusive

    note_today = (pd.Series(np.arange(n)).groupby([ncode, day]).cumcount().to_numpy()
                  - pd.Series(np.arange(n)).groupby([card, day]).cumcount().to_numpy()).astype(np.float64)

    deck_prev_day = pd.Series(day.astype(np.float64)).groupby(dcode).shift(1).to_numpy()
    days_since = day - deck_prev_day

    res = np.column_stack([ewm, new_today, note_today, days_since]).astype(np.float64)
    res[~known] = np.nan
    return pd.DataFrame(res, index=stream.index, columns=DECK_COLS)


# ---- group "siblings": what RWKV's note / deck / preset layers see, as past-only summaries ----
#
# RWKV-Instant stacks recurrent layers over the reviews that share a card, then a note, a deck, a preset, then the
# whole user stream. These columns summarise the note / deck / preset streams before row t. "earlier" = positions
# < t; all rows count (first reviews included); y = recall (rating > 1).
#   note_sib_n        = earlier reviews of OTHER cards of the same note
#   note_sib_rate     = (sum y over those + 1) / (note_sib_n + 2)
#   note_sib_last_rating = rating (1-4) of the most recent earlier review of another card of the note (NaN if none)
#   note_sib_last_dt  = day_offset(t) - day_offset of that review (NaN if none)
#   deck_ewm_fast     = EWM of y over earlier rows of the deck, alpha 0.3 (first value = first y; NaN if none)
#   deck_last_rating  = rating of the deck's previous row (NaN if none)
#   deck_fails_last10 = failures among the deck's last 10 earlier rows (NaN if none)
#   deck_fail_streak  = consecutive failures ending at the deck's previous row (0 if it was a success; NaN if none)
#   preset_ewm_fast, preset_fails_last10 = the same as the deck columns, over the preset (deck -> preset_id)
SIB_COLS = ["note_sib_n", "note_sib_rate", "note_sib_last_rating", "note_sib_last_dt", "deck_ewm_fast",
            "deck_last_rating", "deck_fails_last10", "deck_fail_streak", "preset_ewm_fast", "preset_fails_last10"]
SIB_ALPHA = 0.3
SIB_WIN = 10


def _sib_stream_loop(code, y, rating, n_codes, alpha, win, out):
    """Per-code sequential state (numba). code -1 = unknown (NaN). out columns: ewm, last rating, fails among the
    last `win` rows, fail streak. Each row reads the state before its own update."""
    ewm = np.zeros(n_codes, np.float64)
    cnt = np.zeros(n_codes, np.int64)
    last_r = np.zeros(n_codes, np.float64)
    streak = np.zeros(n_codes, np.float64)
    ring = np.zeros((n_codes, win), np.float64)
    fails = np.zeros(n_codes, np.float64)
    for i in range(code.shape[0]):
        d = code[i]
        if d < 0:
            out[i, 0] = np.nan; out[i, 1] = np.nan; out[i, 2] = np.nan; out[i, 3] = np.nan
            continue
        if cnt[d] == 0:
            out[i, 0] = np.nan; out[i, 1] = np.nan; out[i, 2] = np.nan; out[i, 3] = np.nan
            ewm[d] = y[i]
        else:
            out[i, 0] = ewm[d]; out[i, 1] = last_r[d]; out[i, 2] = fails[d]; out[i, 3] = streak[d]
            ewm[d] = alpha * y[i] + (1.0 - alpha) * ewm[d]
        f = 1.0 - y[i]
        slot = cnt[d] % win
        fails[d] += f - ring[d, slot]
        ring[d, slot] = f
        streak[d] = streak[d] + 1.0 if f > 0 else 0.0
        last_r[d] = rating[i]
        cnt[d] += 1


_sib_stream_kernel = njit(cache=True)(_sib_stream_loop)


def _note_other_loop(ncode, card, rating, day, n_codes, out):
    """Most recent earlier review of ANOTHER card of the same note (numba): keeps the note's last row and the last
    row whose card differs from it. out columns: rating, day_offset gap."""
    last_c = np.full(n_codes, -1, np.int64)
    last_r = np.zeros(n_codes, np.float64)
    last_d = np.zeros(n_codes, np.int64)
    oth_ok = np.zeros(n_codes, np.bool_)
    oth_r = np.zeros(n_codes, np.float64)
    oth_d = np.zeros(n_codes, np.int64)
    for i in range(ncode.shape[0]):
        k = ncode[i]
        out[i, 0] = np.nan; out[i, 1] = np.nan
        if k < 0:
            continue
        if last_c[k] >= 0 and last_c[k] != card[i]:
            out[i, 0] = last_r[k]; out[i, 1] = day[i] - last_d[k]
        elif oth_ok[k]:
            out[i, 0] = oth_r[k]; out[i, 1] = day[i] - oth_d[k]
        if last_c[k] >= 0 and last_c[k] != card[i]:
            oth_ok[k] = True; oth_r[k] = last_r[k]; oth_d[k] = last_d[k]
        last_c[k] = card[i]; last_r[k] = rating[i]; last_d[k] = day[i]


_note_other_kernel = njit(cache=True)(_note_other_loop)


def _siblings(stream: pd.DataFrame, cards=None, decks=None) -> pd.DataFrame:
    """The "siblings" group (formulas in the block above). cards: card_id, note_id, deck_id; decks: deck_id,
    preset_id (preset columns NaN without it)."""
    n = len(stream)
    out = pd.DataFrame(np.nan, index=stream.index, columns=SIB_COLS, dtype=np.float64)
    if cards is None or n == 0:
        return out
    side = cards.drop_duplicates("card_id").set_index("card_id")
    card = stream["card_id"].to_numpy()
    note = side["note_id"].reindex(card).to_numpy()
    deck = side["deck_id"].reindex(card).to_numpy()
    y = stream["y"].to_numpy(np.float64)
    rating = stream["rating"].to_numpy(np.float64)
    day = stream["day_offset"].to_numpy(np.int64)
    ccode = pd.factorize(card)[0].astype(np.int64)

    def codes(v):
        ok = pd.notna(v)
        c = np.full(n, -1, np.int64)
        if ok.any():
            c[ok] = pd.factorize(v[ok])[0]
        return c

    ncode, dcode = codes(note), codes(deck)
    pcode = np.full(n, -1, np.int64)
    if decks is not None and "preset_id" in decks.columns:
        pmap = decks.drop_duplicates("deck_id").set_index("deck_id")["preset_id"]
        pcode = codes(pmap.reindex(deck).to_numpy())

    # note: counts and sums over the note minus the card's own (both exclusive of row t)
    s = pd.Series(y)
    nk = ncode >= 0
    note_n = pd.Series(np.ones(n)).groupby(ncode).cumsum().to_numpy() - 1
    card_n = pd.Series(np.ones(n)).groupby(ccode).cumsum().to_numpy() - 1
    note_sy = s.groupby(ncode).cumsum().to_numpy() - y
    card_sy = s.groupby(ccode).cumsum().to_numpy() - y
    sib_n = np.where(nk, note_n - card_n, np.nan)
    sib_rate = np.where(nk, (note_sy - card_sy + 1.0) / (sib_n + 2.0), np.nan)
    oth = np.empty((n, 2), np.float64)
    _note_other_kernel(ncode, ccode, rating, day, int(ncode.max()) + 1 if ncode.max() >= 0 else 0, oth)

    def stream_cols(c):
        o = np.empty((n, 4), np.float64)
        _sib_stream_kernel(c, y, rating, int(c.max()) + 1 if c.max() >= 0 else 0, SIB_ALPHA, SIB_WIN, o)
        return o

    dk, pk = stream_cols(dcode), stream_cols(pcode)
    res = np.column_stack([sib_n, sib_rate, oth[:, 0], oth[:, 1], dk[:, 0], dk[:, 1], dk[:, 2], dk[:, 3],
                           pk[:, 0], pk[:, 2]])
    return pd.DataFrame(res, index=stream.index, columns=SIB_COLS)


# ---- group "profile": the user's learner-style profile as running features, plus a k-means label ----
#
# Notation: "earlier" = stream positions < t. nf = non-first review. Shares and running moments use nf rows only.
#   share_g1..4        = earlier share of grade g among nf rows (NaN if none)
#   hard/good/easy_next_fail: a pair is (review r of card c with grade g in {2,3,4}, nf, and the card's next review
#                        r'). A pair counts only when r' is strictly before t. Its fail is r'.rating == 1.
#                        value = (fails + 5*u) / (n + 5), u = earlier fail rate on nf rows (0.1 if none)
#   mean_log_el_user   = mean of log1p(elapsed_days) over earlier nf rows with elapsed_days >= 0 (NaN if none)
#   sd_log_el_user     = population sd of the same (NaN if none)
#   dur_cv_user        = sd / mean of min(duration, 60000) over earlier nf rows (NaN if none or mean 0)
#   prof_k, prof_d0..  = nearest of K centroids for the running profile vector at t, and the distance to each.
#                        The vector is PROFILE_VEC_COLS, standardized with the fitted mean and sd. The centroids
#                        are fitted once on the training users' end-of-stream vectors by fit_profile_centroids and
#                        read from PROFILE_CENTROIDS_PATH. Without that file prof_k and prof_d* are NaN.
PROFILE_CENTROIDS_PATH = Path("results/srsb_fx/profile_centroids.json")
PROFILE_K = 6
PROFILE_VEC_COLS = ["share_g1", "share_g2", "share_g3", "share_g4", "hard_next_fail", "mean_log_el_user",
                    "sd_log_el_user", "dur_cv_user"]
PROFILE_FEAT_COLS = ["share_g1", "share_g2", "share_g3", "share_g4", "hard_next_fail", "good_next_fail",
                     "easy_next_fail", "mean_log_el_user", "sd_log_el_user", "dur_cv_user"]
PROFILE_COLS = PROFILE_FEAT_COLS + ["prof_k"] + [f"prof_d{j}" for j in range(PROFILE_K)]
PROFILE_DUR_CAP = 60000.0


def _running_moments_loop(v, nf, mean_out, sd_out):
    """Welford running mean and population sd of v over the rows with nf set, read before each row's update
    (numba). Exact 0 sd after one value, unlike a cumulative sum of squares."""
    count = 0
    mean = 0.0
    m2 = 0.0
    for i in range(v.shape[0]):
        if count > 0:
            mean_out[i] = mean
            sd_out[i] = np.sqrt(m2 / count)
        else:
            mean_out[i] = np.nan
            sd_out[i] = np.nan
        if nf[i]:
            count += 1
            delta = v[i] - mean
            mean += delta / count
            m2 += delta * (v[i] - mean)


_running_moments_kernel = njit(cache=True)(_running_moments_loop)


def _running_moments(v: np.ndarray, nf: np.ndarray):
    """(running mean, running sd) of v over earlier rows with nf set, as arrays aligned with the stream."""
    mean = np.empty(len(v), np.float64)
    sd = np.empty(len(v), np.float64)
    _running_moments_kernel(np.ascontiguousarray(v, dtype=np.float64), np.ascontiguousarray(nf, dtype=np.bool_),
                            mean, sd)
    return mean, sd


def _profile_features(stream: pd.DataFrame) -> pd.DataFrame:
    """The running profile features (PROFILE_FEAT_COLS), without the k-means label. Exclusive cumulative sums."""
    n = len(stream)
    idx = np.arange(n, dtype=np.int64)
    rating = stream["rating"].to_numpy(np.int64)
    first = stream["is_first"].to_numpy(bool)
    card = stream["card_id"].to_numpy()
    nf = ~first
    el = stream["elapsed_days"].to_numpy(np.float64)
    dur = np.minimum(stream["duration"].to_numpy(np.float64), PROFILE_DUR_CAP)
    fail = rating == 1

    def excl(a):
        return np.cumsum(a, dtype=np.float64) - a          # sum over positions < t

    cnf = excl(nf.astype(np.float64))
    has_nf = cnf > 0
    safe = np.maximum(cnf, 1.0)
    out = {}
    for g in (1, 2, 3, 4):
        out[f"share_g{g}"] = np.where(has_nf, excl((nf & (rating == g)).astype(np.float64)) / safe, np.nan)

    ufr = np.where(has_nf, excl((nf & fail).astype(np.float64)) / safe, 0.1)

    prevpos = pd.Series(idx).groupby(card).shift(1).to_numpy(np.float64)
    has_prev = ~np.isnan(prevpos)
    p = np.where(has_prev, prevpos, 0).astype(np.int64)
    pair_ok = has_prev & nf[p]
    grade_prev = rating[p]
    for h, name in ((2, "hard_next_fail"), (3, "good_next_fail"), (4, "easy_next_fail")):
        m = (pair_ok & (grade_prev == h)).astype(np.float64)
        n_h = excl(m)
        f_h = excl(m * fail)
        out[name] = (f_h + 5.0 * ufr) / (n_h + 5.0)

    ok_el = nf & (el >= 0)                       # log1p needs el >= 0 (a non-first row with -1 is skipped)
    x = np.where(ok_el, np.log1p(np.where(ok_el, el, 0.0)), 0.0)
    mean_le, sd_le = _running_moments(x, ok_el)
    out["mean_log_el_user"] = mean_le
    out["sd_log_el_user"] = sd_le

    md, sd_d = _running_moments(dur, nf)
    out["dur_cv_user"] = np.where(has_nf & (md > 0), sd_d / np.where(md > 0, md, 1.0), np.nan)
    return pd.DataFrame(out, index=stream.index)[PROFILE_FEAT_COLS].astype(np.float64)


def _load_profile_centroids():
    """The fitted standardization and centroids from PROFILE_CENTROIDS_PATH, or None if the file is absent.
    Read at call time, so the path can be changed (tests do this)."""
    p = Path(PROFILE_CENTROIDS_PATH)
    if not p.is_file():
        return None
    d = json.loads(p.read_text())
    if d["feature_names"] != PROFILE_VEC_COLS or len(d["centroids"]) != PROFILE_K:
        raise ValueError(f"{p}: centroids do not match PROFILE_VEC_COLS / PROFILE_K")
    return {"mean": np.asarray(d["mean"], np.float64), "sd": np.asarray(d["sd"], np.float64),
            "centroids": np.asarray(d["centroids"], np.float64)}


def _profile(stream: pd.DataFrame, cards=None, decks=None) -> pd.DataFrame:
    """The "profile" group (formulas in the block above)."""
    F = _profile_features(stream)
    n = len(stream)
    prof_k = np.full(n, np.nan)
    prof_d = np.full((n, PROFILE_K), np.nan)
    cen = _load_profile_centroids()
    if cen is not None and n:
        V = F[PROFILE_VEC_COLS].to_numpy(np.float64)
        ok = np.isfinite(V).all(axis=1)
        sd = np.where(cen["sd"] > 0, cen["sd"], 1.0)
        Z = (V - cen["mean"]) / sd
        D = np.empty((n, PROFILE_K))
        for j in range(PROFILE_K):
            D[:, j] = np.sqrt(((Z - cen["centroids"][j]) ** 2).sum(axis=1))
        prof_k = np.where(ok, np.argmin(D, axis=1).astype(np.float64), np.nan)
        prof_d = np.where(ok[:, None], D, np.nan)
    out = F.copy()
    out["prof_k"] = prof_k
    for j in range(PROFILE_K):
        out[f"prof_d{j}"] = prof_d[:, j]
    return out[PROFILE_COLS].astype(np.float64)


def _end_profile_vector(stream: pd.DataFrame) -> np.ndarray:
    """The profile vector (PROFILE_VEC_COLS) after the last row of the stream: the running features at one extra
    row that copies the last row under a new card id, so it reads only the stream."""
    last = stream.iloc[[-1]].copy()
    last["card_id"] = int(stream["card_id"].max()) + 1
    last["is_first"] = False
    last["elapsed_days"] = last["elapsed_days"].clip(lower=0)      # the copy may be a first review (-1)
    last.index = pd.Index([int(stream.index.max()) + 1], name=stream.index.name)
    F = _profile_features(pd.concat([stream, last]))
    return F.iloc[-1][PROFILE_VEC_COLS].to_numpy(np.float64)


def fit_profile_centroids(train_uids=range(2001, 2301), k: int = PROFILE_K, seed: int = 0,
                          data_dir=DATA_DIR, out_path=PROFILE_CENTROIDS_PATH) -> dict:
    """Fit the standardization and k-means centroids once, on the end-of-stream profile vectors of the training
    users, and write them to out_path (JSON). Only the given users are read."""
    from sklearn.cluster import KMeans
    if k != PROFILE_K:
        raise ValueError(f"k must be PROFILE_K={PROFILE_K} (the group has fixed prof_d columns)")
    rows, used = [], []
    for uid in train_uids:
        raw = pd.read_parquet(Path(data_dir) / "revlogs" / f"user_id={uid}" / "data.parquet")
        stream = R.review_stream(raw, MAX_CARD_REVIEWS)
        if stream.empty:
            continue
        v = _end_profile_vector(stream)
        if np.isfinite(v).all():
            rows.append(v)
            used.append(int(uid))
    if len(rows) < k:
        raise ValueError(f"need at least {k} users with a finite profile vector, got {len(rows)}")
    X_ = np.asarray(rows, np.float64)
    mean = X_.mean(axis=0)
    sd = X_.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit((X_ - mean) / sd)
    payload = {"feature_names": PROFILE_VEC_COLS, "k": k, "seed": seed, "train_uids": used,
               "n_users": len(used), "mean": mean.tolist(), "sd": sd.tolist(),
               "centroids": km.cluster_centers_.tolist(), "inertia": float(km.inertia_)}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=1))
    return payload


# ---- group "lags": raw recent history (the "everything else" group) --------------------------------
#
# Raw lags let the trees read short-term patterns directly instead of through summaries. "prev k" of the card =
# its k-th most recent earlier review; of the user = the k-th most recent earlier row of the stream (any card).
# y = recall (rating > 1). NaN where the lag does not exist.
#   c_r1..c_r6        rating (1-4) of the card's prev k
#   c_ld1..c_ld4      log1p(elapsed_days of the card's prev k)   (NaN if that review was the card's first)
#   c_since2, c_since3  log1p(day_offset(t) - day_offset of the card's prev k)
#   c_dur1, c_dur2    log1p(duration ms of the card's prev k)
#   c_first_rating    rating of the card's first review (NaN on the first review itself)
#   c_n_today         earlier reviews of the card on the same day_offset
#   c_hard_share      share of rating 2 among the card's earlier reviews
#   u_y1..u_y10       y of the user's prev k;   u_r1..u_r3 rating;   u_first1..u_first3 is_first of prev k
#   u_dur1..u_dur3    log1p(duration of the user's prev k)
#   u_ewm_a50, u_ewm_a20, u_ewm_a05   EWM of y over all earlier rows, alpha 0.5 / 0.2 / 0.05
#   u_ewm_nf20        EWM (alpha 0.2) of y over earlier non-first rows only
#   u_today_n         earlier rows today;   u_today_fail = failures among them / u_today_n (NaN if 0)
#   u_gap_days        day_offset(t) - the last earlier day_offset that is < day_offset(t)  (session gap)
#   prevr_rate        EWM (alpha 0.02) of y over earlier non-first rows whose card's previous rating equals the
#                     current card's previous rating (NaN on first reviews)
#   prevr_el_rate     same with alpha 0.05, keyed by (card's previous rating, floor(log2(1 + el)) capped at 15)
LAG_CARD_R, LAG_CARD_LD, LAG_USER_Y = 6, 4, 10
LAG_COLS = ([f"c_r{k}" for k in range(1, LAG_CARD_R + 1)] + [f"c_ld{k}" for k in range(1, LAG_CARD_LD + 1)]
            + ["c_since2", "c_since3", "c_dur1", "c_dur2", "c_first_rating", "c_n_today", "c_hard_share"]
            + [f"u_y{k}" for k in range(1, LAG_USER_Y + 1)] + ["u_r1", "u_r2", "u_r3",
                                                               "u_first1", "u_first2", "u_first3",
                                                               "u_dur1", "u_dur2", "u_dur3",
                                                               "u_ewm_a50", "u_ewm_a20", "u_ewm_a05", "u_ewm_nf20",
                                                               "u_today_n", "u_today_fail", "u_gap_days",
                                                               "prevr_rate", "prevr_el_rate"])


def _cond_ewm_loop(code, upd, y, n_codes, alpha, out):
    """Per-code EWM (numba). Row i reads the state of code[i] (NaN if code < 0 or the code has no update yet), then
    the state of code[i] is updated with y[i] only when upd[i] is true."""
    ewm = np.zeros(max(n_codes, 1), np.float64)
    cnt = np.zeros(max(n_codes, 1), np.int64)
    for i in range(code.shape[0]):
        c = code[i]
        if c < 0:
            out[i] = np.nan
            continue
        out[i] = ewm[c] if cnt[c] > 0 else np.nan
        if upd[i]:
            ewm[c] = y[i] if cnt[c] == 0 else alpha * y[i] + (1.0 - alpha) * ewm[c]
            cnt[c] += 1


_cond_ewm_kernel = njit(cache=True)(_cond_ewm_loop)


def _lags(stream: pd.DataFrame, cards=None, decks=None) -> pd.DataFrame:
    """The "lags" group (formulas in the block above)."""
    n = len(stream)
    card = stream["card_id"].to_numpy()
    rating = stream["rating"].astype(np.float64)
    y = stream["y"].to_numpy(np.float64)
    first = stream["is_first"].to_numpy(bool)
    day = stream["day_offset"].astype(np.float64)
    el = stream["elapsed_days"].astype(np.float64).clip(lower=0).where(~first)
    dur = np.log1p(stream["duration"].astype(np.float64).clip(lower=0))
    idx = stream.index
    cols = {}
    gr = rating.groupby(card)
    for k in range(1, LAG_CARD_R + 1):
        cols[f"c_r{k}"] = gr.shift(k)
    gel = np.log1p(el).groupby(card)
    for k in range(1, LAG_CARD_LD + 1):
        cols[f"c_ld{k}"] = gel.shift(k)
    gday = day.groupby(card)
    for k in (2, 3):
        cols[f"c_since{k}"] = np.log1p(day - gday.shift(k))
    gdur = dur.groupby(card)
    cols["c_dur1"], cols["c_dur2"] = gdur.shift(1), gdur.shift(2)
    cols["c_first_rating"] = gr.transform("first").where(~first)
    cols["c_n_today"] = pd.Series(np.arange(n), index=idx).groupby([card, day.to_numpy()]).cumcount().astype(float)
    hard = (rating == 2).astype(np.float64)
    hard_before = hard.groupby(card).cumsum() - hard
    n_before = pd.Series(np.ones(n), index=idx).groupby(card).cumsum() - 1
    cols["c_hard_share"] = (hard_before / n_before).where(n_before > 0)

    ys = pd.Series(y, index=idx)
    for k in range(1, LAG_USER_Y + 1):
        cols[f"u_y{k}"] = ys.shift(k)
    fs = pd.Series(first.astype(np.float64), index=idx)
    for k in (1, 2, 3):
        cols[f"u_r{k}"] = rating.shift(k)
        cols[f"u_first{k}"] = fs.shift(k)
        cols[f"u_dur{k}"] = dur.shift(k)
    zero = np.zeros(n, np.int64)
    every = np.ones(n, bool)
    for name, a in (("u_ewm_a50", 0.5), ("u_ewm_a20", 0.2), ("u_ewm_a05", 0.05)):
        o = np.empty(n, np.float64)
        _cond_ewm_kernel(zero, every, y, 1, a, o)
        cols[name] = o
    o = np.empty(n, np.float64)
    _cond_ewm_kernel(zero, ~first, y, 1, 0.2, o)
    cols["u_ewm_nf20"] = o
    dvals = day.to_numpy()
    today_n = pd.Series(np.arange(n), index=idx).groupby(dvals).cumcount().astype(float)
    fail = 1.0 - ys
    today_fail = fail.groupby(dvals).cumsum() - fail
    cols["u_today_n"] = today_n
    cols["u_today_fail"] = (today_fail / today_n).where(today_n > 0)
    # last day before the current one: previous row's day where the day changes, carried forward within a day
    prev_day = day.shift(1)
    start = day != prev_day
    cols["u_gap_days"] = (day - prev_day.where(start).ffill()).where(prev_day.notna())

    prevr = gr.shift(1)
    pcode = np.where(first | prevr.isna().to_numpy(), -1, prevr.fillna(0).to_numpy() - 1).astype(np.int64)
    o = np.empty(n, np.float64)
    _cond_ewm_kernel(pcode, pcode >= 0, y, 4, 0.02, o)
    cols["prevr_rate"] = o
    eb = np.minimum(np.floor(np.log2(1.0 + el.fillna(0).clip(lower=0).to_numpy())), 15).astype(np.int64)
    ecode = np.where(pcode >= 0, pcode * 16 + eb, -1).astype(np.int64)
    o = np.empty(n, np.float64)
    _cond_ewm_kernel(ecode, ecode >= 0, y, 64, 0.05, o)
    cols["prevr_el_rate"] = o
    out = pd.DataFrame({c: np.asarray(v, np.float64) for c, v in cols.items()}, index=idx)
    return out[LAG_COLS].astype(np.float64)


# ---- group "condrates": the user's recent recall on reviews LIKE this one --------------------------------
#
# Generalises lags.prevr_el_rate (rank 1 of 127): an EWM of y over the user's earlier non-first rows that share a
# key with row t; the key is built only from what is known before the answer of t. NaN on first reviews and when
# the key has no earlier row. Notation: pr = the card's previous rating (1-4), pr2 = the one before (0 = none),
# eb = floor(log2(1 + el)) capped at 15, eh = floor(2 * log2(1 + el)) capped at 31, nb = bucket of the card's
# earlier review count (1, 2, 3-4, 5-8, 9+ -> 0..4), rb = clip(round(log2((1 + el) / (1 + el of prev))), -4, 4),
# st = state of row t (0-3), deck = the card's deck (side table; NaN without it).
#   cr_pe_a01, cr_pe_a20  key (pr, eb), alpha 0.01 / 0.2;   cr_pe_n = earlier rows with that key
#   cr_pe_fine            key (pr, eh), alpha 0.05
#   cr_pen                key (pr, eb, nb), alpha 0.05
#   cr_ppe                key (pr2, pr, eb), alpha 0.05
#   cr_ratio              key (eb, rb), alpha 0.05 (NaN when the card has < 2 earlier reviews)
#   cr_state              key (st, eb), alpha 0.05
#   cr_deck_pe            key (deck, pr, min(eb, 7)), alpha 0.1
COND_COLS = ["cr_pe_a01", "cr_pe_a20", "cr_pe_n", "cr_pe_fine", "cr_pen", "cr_ppe", "cr_ratio", "cr_state",
             "cr_deck_pe"]


def _condrates(stream: pd.DataFrame, cards=None, decks=None) -> pd.DataFrame:
    """The "condrates" group (formulas in the block above)."""
    n = len(stream)
    card = stream["card_id"].to_numpy()
    first = stream["is_first"].to_numpy(bool)
    y = stream["y"].to_numpy(np.float64)
    rating = stream["rating"].astype(np.float64)
    el = stream["elapsed_days"].astype(np.float64).clip(lower=0).where(~first).fillna(0).to_numpy()
    gr = rating.groupby(card)
    pr = gr.shift(1).fillna(0).to_numpy().astype(np.int64)            # 0 on first reviews
    pr2 = gr.shift(2).fillna(0).to_numpy().astype(np.int64)
    ok = (~first) & (pr > 0)
    eb = np.minimum(np.floor(np.log2(1.0 + el)), 15).astype(np.int64)
    eh = np.minimum(np.floor(2.0 * np.log2(1.0 + el)), 31).astype(np.int64)
    nbef = pd.Series(np.ones(n)).groupby(card).cumsum().to_numpy() - 1
    nb = np.select([nbef <= 1, nbef <= 2, nbef <= 4, nbef <= 8], [0, 1, 2, 3], 4).astype(np.int64)
    prev_el = pd.Series(el).groupby(card).shift(1).to_numpy()
    has2 = ok & (pr2 > 0)
    rb = np.clip(np.round(np.log2((1.0 + el) / (1.0 + np.nan_to_num(prev_el)))), -4, 4).astype(np.int64) + 4
    st = np.clip(stream["state"].to_numpy(np.int64), 0, 3)

    def ewm(key, mask, n_codes, alpha):
        code = np.where(mask, key, -1).astype(np.int64)
        o = np.empty(n, np.float64)
        _cond_ewm_kernel(code, code >= 0, y, int(n_codes), alpha, o)
        return o

    k_pe = (pr - 1) * 16 + eb
    cols = {"cr_pe_a01": ewm(k_pe, ok, 64, 0.01), "cr_pe_a20": ewm(k_pe, ok, 64, 0.2)}
    cnt = pd.Series(np.where(ok, k_pe, -1)).groupby(np.where(ok, k_pe, -1)).cumcount().to_numpy().astype(float)
    cols["cr_pe_n"] = np.where(ok, cnt, np.nan)
    cols["cr_pe_fine"] = ewm((pr - 1) * 32 + eh, ok, 128, 0.05)
    cols["cr_pen"] = ewm(((pr - 1) * 16 + eb) * 5 + nb, ok, 320, 0.05)
    cols["cr_ppe"] = ewm((pr2 * 4 + (pr - 1)) * 16 + eb, ok, 320, 0.05)
    cols["cr_ratio"] = ewm(eb * 9 + rb, has2, 144, 0.05)
    cols["cr_state"] = ewm(st * 16 + eb, ok, 64, 0.05)
    if cards is not None:
        side = cards.drop_duplicates("card_id").set_index("card_id")
        deck = side["deck_id"].reindex(card).to_numpy()
        known = pd.notna(deck)
        dcode = np.where(known, pd.factorize(deck)[0], 0).astype(np.int64)
        nd = int(dcode.max()) + 1 if n else 1
        cols["cr_deck_pe"] = ewm((dcode * 4 + (pr - 1)) * 8 + np.minimum(eb, 7), ok & known, nd * 32, 0.1)
    else:
        cols["cr_deck_pe"] = np.full(n, np.nan)
    out = pd.DataFrame({c: np.asarray(v, np.float64) for c, v in cols.items()}, index=stream.index)
    return out[COND_COLS].astype(np.float64)


# ---- group "condrates2": richer keys for the keyed recall EWMs (condrates, rank 1-3 of all features) -------
#
# Same construction and notation as "condrates" (EWM of y over the user's earlier non-first rows sharing the key,
# keys from pre-answer information only, NaN on first reviews / unseen keys). Extra key parts: lb = the card's
# earlier failures (rating 1, first review included) capped at 3; fr = the card's first rating (1-4);
# pos = bucket of the user's earlier rows today (0, 1-9, 10-49, 50+ -> 0..3).
#   c2_ppen       key (pr2, pr, eb, nb), alpha 0.05;   c2_ppen_n = earlier rows with that key
#   c2_pel        key (pr, eb, lb), alpha 0.05
#   c2_pehn       key (pr, eh, nb), alpha 0.03
#   c2_pes        key (pr, eb, st), alpha 0.05
#   c2_pepos      key (pr, eb, pos), alpha 0.05
#   c2_pefr       key (pr, eb, fr), alpha 0.05
#   c2_pen_a01, c2_pen_a20   key (pr, eb, nb), alpha 0.01 / 0.2
#   c2_deck_pen   key (deck, pr, min(eb, 7), min(nb, 2)), alpha 0.05
COND2_COLS = ["c2_ppen", "c2_ppen_n", "c2_pel", "c2_pehn", "c2_pes", "c2_pepos", "c2_pefr", "c2_pen_a01",
              "c2_pen_a20", "c2_deck_pen"]


def _condrates2(stream: pd.DataFrame, cards=None, decks=None) -> pd.DataFrame:
    """The "condrates2" group (formulas in the block above)."""
    n = len(stream)
    card = stream["card_id"].to_numpy()
    first = stream["is_first"].to_numpy(bool)
    y = stream["y"].to_numpy(np.float64)
    rating = stream["rating"].astype(np.float64)
    el = stream["elapsed_days"].astype(np.float64).clip(lower=0).where(~first).fillna(0).to_numpy()
    gr = rating.groupby(card)
    pr = gr.shift(1).fillna(0).to_numpy().astype(np.int64)
    pr2 = gr.shift(2).fillna(0).to_numpy().astype(np.int64)
    ok = (~first) & (pr > 0)
    eb = np.minimum(np.floor(np.log2(1.0 + el)), 15).astype(np.int64)
    eh = np.minimum(np.floor(2.0 * np.log2(1.0 + el)), 31).astype(np.int64)
    nbef = pd.Series(np.ones(n)).groupby(card).cumsum().to_numpy() - 1
    nb = np.select([nbef <= 1, nbef <= 2, nbef <= 4, nbef <= 8], [0, 1, 2, 3], 4).astype(np.int64)
    fail = (rating == 1).astype(np.float64)
    lb = np.minimum(fail.groupby(card).cumsum().to_numpy() - fail.to_numpy(), 3).astype(np.int64)
    fr = np.clip(gr.transform("first").to_numpy().astype(np.int64), 1, 4)
    st = np.clip(stream["state"].to_numpy(np.int64), 0, 3)
    today = pd.Series(np.arange(n)).groupby(stream["day_offset"].to_numpy()).cumcount().to_numpy()
    pos = np.select([today == 0, today < 10, today < 50], [0, 1, 2], 3).astype(np.int64)
    p = pr - 1

    def ewm(key, mask, alpha):
        code = np.where(mask, key, -1).astype(np.int64)
        o = np.empty(n, np.float64)
        _cond_ewm_kernel(code, code >= 0, y, int(code.max()) + 1 if n else 1, alpha, o)
        return o

    k_ppen = ((pr2 * 4 + p) * 16 + eb) * 5 + nb
    cols = {"c2_ppen": ewm(k_ppen, ok, 0.05)}
    kk = np.where(ok, k_ppen, -1)
    cols["c2_ppen_n"] = np.where(ok, pd.Series(kk).groupby(kk).cumcount().to_numpy().astype(float), np.nan)
    cols["c2_pel"] = ewm((p * 16 + eb) * 4 + lb, ok, 0.05)
    cols["c2_pehn"] = ewm((p * 32 + eh) * 5 + nb, ok, 0.03)
    cols["c2_pes"] = ewm((p * 16 + eb) * 4 + st, ok, 0.05)
    cols["c2_pepos"] = ewm((p * 16 + eb) * 4 + pos, ok, 0.05)
    cols["c2_pefr"] = ewm((p * 16 + eb) * 4 + (fr - 1), ok, 0.05)
    k_pen = (p * 16 + eb) * 5 + nb
    cols["c2_pen_a01"] = ewm(k_pen, ok, 0.01)
    cols["c2_pen_a20"] = ewm(k_pen, ok, 0.2)
    if cards is not None:
        side = cards.drop_duplicates("card_id").set_index("card_id")
        deck = side["deck_id"].reindex(card).to_numpy()
        known = pd.notna(deck)
        dcode = np.where(known, pd.factorize(deck)[0], 0).astype(np.int64)
        cols["c2_deck_pen"] = ewm(((dcode * 4 + p) * 8 + np.minimum(eb, 7)) * 3 + np.minimum(nb, 2),
                                  ok & known, 0.05)
    else:
        cols["c2_deck_pen"] = np.full(n, np.nan)
    out = pd.DataFrame({c: np.asarray(v, np.float64) for c, v in cols.items()}, index=stream.index)
    return out[COND2_COLS].astype(np.float64)


# ---- group "sibwin": raw windows of the note's and the deck's OTHER cards (kill test, 2026-11-26) -------------
#
# RWKV's note / deck layers read the raw sibling sequence; "siblings" and mega2 only summarise it. This group gives
# the trees the raw window: the K = 5 most recent earlier reviews of OTHER cards (card_id != card of t) of the same
# note (nw_*) and of the same deck (dw_*), most recent first (k = 1..5). For each such review j:
#   rating (1-4); ago = log1p(clk(t) - clk(j)) seconds on the review clock; dur = log1p(duration ms of j);
#   first = is_first of j; el = log1p(elapsed_days of j) (note window only; NaN if j was a first review).
# The clock (as mega2): clk(t) = max(clk(t-1), day_offset(t) * 86400, clk(card's previous review) + es(t)), which
# uses only elapsed_seconds / day_offset of t (shown before the answer). NaN where the window has fewer than k
# reviews or the side table lacks the card's note / deck. Ring buffers hold the last SIBWIN_BUF[g] reviews of each
# note / deck; if more of those are the card's own, fewer than K others are found (rare, then NaN).
SIBWIN_K = 5
SIBWIN_BUF = {"note": 16, "deck": 48}
_NW_FIELDS = ["r", "ago", "dur", "first", "el"]
_DW_FIELDS = ["r", "ago", "dur", "first"]
SIBWIN_COLS = ([f"nw_{f}{k}" for k in range(1, SIBWIN_K + 1) for f in _NW_FIELDS]
               + [f"dw_{f}{k}" for k in range(1, SIBWIN_K + 1) for f in _DW_FIELDS])


def _sibwin_clock_loop(prev, es, day, card_first, out):
    for i in range(prev.shape[0]):
        base = out[i - 1] if i > 0 else 0.0
        t = max(base, day[i] * 86400.0)
        if not card_first[i] and es[i] >= 0:
            t = max(t, out[prev[i]] + es[i])
        out[i] = t


def _sibwin_window_loop(code, card, n_codes, buf, k, out):
    """out[i, m] = stream position of the m-th most recent earlier row with the same code and a different card
    (-1 if none or code < 0). Per code a ring buffer of the last buf positions."""
    ring = np.full((max(n_codes, 1), buf), -1, np.int64)
    head = np.zeros(max(n_codes, 1), np.int64)            # number of pushes so far
    for i in range(code.shape[0]):
        for m in range(k):
            out[i, m] = -1
        c = code[i]
        if c < 0:
            continue
        found = 0
        h = head[c]
        steps = min(h, buf)
        for s in range(steps):
            j = ring[c, (h - 1 - s) % buf]
            if card[j] != card[i]:
                out[i, found] = j
                found += 1
                if found == k:
                    break
        ring[c, h % buf] = i
        head[c] = h + 1


_sibwin_clock_kernel = njit(cache=True)(_sibwin_clock_loop)
_sibwin_window_kernel = njit(cache=True)(_sibwin_window_loop)


def _sibwin(stream: pd.DataFrame, cards=None, decks=None) -> pd.DataFrame:
    """The "sibwin" group (formulas in the block above)."""
    n = len(stream)
    out = pd.DataFrame(np.nan, index=stream.index, columns=SIBWIN_COLS, dtype=np.float64)
    if cards is None or n == 0:
        return out
    card = stream["card_id"].to_numpy()
    first = stream["is_first"].to_numpy(bool)
    day = stream["day_offset"].to_numpy(np.float64)
    es = stream["elapsed_seconds"].to_numpy(np.float64)
    pos = np.arange(n)
    prev = pd.Series(pos).groupby(card).shift(1).fillna(0).to_numpy().astype(np.int64)
    clk = np.empty(n, np.float64)
    _sibwin_clock_kernel(prev, es, day, first, clk)
    side = cards.drop_duplicates("card_id").set_index("card_id")
    ccode = pd.factorize(card)[0].astype(np.int64)
    rating = stream["rating"].to_numpy(np.float64)
    dur = np.log1p(stream["duration"].to_numpy(np.float64).clip(min=0))
    fst = first.astype(np.float64)
    el = np.where(first, np.nan, np.log1p(stream["elapsed_days"].to_numpy(np.float64).clip(min=0)))
    for g, pre, fields in (("note", "nw", _NW_FIELDS), ("deck", "dw", _DW_FIELDS)):
        key = side[f"{g}_id"].reindex(card).to_numpy() if f"{g}_id" in side.columns else np.full(n, np.nan)
        known = pd.notna(key)
        codes = np.where(known, pd.factorize(key)[0], -1).astype(np.int64)
        idx = np.empty((n, SIBWIN_K), np.int64)
        _sibwin_window_kernel(codes, ccode, int(codes.max()) + 1 if codes.max() >= 0 else 0,
                              SIBWIN_BUF[g], SIBWIN_K, idx)
        for m in range(SIBWIN_K):
            j = idx[:, m]
            ok = j >= 0
            jj = np.where(ok, j, 0)
            vals = {"r": rating[jj], "ago": np.log1p(np.maximum(clk - clk[jj], 0.0)), "dur": dur[jj],
                    "first": fst[jj], "el": el[jj]}
            for f in fields:
                out[f"{pre}_{f}{m + 1}"] = np.where(ok, vals[f], np.nan)
    return out[SIBWIN_COLS].astype(np.float64)


# ---- registry -------------------------------------------------------------------------------------

GROUPS = {
    "ratios": _ratios,
    "carddepth": _carddepth,
    "tod": _tod,
    "interference": _interference,
    "weekday": _weekday,
    "session": _session,
    "deckrecent": _deckrecent,
    "profile": _profile,
    "siblings": _siblings,
    "lags": _lags,
    "condrates": _condrates,
    "condrates2": _condrates2,
    "sibwin": _sibwin,
}
GROUP_COLUMNS = {
    "ratios": RATIO_COLS,
    "carddepth": CARD_COLS,
    "tod": TOD_COLS,
    "interference": INTERF_COLS,
    "weekday": WEEKDAY_COLS,
    "session": SESSION_COLS,
    "deckrecent": DECK_COLS,
    "profile": PROFILE_COLS,
    "siblings": SIB_COLS,
    "lags": LAG_COLS,
    "condrates": COND_COLS,
    "condrates2": COND2_COLS,
    "sibwin": SIBWIN_COLS,
}


def group_columns(name: str) -> list[str]:
    """Column names produced by group `name`."""
    if name not in GROUP_COLUMNS:
        raise KeyError(f"unknown feature group {name!r}; known: {sorted(GROUPS)}")
    return list(GROUP_COLUMNS[name])


CACHE_VERSION = 1
GROUP_HELPERS = {"ratios": (), "carddepth": (_carddepth_loop,), "tod": (), "interference": (), "weekday": (),
                 "session": (), "deckrecent": (_deck_ewm_loop,),
                 "profile": (_running_moments_loop, _running_moments, _profile_features,
                            _load_profile_centroids),
                 "siblings": (_sib_stream_loop, _note_other_loop),
                 "lags": (_cond_ewm_loop,), "condrates": (_cond_ewm_loop,),
                 "condrates2": (_cond_ewm_loop,), "sibwin": (_sibwin_clock_loop, _sibwin_window_loop)}


def _group_extra(group: str) -> list:
    """Extra key material for a group whose table depends on a file (empty for the others, so their keys do not
    change). For "profile": the sha256 of the centroid file, or "absent"."""
    if group == "profile":
        p = Path(PROFILE_CENTROIDS_PATH)
        digest = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "absent"
        return ["profile_centroids", digest]
    return []   # helper functions each group calls (their source enters its key)


def group_code_hash(group: str) -> str:
    """First 16 hex digits of sha256 over the code that determines one group's table: the group function,
    its columns, the helpers it calls and the review-stream builder. Other groups' code is not included, so
    adding a group does not invalidate the caches of existing groups."""
    if group not in GROUPS:
        raise KeyError(f"unknown feature group {group!r}")
    parts = [CACHE_VERSION, group, repr(GROUP_COLUMNS[group]), inspect.getsource(GROUPS[group]),
             [inspect.getsource(h) for h in GROUP_HELPERS.get(group, ())],
             inspect.getsource(R.review_stream)]
    extra = _group_extra(group)
    if extra:
        parts.append(extra)
    return hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:16]


def _input_stats(data_dir: Path, uid: int) -> dict:
    """Size and mtime_ns of every file the table is built from (None when absent). A rebuilt input
    therefore misses the cache instead of being served stale."""
    files = {
        "revlog": data_dir / "revlogs" / f"user_id={uid}" / "data.parquet",
        "cards": data_dir / "cards" / f"user_id={uid}" / "data.parquet",
        "decks": data_dir / "decks" / f"user_id={uid}" / "data.parquet",
        "seq": data_dir / "seq_cache" / f"u{uid}.npz",
    }
    out = {}
    for k, p in files.items():
        if p.is_file():
            st = p.stat()
            out[k] = [int(st.st_size), int(st.st_mtime_ns)]
        else:
            out[k] = None
    return out


# ---- per-user tables aligned with the base GBDT cache ----------------------------------------------

def _read_side(path: Path):
    """Side table of one user (cards/decks: a directory holding data.parquet). None when absent or empty."""
    p = Path(path) / "data.parquet"
    if not p.is_file():
        return None
    df = pd.read_parquet(p)
    return df if len(df) else None


def user_group_table(uid: int, group: str, data_dir=DATA_DIR, cache_dir=CACHE_DIR) -> np.ndarray:
    """Group `group` for the scored rows of user `uid`, [n_scored, n_cols] float32, in stream order.

    The scored rows are seq_cache/u<uid>.npz review_th[scored]. Raises RuntimeError if one of them is missing
    from the review stream. The result is cached at <cache_dir>/<group>/<group_code_hash>/u<uid>.npz, with the
    sizes and mtimes of its input files stored in the entry; an entry is used only if both still match.
    """
    if group not in GROUPS:
        raise KeyError(f"unknown feature group {group!r}")
    data_dir, cache_dir = Path(data_dir), Path(cache_dir)
    path = cache_dir / group / group_code_hash(group) / f"u{uid}.npz"
    inputs = _input_stats(data_dir, uid)
    if path.is_file():
        with np.load(path) as z:
            if json.loads(str(z["meta"]))["inputs"] == inputs:
                return z["X"]

    raw = pd.read_parquet(data_dir / "revlogs" / f"user_id={uid}" / "data.parquet")
    stream = R.review_stream(raw, MAX_CARD_REVIEWS)
    cards = _read_side(data_dir / "cards" / f"user_id={uid}")
    decks = _read_side(data_dir / "decks" / f"user_id={uid}")
    with np.load(data_dir / "seq_cache" / f"u{uid}.npz") as seq:
        keys = seq["review_th"][seq["scored"].astype(bool)]
    missing = np.setdiff1d(keys, stream.index.to_numpy())
    if missing.size:
        raise RuntimeError(f"user {uid}: scored rows missing from the review stream ({missing[:5]})")

    frame = GROUPS[group](stream, cards, decks)[group_columns(group)]
    X = frame.reindex(keys).to_numpy(np.float32)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, X=X, meta=np.array(json.dumps({"inputs": inputs})))
    os.replace(tmp, path)
    return X


# ---- leak test helper -------------------------------------------------------------------------------

def _rotate_rating(r: np.ndarray) -> np.ndarray:
    return r % 4 + 1                                              # 1->2, 2->3, 3->4, 4->1


def _perturb_from(stream: pd.DataFrame, start: int, outcome_only: bool) -> pd.DataFrame:
    """Copy of stream with rows at positions >= start changed. outcome_only: only rating, y and duration.
    Otherwise every column except card_id (which fixes the stream's structure) is changed: is_first is
    toggled and dt_days shifted as well."""
    s = stream.copy()
    m = np.zeros(len(s), bool)
    m[start:] = True
    rating = s["rating"].to_numpy(np.int64).copy()
    rating[m] = _rotate_rating(rating[m])
    s["rating"] = rating
    s["y"] = (rating >= 2).astype(np.int64)
    dur = s["duration"].to_numpy(np.int64).copy()
    dur[m] += 7777
    s["duration"] = dur
    if not outcome_only:
        first = s["is_first"].to_numpy(bool)
        nf = m & ~first
        el = s["elapsed_days"].to_numpy(np.int64).copy()
        el[nf] += 3
        s["elapsed_days"] = el
        es = s["elapsed_seconds"].to_numpy(np.int64).copy()
        es[nf] += 5000
        s["elapsed_seconds"] = es
        st = s["state"].to_numpy(np.int64).copy()
        st[m] = (st[m] + 1) % 4
        s["state"] = st
        day = s["day_offset"].to_numpy(np.int64).copy()
        day[m] += 1
        s["day_offset"] = day
        isf = s["is_first"].to_numpy(bool).copy()
        isf[m] = ~isf[m]
        s["is_first"] = isf
        dt = s["dt_days"].to_numpy(float).copy()
        dt[m] += 1.0
        s["dt_days"] = dt
    return s


def _append_copies(stream: pd.DataFrame, k: int = 2) -> pd.DataFrame:
    """Stream with k extra reviews appended after the last row (copies of the last rows, new outcome)."""
    tail = stream.iloc[-k:].copy()
    tail["rating"] = _rotate_rating(tail["rating"].to_numpy(np.int64))
    tail["y"] = (tail["rating"] >= 2).astype(np.int64)
    tail["duration"] = tail["duration"] + 999
    tail["elapsed_days"] = tail["elapsed_days"].clip(lower=0)          # copies are second or later reviews
    tail["elapsed_seconds"] = tail["elapsed_seconds"].clip(lower=0)
    tail["is_first"] = False                    # copies of rows whose cards already appear earlier
    tail.index = pd.Index(stream.index.max() + 1 + np.arange(len(tail)), name=stream.index.name)
    return pd.concat([stream, tail])


def assert_past_only(group_fn, stream: pd.DataFrame, cards=None, decks=None, positions=None) -> None:
    """Raise AssertionError unless group_fn(stream) is past-only at the given row positions (default: every row
    of a short stream, else 20 evenly spaced rows). For each position t:
      (a) rows < t are unchanged when every column of rows >= t changes (outcome and timing alike);
      (b) rows <= t are unchanged when only rating/duration (and y) of rows >= t change;
      (c) rows <= t are unchanged when reviews are appended after the end of the stream."""
    n = len(stream)
    if positions is None:
        positions = range(n) if n <= 40 else np.unique(np.linspace(0, n - 1, 20).astype(int))
    base = group_fn(stream, cards, decks)
    assert len(base) == n and base.index.equals(stream.index), "group must return a frame indexed like stream"
    base_app = None
    for t in positions:
        t = int(t)
        s_all = _perturb_from(stream, t, outcome_only=False)
        out_all = group_fn(s_all, cards, decks)
        np.testing.assert_array_equal(base.iloc[:t].to_numpy(), out_all.iloc[:t].to_numpy(),
                                      err_msg=f"(a) row < {t} changed when rows >= {t} changed")

        s_out = _perturb_from(stream, t, outcome_only=True)
        out_out = group_fn(s_out, cards, decks)
        np.testing.assert_array_equal(base.iloc[:t + 1].to_numpy(), out_out.iloc[:t + 1].to_numpy(),
                                      err_msg=f"(b) row <= {t} changed when rating/duration of rows >= {t} changed")

        if base_app is None:
            s_app = _append_copies(stream)
            base_app = group_fn(s_app, cards, decks)
        np.testing.assert_array_equal(base.iloc[:t + 1].to_numpy(), base_app.iloc[:t + 1].to_numpy(),
                                      err_msg=f"(c) row <= {t} changed when reviews were appended")
