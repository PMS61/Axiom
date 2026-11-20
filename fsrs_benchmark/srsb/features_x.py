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


# ---- registry -------------------------------------------------------------------------------------

GROUPS = {
    "ratios": _ratios,
    "carddepth": _carddepth,
    "tod": _tod,
    "interference": _interference,
    "weekday": _weekday,
    "session": _session,
    "deckrecent": _deckrecent,
}
GROUP_COLUMNS = {
    "ratios": RATIO_COLS,
    "carddepth": CARD_COLS,
    "tod": TOD_COLS,
    "interference": INTERF_COLS,
    "weekday": WEEKDAY_COLS,
    "session": SESSION_COLS,
    "deckrecent": DECK_COLS,
}


def group_columns(name: str) -> list[str]:
    """Column names produced by group `name`."""
    if name not in GROUP_COLUMNS:
        raise KeyError(f"unknown feature group {name!r}; known: {sorted(GROUPS)}")
    return list(GROUP_COLUMNS[name])


CACHE_VERSION = 1
GROUP_HELPERS = {"ratios": (), "carddepth": (_carddepth_loop,), "tod": (), "interference": (), "weekday": (),
                 "session": (), "deckrecent": (_deck_ewm_loop,)}   # helper functions each group calls (their source enters its key)


def group_code_hash(group: str) -> str:
    """First 16 hex digits of sha256 over the code that determines one group's table: the group function,
    its columns, the helpers it calls and the review-stream builder. Other groups' code is not included, so
    adding a group does not invalidate the caches of existing groups."""
    if group not in GROUPS:
        raise KeyError(f"unknown feature group {group!r}")
    parts = [CACHE_VERSION, group, repr(GROUP_COLUMNS[group]), inspect.getsource(GROUPS[group]),
             [inspect.getsource(h) for h in GROUP_HELPERS.get(group, ())],
             inspect.getsource(R.review_stream)]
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
