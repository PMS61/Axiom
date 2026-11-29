"""MEGA feature generator: ~1000 keyed recall / grade EWMs, computed on the fly (too many columns to cache).

Generalises features_x "lags"/"condrates" (keyed recall EWMs were rank 1-3 of all features). Every column is an
EWM (or a count) over the user's EARLIER rows (all rows, first reviews included) that share a key with row t,
where the key is a tuple of pre-answer attributes of row t:

  pr   card's previous rating (0 = none, 1-4)          pr2  the rating before that (0 = none)
  eb   floor(log2(1 + elapsed_days)) capped 15; 16 on a first review
  nb   card's earlier review count bucket 0,1,2,3-4,5-8,9+ -> 0..5
  lb   card's earlier failures (rating 1) capped 3     st   state of row t (0-3)
  fr   card's first rating (0 on its first review)     pos  user's earlier rows today: 0, 1-9, 10-49, 50+ -> 0..3
  dow  (day_offset - first day_offset) mod 7          deck card's deck (factorized; unknown -> its own code)
  rb   clip(round(log2((1+el)/(1+el of prev))), -4, 4) + 4; 9 when the card has < 2 earlier reviews
  gapb days since the user's previous study day: none, 1, 2-3, 4-7, 8+ -> 0..4
  sk   card's success streak ending at its previous review, capped 4 (0 if none / previous failed)
  hb   card's earlier rating-2 count capped 2

Targets: y (rating > 1), hard (rating == 2), easy (rating == 4). Row t reads the key state before row t updates it.
Column name: m_<attrs joined by _>_<target>_a<alpha*100>, counts m_<attrs>_n (log1p of earlier rows with the key).
Specs: singles x {y,hard,easy} x alpha {.02,.1,.3}; pairs x y x {.02,.1,.3}; pairs x {hard,easy} x .05;
pairs count; triples x y x .05.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from fsrs_benchmark.srsb import features_x as FX
from fsrs_benchmark.srsb import run_gbdt as R

ATTRS = ["pr", "pr2", "eb", "nb", "lb", "st", "fr", "pos", "dow", "deck", "rb", "gapb", "sk", "hb"]
TARGETS = ["y", "hard", "easy"]


def specs() -> list[tuple[str, tuple, str, float]]:
    """(name, attrs, target, alpha); alpha < 0 = count column."""
    out = []
    for a in ATTRS:
        for t in TARGETS:
            for al in (0.02, 0.1, 0.3):
                out.append(((a,), t, al))
    for pair in combinations(ATTRS, 2):
        for al in (0.02, 0.1, 0.3):
            out.append((pair, "y", al))
        for t in ("hard", "easy"):
            out.append((pair, t, 0.05))
        out.append((pair, "n", -1.0))
    for tri in combinations(ATTRS, 3):
        out.append((tri, "y", 0.05))
    res = []
    for attrs, t, al in out:
        base = "m_" + "_".join(attrs)
        name = f"{base}_n" if al < 0 else f"{base}_{t}_a{int(round(al * 100)):02d}"
        res.append((name, attrs, t, al))
    return res


SPECS = specs()
NAMES = [s[0] for s in SPECS]


@njit(cache=True)
def _keyed(code, target, n_codes, alpha, out):
    """EWM (alpha > 0) or log1p count (alpha < 0) per code; row i reads the state before updating it."""
    ewm = np.zeros(n_codes, np.float64)
    cnt = np.zeros(n_codes, np.int64)
    for i in range(code.shape[0]):
        c = code[i]
        if alpha < 0:
            out[i] = np.log1p(cnt[c])
        else:
            out[i] = ewm[c] if cnt[c] > 0 else np.nan
            ewm[c] = target[i] if cnt[c] == 0 else alpha * target[i] + (1.0 - alpha) * ewm[c]
        cnt[c] += 1


def attributes(stream: pd.DataFrame, cards: pd.DataFrame | None) -> dict[str, np.ndarray]:
    """The 14 pre-answer attributes (int64, >= 0) of every stream row."""
    n = len(stream)
    card = stream["card_id"].to_numpy()
    first = stream["is_first"].to_numpy(bool)
    rating = stream["rating"].astype(np.float64)
    y = stream["y"].to_numpy(np.int64)
    day = stream["day_offset"].to_numpy(np.int64)
    el = stream["elapsed_days"].astype(np.float64).clip(lower=0).where(~first).fillna(0).to_numpy()
    gr = rating.groupby(card)
    A = {}
    A["pr"] = gr.shift(1).fillna(0).to_numpy().astype(np.int64)
    A["pr2"] = gr.shift(2).fillna(0).to_numpy().astype(np.int64)
    A["eb"] = np.where(first, 16, np.minimum(np.floor(np.log2(1.0 + el)), 15)).astype(np.int64)
    nbef = pd.Series(np.ones(n)).groupby(card).cumsum().to_numpy() - 1
    A["nb"] = np.select([nbef < 1, nbef < 2, nbef < 3, nbef < 5, nbef < 9], [0, 1, 2, 3, 4], 5).astype(np.int64)
    fail = (rating == 1).astype(np.float64)
    A["lb"] = np.minimum(fail.groupby(card).cumsum().to_numpy() - fail.to_numpy(), 3).astype(np.int64)
    A["st"] = np.clip(stream["state"].to_numpy(np.int64), 0, 3)
    A["fr"] = np.where(first, 0, gr.transform("first").to_numpy()).astype(np.int64)
    today = pd.Series(np.arange(n)).groupby(day).cumcount().to_numpy()
    A["pos"] = np.select([today == 0, today < 10, today < 50], [0, 1, 2], 3).astype(np.int64)
    A["dow"] = ((day - (day.min() if n else 0)) % 7).astype(np.int64)
    if cards is not None:
        side = cards.drop_duplicates("card_id").set_index("card_id")
        deck = side["deck_id"].reindex(card)
        codes = pd.factorize(deck)[0]                         # -1 for unknown
        A["deck"] = np.where(codes < 0, codes.max() + 1, codes).astype(np.int64)
    else:
        A["deck"] = np.zeros(n, np.int64)
    prev_el = pd.Series(el).groupby(card).shift(1).to_numpy()
    rb = np.clip(np.round(np.log2((1.0 + el) / (1.0 + np.nan_to_num(prev_el)))), -4, 4) + 4
    A["rb"] = np.where(nbef >= 2, rb, 9).astype(np.int64)
    dser = pd.Series(day.astype(np.float64))
    prev_day = dser.shift(1)
    gap = (dser - prev_day.where(dser != prev_day).ffill()).to_numpy()
    A["gapb"] = np.select([np.isnan(gap), gap <= 1, gap <= 3, gap <= 7], [0, 1, 2, 3], 4).astype(np.int64)
    ys = pd.Series(y)
    block = (ys == 0).astype(np.int64).groupby(card).cumsum()
    after = np.where(y == 1, pd.Series(np.zeros(n)).groupby([card, block.to_numpy()]).cumcount().to_numpy()
                     + (block.to_numpy() == 0), 0)
    A["sk"] = np.minimum(pd.Series(after).groupby(card).shift(1).fillna(0).to_numpy(), 4).astype(np.int64)
    hard = (rating == 2).astype(np.float64)
    A["hb"] = np.minimum(hard.groupby(card).cumsum().to_numpy() - hard.to_numpy(), 2).astype(np.int64)
    return A


def _combine(A: dict, attrs: tuple) -> tuple[np.ndarray, int]:
    code = np.zeros(len(A[attrs[0]]), np.int64)
    size = 1
    for a in attrs:
        v = A[a]
        k = int(v.max()) + 1 if len(v) else 1
        code = code * k + v
        size *= k
    if size > 4_000_000:
        code = pd.factorize(code)[0].astype(np.int64)
        size = int(code.max()) + 1 if len(code) else 1
    return code, max(size, 1)


def mega_frame(stream: pd.DataFrame, cards=None, decks=None, names=None) -> pd.DataFrame:
    """All (or the named) MEGA columns for every stream row, float32, indexed like `stream`."""
    sel = SPECS if names is None else [s for s in SPECS if s[0] in set(names)]
    A = attributes(stream, cards)
    rating = stream["rating"].to_numpy(np.int64)
    T = {"y": (rating > 1).astype(np.float64), "hard": (rating == 2).astype(np.float64),
         "easy": (rating == 4).astype(np.float64), "n": np.zeros(len(stream))}
    out = np.empty((len(stream), len(sel)), np.float32)
    col = np.empty(len(stream), np.float64)
    for j, (name, attrs, t, al) in enumerate(sel):
        code, size = _combine(A, attrs)
        _keyed(code, T[t], size, al, col)
        out[:, j] = col
    return pd.DataFrame(out, index=stream.index, columns=[s[0] for s in sel])


def user_mega(uid: int, data_dir: Path, names=None) -> np.ndarray:
    """MEGA columns for the scored rows of user uid (stream order, same rows as the base cache), float32."""
    data_dir = Path(data_dir)
    raw = pd.read_parquet(data_dir / "revlogs" / f"user_id={uid}" / "data.parquet")
    stream = R.review_stream(raw, FX.MAX_CARD_REVIEWS)
    cards = FX._read_side(data_dir / "cards" / f"user_id={uid}")
    with np.load(data_dir / "seq_cache" / f"u{uid}.npz") as seq:
        keys = seq["review_th"][seq["scored"].astype(bool)]
    missing = np.setdiff1d(keys, stream.index.to_numpy())
    if missing.size:
        raise RuntimeError(f"user {uid}: scored rows missing from the review stream ({missing[:5]})")
    decks = FX._read_side(data_dir / "decks" / f"user_id={uid}")
    pos = stream.index.get_indexer(keys)
    names = list(NAMES) if names is None else list(names)
    n1 = [c for c in names if c in _N1]
    n2 = [c for c in names if c in _N2]
    parts = {}
    if n1:
        f = mega_frame(stream, cards, None, n1)
        parts.update({c: f[c].to_numpy() for c in f.columns})
    if n2:
        f = mega2_frame(stream, cards, decks, n2)
        parts.update({c: f[c].to_numpy() for c in f.columns})
    return np.column_stack([parts[c][pos] for c in names]).astype(np.float32)


# ---- MEGA2: what the RWKV ablations say carries its edge (ids +0.015, secs +0.008, state, duration) -----------
#
# Extra pre-answer attributes (all from rows < t plus what is shown before the answer of t):
#   note  the card's note (factorized; a card without a note is its own note)   preset  deck -> preset_id
#   sb    elapsed_seconds of t in minutes, floor(log2(1 + es/60)) + 1 capped 21; 0 on a first review
#   db    the card's previous answer time: 1 + min(floor(log2(1 + duration_s)), 7); 0 if none
#   ntd   another card of the note reviewed earlier today: 0 no, 1 yes and recalled, 2 yes and forgotten
#   ngap  clock time since the last review of ANOTHER card of the note: none, <10 min, <1 h, <1 d, <7 d, more
#   ugap  clock time since the user's previous review: first, <10 s, <30 s, <2 min, <10 min, <1 h, <1 d, more
# The clock: clk(t) = max(clk(t-1), day_offset(t) * 86400, clk(card's previous review) + es(t)); a first review
# happens at clk(t-1) (or at the day start). Continuous clock columns (log1p seconds):
#   k_since_user, k_since_note_other, k_since_deck, k_note_other_y (y of that sibling review, NaN if none)
ATTRS2 = ["note", "preset", "sb", "db", "ntd", "ngap", "ugap"]
CORE = ["pr", "eb", "nb", "lb", "st", "sk", "fr"]
CLOCK_COLS = ["k_since_user", "k_since_note_other", "k_since_deck", "k_note_other_y"]


def specs2() -> list[tuple[str, tuple, str, float]]:
    out = []
    for a in ATTRS2:
        for al in (0.02, 0.1, 0.3):
            out.append(((a,), "y", al))
    for a in ATTRS2:
        for c in CORE:
            out.append(((c, a), "y", 0.05))
            out.append(((c, a), "y", 0.2))
    for pair in combinations(ATTRS2, 2):
        out.append((pair, "y", 0.05))
    for g in ("note", "deck", "preset"):
        for pair in combinations(CORE, 2):
            out.append(((*pair, g), "y", 0.05))
    for pair in (("pr", "st"), ("pr", "eb"), ("st", "eb")):
        out.append(((*pair, "sb"), "y", 0.05))
    res = []
    for attrs, t, al in out:
        res.append((f"m2_{'_'.join(attrs)}_{t}_a{int(round(al * 100)):02d}", attrs, t, al))
    return res


SPECS2 = specs2()
NAMES2 = [s[0] for s in SPECS2] + CLOCK_COLS


@njit(cache=True)
def _clock_loop(prev, es, day, card_first, out):
    for i in range(prev.shape[0]):
        base = out[i - 1] if i > 0 else 0.0
        t = max(base, day[i] * 86400.0)
        if not card_first[i] and es[i] >= 0:
            t = max(t, out[prev[i]] + es[i])
        out[i] = t


@njit(cache=True)
def _note_other_clock(ncode, card, clk, y, day, n_codes, o_time, o_y, o_day):
    """Per note: the most recent earlier review of a DIFFERENT card (time, y, day); NaN / -1 if none."""
    l_card = np.full(n_codes, -1, np.int64)
    l_t = np.zeros(n_codes); l_y = np.zeros(n_codes); l_d = np.zeros(n_codes, np.int64)
    a_t = np.full(n_codes, np.nan); a_y = np.full(n_codes, np.nan); a_d = np.full(n_codes, -1, np.int64)
    for i in range(ncode.shape[0]):
        n = ncode[i]
        if l_card[n] >= 0 and l_card[n] != card[i]:
            o_time[i] = l_t[n]; o_y[i] = l_y[n]; o_day[i] = l_d[n]
        else:
            o_time[i] = a_t[n]; o_y[i] = a_y[n]; o_day[i] = a_d[n]
        if l_card[n] >= 0 and l_card[n] != card[i]:
            a_t[n] = l_t[n]; a_y[n] = l_y[n]; a_d[n] = l_d[n]
        l_card[n] = card[i]; l_t[n] = clk[i]; l_y[n] = y[i]; l_d[n] = day[i]


def _bucket(v: np.ndarray, edges) -> np.ndarray:
    """0 for NaN, else 1 + number of edges <= v."""
    out = np.zeros(len(v), np.int64)
    ok = ~np.isnan(v)
    out[ok] = 1 + np.searchsorted(np.asarray(edges, float), v[ok], side="right")
    return out


def attributes2(stream: pd.DataFrame, cards, decks, A: dict) -> tuple[dict, dict]:
    """The MEGA2 attributes (added to A) and the continuous clock columns."""
    n = len(stream)
    card = stream["card_id"].to_numpy()
    first = stream["is_first"].to_numpy(bool)
    y = stream["y"].to_numpy(np.float64)
    day = stream["day_offset"].to_numpy(np.int64)
    es = stream["elapsed_seconds"].to_numpy(np.float64)
    dur = stream["duration"].to_numpy(np.float64)
    pos = np.arange(n)
    prev = pd.Series(pos).groupby(card).shift(1).fillna(0).to_numpy().astype(np.int64)
    clk = np.empty(n, np.float64)
    _clock_loop(prev, es, day, first, clk)
    if cards is not None:
        side = cards.drop_duplicates("card_id").set_index("card_id")
        note = side["note_id"].reindex(card).to_numpy()
        deck = side["deck_id"].reindex(card)
    else:
        note = np.full(n, np.nan); deck = pd.Series(np.full(n, np.nan))
    nk = pd.notna(note)
    ncode = np.where(nk, pd.factorize(note)[0], -1)
    ccode = pd.factorize(card)[0]
    ncode = np.where(nk, ncode, ncode.max() + 1 + ccode).astype(np.int64)
    A["note"] = ncode
    if decks is not None and cards is not None:
        pres = decks.drop_duplicates("deck_id").set_index("deck_id")["preset_id"].reindex(deck.to_numpy()).to_numpy()
        pc = pd.factorize(pres)[0]
        A["preset"] = np.where(pc < 0, pc.max() + 1, pc).astype(np.int64)
    else:
        A["preset"] = np.zeros(n, np.int64)
    A["sb"] = np.where(first | (es < 0), 0, np.minimum(np.floor(np.log2(1 + np.maximum(es, 0) / 60.0)) + 1, 21)).astype(np.int64)
    pdur = pd.Series(dur).groupby(card).shift(1).to_numpy()
    A["db"] = np.where(np.isnan(pdur), 0, 1 + np.minimum(np.floor(np.log2(1 + np.nan_to_num(pdur) / 1000.0)), 7)).astype(np.int64)
    o_t = np.empty(n); o_y = np.empty(n); o_d = np.empty(n, np.int64)
    _note_other_clock(ncode, ccode.astype(np.int64), clk, y, day, int(ncode.max()) + 1 if n else 1, o_t, o_y, o_d)
    today = (o_d == day)
    A["ntd"] = np.where(today, np.where(o_y > 0.5, 1, 2), 0).astype(np.int64)
    gap_n = clk - o_t
    A["ngap"] = _bucket(gap_n, [600, 3600, 86400, 7 * 86400])
    gap_u = np.concatenate([[np.nan], np.diff(clk)])
    A["ugap"] = _bucket(gap_u, [10, 30, 120, 600, 3600, 86400])
    dcode = A["deck"]
    last_deck = pd.Series(clk).groupby(dcode).shift(1).to_numpy()
    C = {"k_since_user": np.log1p(gap_u), "k_since_note_other": np.log1p(gap_n),
         "k_since_deck": np.log1p(clk - last_deck), "k_note_other_y": o_y}
    return A, C


def mega2_frame(stream: pd.DataFrame, cards=None, decks=None, names=None) -> pd.DataFrame:
    """All (or the named) MEGA2 columns for every stream row, float32."""
    want = set(NAMES2 if names is None else names)
    sel = [s for s in SPECS2 if s[0] in want]
    A, C = attributes2(stream, cards, decks, attributes(stream, cards))
    rating = stream["rating"].to_numpy(np.int64)
    yv = (rating > 1).astype(np.float64)
    cols = [s[0] for s in sel] + [c for c in CLOCK_COLS if c in want]
    out = np.empty((len(stream), len(cols)), np.float32)
    col = np.empty(len(stream), np.float64)
    for j, (name, attrs, t, al) in enumerate(sel):
        code, size = _combine(A, attrs)
        _keyed(code, yv, size, al, col)
        out[:, j] = col
    for k, c in enumerate([c for c in CLOCK_COLS if c in want]):
        out[:, len(sel) + k] = C[c]
    return pd.DataFrame(out, index=stream.index, columns=cols)


_N1, _N2 = set(NAMES), set(NAMES2)
ALL_NAMES = NAMES + NAMES2
