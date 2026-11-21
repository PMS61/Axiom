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
    pos = stream.index.get_indexer(keys)
    return mega_frame(stream, cards, None, names).to_numpy()[pos]
