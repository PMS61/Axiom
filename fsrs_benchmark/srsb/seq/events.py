"""Per-user event cache for the cheap sequence models (approaches A and B). Plan: docs/superpowers/plans/2026-11-19-cheap-sequence-models.md.

Every review row of a user's stream (run_gbdt.review_stream, rows in review_th order, same-day and first
reviews included as history) becomes one event. Each event has two parts:

  pre  (9 cols, known before the answer of the review): log card gap, log user gap (whole days), is-first,
       is-same-day, review state one-hot. Only fields of the row itself or of earlier rows are used.
  post (7 cols, known after the answer): rating one-hot (4), y = rating >= 2, log duration (capped at 60 s),
       hit-the-cap flag. Models read these only to update their state for later reviews.

Scoring rows are exactly srs-benchmark's loader rows (`ds`): `scored` marks them, `test` marks the
TimeSeriesSplit test rows (R.test_row_mask), `loss` marks scored non-first rows. The meta arrays keep what
R.user_metrics needs. `card`, `note` and `deck` are dense per-user ids (0..k-1); an unknown note or deck
(not in the cards table) is one category of its own.

Guards. check_user() refuses users 1-2000 (already used as test sets) always, and 9000-9999 (the fresh final
test) unless final=True and paper/docs/PREREG-SEQ.md is tracked by git.

Cache. user_events() writes <cache_dir>/u<uid>.npz and reads it back only when its stored meta (schema
version, cfg.max_seq_len, cfg.n_splits, resolved data dir) matches the current run; otherwise it recomputes
and overwrites. Writes go to a temp file in the same directory, then os.replace, so a killed run never leaves
a truncated cache file.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from fsrs_benchmark.srsb import run_gbdt as R
from fsrs_benchmark.srsb.tam import _int_ids, _map_attr


def _read_opt(path: Path, key: str) -> pd.DataFrame | None:
    """One user's side table (cards or decks), or None when it is missing, empty, or lacks its key column.
    Some users have no cards file on the Hub; the download then leaves an empty user_id=N directory, which
    pd.read_parquet reads as a table with no columns. `path` is the user's directory or the parquet file."""
    p = Path(path)
    if p.is_dir():
        p = p / "data.parquet"
    if not p.is_file():
        return None
    df = pd.read_parquet(p)
    return df if len(df) and key in df.columns else None

REPO = Path(__file__).resolve().parents[3]
PREREG = "paper/docs/PREREG-SEQ.md"
SCHEMA_VERSION = 1                  # bump when the arrays or their meaning change
META_KEY = "_meta"
PRE_COLS = ["log_card_gap_days", "log_user_gap_days", "is_first", "same_day", "st0", "st1", "st2", "st3", "st4"]
POST_COLS = ["r1", "r2", "r3", "r4", "y", "log_dur_s", "dur_capped"]
DUR_CAP_MS = 60000
LEAK_LO, LEAK_HI = 1, 2000          # already used as test sets: always refused
FINAL_LO, FINAL_HI = 9000, 9999     # fresh final test: only with final=True and a tracked pre-registration

_CTX: dict = {}
_PREREG: dict = {}


def _prereg_committed() -> bool:
    """True when the pre-registration file is in HEAD (committed, not merely staged). Cached per process
    and per repository root."""
    key = str(REPO)
    if key not in _PREREG:
        try:
            r = subprocess.run(["git", "cat-file", "-e", f"HEAD:{PREREG}"], cwd=REPO,
                               capture_output=True, check=False)
            _PREREG[key] = r.returncode == 0
        except OSError:
            _PREREG[key] = False
    return _PREREG[key]


def check_user(uid: int, final: bool = False) -> None:
    """Raise ValueError if the user may not be used. Called before any data is read."""
    uid = int(uid)
    if LEAK_LO <= uid <= LEAK_HI:
        raise ValueError(f"user {uid} is in 1-2000 (already used as a test set) and must not be used")
    if FINAL_LO <= uid <= FINAL_HI and not (final and _prereg_committed()):
        raise ValueError(f"user {uid} is in the final test range 9000-9999: needs final=True and a "
                         f"committed {PREREG}")


def _ctx(data_dir: Path):
    """srs-benchmark Config and UserDataLoader for one data directory (built once per process)."""
    key = str(Path(data_dir).resolve())
    if key not in _CTX:
        R._init_worker(str(data_dir))
        _CTX[key] = (R._W["cfg"], R._W["loader"])
    return _CTX[key]


def _dense(ids: np.ndarray) -> np.ndarray:
    """Dense int64 0..k-1 per distinct value (the value -1 for unknown is one category)."""
    return np.unique(np.asarray(ids, np.int64), return_inverse=True)[1].astype(np.int64).reshape(-1)


def events_from_raw(raw: pd.DataFrame, ds: pd.DataFrame | None, cfg, cards: pd.DataFrame | None = None,
                    decks: pd.DataFrame | None = None) -> dict:
    """Event arrays for one user's whole review stream. ds: srs-benchmark's scored rows (UserDataLoader
    output) or None (then no row is scored). Labels and review ids must agree with the stream."""
    st = R.review_stream(raw, cfg.max_seq_len * 2)
    n = len(st)
    card_raw = st["card_id"].to_numpy(np.int64)
    rating = st["rating"].to_numpy(np.int64)
    state = st["state"].to_numpy(np.int64).clip(0, 4)
    day = st["day_offset"].to_numpy(np.int64)
    dur = st["duration"].to_numpy(float)
    secs = st["elapsed_seconds"].to_numpy(float)
    elapsed_days = st["elapsed_days"].to_numpy(np.int64)
    first = st["is_first"].to_numpy(bool)

    deck_raw = _int_ids(_map_attr(card_raw, cards, "card_id", "deck_id"))
    note_raw = _int_ids(_map_attr(card_raw, cards, "card_id", "note_id"))

    # pre: what is known before the answer
    ok_secs = ~first & (secs >= 0)
    log_card_gap = np.where(ok_secs, np.log1p(np.clip(secs, 0, None) / 86400.0), 0.0)
    gap_user = np.zeros(n, np.float64)
    if n > 1:
        gap_user[1:] = np.clip(np.diff(day).astype(np.float64), 0, None)
    same_day = ~first & (elapsed_days == 0)
    state_oh = np.eye(5, dtype=np.float32)[state]
    pre = np.column_stack([log_card_gap, np.log1p(gap_user), first, same_day, state_oh]).astype(np.float32)

    # post: known after the answer only
    rating_oh = np.eye(4, dtype=np.float32)[rating - 1]
    y = (rating >= 2).astype(np.int8)
    log_dur = np.log1p(np.clip(dur, 0, DUR_CAP_MS) / 1000.0)
    dur_capped = dur >= DUR_CAP_MS
    post = np.column_stack([rating_oh, y, log_dur, dur_capped]).astype(np.float32)

    scored = np.zeros(n, bool)
    test = np.zeros(n, bool)
    meta_gap = np.zeros(n, np.float64)
    meta_i = np.zeros(n, np.float64)
    meta_rmse = np.zeros(n, np.float64)
    review_th = st.index.to_numpy(np.int64)
    if ds is not None:
        keys = ds["review_th"].to_numpy(np.int64)
        pos = np.searchsorted(review_th, keys)
        if (pos >= n).any() or not np.array_equal(review_th[pos], keys):
            raise RuntimeError("scored rows missing from the review stream")
        if not np.array_equal(y[pos].astype(np.int64), ds["y"].to_numpy(np.int64)):
            raise RuntimeError("labels differ between the review stream and srs-benchmark")
        scored[pos] = True
        test[pos[R.test_row_mask(len(ds), cfg.n_splits)]] = True
        meta_gap[pos] = ds["elapsed_days"].to_numpy(np.float64)
        meta_i[pos] = ds["i"].to_numpy(np.float64)
        meta_rmse[pos] = ds["rmse_bins_lapse"].to_numpy(np.float64)

    return dict(
        card=_dense(card_raw), note=_dense(note_raw), deck=_dense(deck_raw),
        pre=pre, post=post, y=y, scored=scored, loss=scored & ~first, test=test,
        meta_gap=meta_gap, meta_i=meta_i, meta_rmse=meta_rmse, review_th=review_th,
    )


def _cache_meta(cfg, data_dir: Path) -> dict:
    return dict(schema=SCHEMA_VERSION, max_seq_len=int(cfg.max_seq_len), n_splits=int(cfg.n_splits),
                data_dir=str(Path(data_dir).resolve()))


def _read_cache(path: Path, meta: dict) -> dict | None:
    """The cached arrays if the stored meta equals `meta`, else None (missing, stale or unreadable)."""
    if not path.exists():
        return None
    try:
        with np.load(path) as z:
            if META_KEY not in z.files or json.loads(str(z[META_KEY].item())) != meta:
                return None
            return {k: z[k] for k in z.files if k != META_KEY}
    except (OSError, ValueError):
        return None


def _write_cache_atomic(path: Path, arrays: dict) -> None:
    """Write to a temp file in the same directory, then rename over `path` (never a half-written file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def has_cache(uid: int, data_dir, cache_dir, final: bool = False) -> bool:
    """True when <cache_dir>/u<uid>.npz exists with meta matching this cfg and data dir (user_events would hit
    it without reading raw data). Runs the user guard first; a refused user raises ValueError."""
    check_user(uid, final)
    if cache_dir is None:
        return False
    cfg, _ = _ctx(Path(data_dir))
    return _read_cache(Path(cache_dir) / f"u{int(uid)}.npz", _cache_meta(cfg, Path(data_dir))) is not None


def user_events(uid: int, data_dir, cache_dir=None, final: bool = False) -> dict:
    """Event arrays for one local user (see events_from_raw). With cache_dir, reads or writes
    <cache_dir>/u<uid>.npz, reused only when its meta matches this cfg and data dir. The guard runs first,
    so refused users never reach the cache."""
    check_user(uid, final)
    data_dir = Path(data_dir)
    cfg, loader = _ctx(data_dir)
    path = Path(cache_dir) / f"u{uid}.npz" if cache_dir is not None else None
    meta = _cache_meta(cfg, data_dir)
    if path is not None:
        hit = _read_cache(path, meta)
        if hit is not None:
            return hit
    ds = loader.load_user_data(uid)
    raw = pd.read_parquet(data_dir / "revlogs" / f"user_id={uid}")
    cards = _read_opt(data_dir / "cards" / f"user_id={uid}", "card_id")
    decks = _read_opt(data_dir / "decks" / f"user_id={uid}", "deck_id")
    ev = events_from_raw(raw, ds, cfg, cards, decks)
    if path is not None:
        _write_cache_atomic(path, {**ev, META_KEY: np.array(json.dumps(meta))})
    return ev
