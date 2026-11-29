"""Live features and CPU timing for the cheap sequence models (Task 6).

LiveFeatures computes the same pre and post features as events.events_from_raw, one review at a time, from only
what is known at that point: pre_row before the answer, post_row after it (post_row also commits the review to the
per-card and per-user state). Reviews are filtered like srs-benchmark's review_stream: invalid ratings are
dropped, and a card stops after max_card_reviews (= cfg.max_seq_len * 2) reviews.

time_per_review times the live loop for one user on one thread at batch size 1: pre_row, model.step, post_row,
model.update (no gradients). The model needs card indices; note and deck indices are fixed at 0 (only the optional
note and deck slots read them, so the timing is a little optimistic when those switches are on).

CLI: python -m fsrs_benchmark.srsb.seq.speed --model_path <model file> --users 8001-8010 [--max_rows N]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fsrs_benchmark.srsb.seq import events as E
from fsrs_benchmark.srsb.seq import run as RUN

N_PRE = len(E.PRE_COLS)
N_POST = len(E.POST_COLS)
RATINGS = (1, 2, 3, 4)


def rows_from_raw(raw: pd.DataFrame) -> list[tuple]:
    """Raw review rows in file order, as the plain tuples LiveFeatures reads:
    (card_id, rating, elapsed_days, day_offset, state, duration, elapsed_seconds)."""
    cols = ["card_id", "rating", "elapsed_days", "day_offset", "state", "duration", "elapsed_seconds"]
    return [tuple(int(v) for v in r) for r in raw[cols].itertuples(index=False, name=None)]


class LiveFeatures:
    def __init__(self, max_card_reviews: int):
        self.max_card_reviews = int(max_card_reviews)
        self.card_count: dict[int, int] = {}
        self.card_index: dict[int, int] = {}
        self.prev_day: int | None = None

    def accept(self, row) -> bool:
        """True if srs-benchmark's review stream keeps this row (valid rating, under the card cap)."""
        return row[1] in RATINGS and self.card_count.get(row[0], 0) < self.max_card_reviews

    def index(self, card: int) -> int:
        """Dense card index in order of first appearance (the model's state table row)."""
        return self.card_index.setdefault(card, len(self.card_index))

    def pre_row(self, row) -> np.ndarray:
        card, _, elapsed_days, day, state, _, secs = row
        first = self.card_count.get(card, 0) == 0
        out = np.zeros(N_PRE, np.float32)
        if not first and secs >= 0:
            out[0] = math.log1p(secs / 86400.0)
        if self.prev_day is not None:
            out[1] = math.log1p(max(day - self.prev_day, 0))
        out[2] = float(first)
        out[3] = float((not first) and elapsed_days == 0)
        out[4 + min(max(state, 0), 4)] = 1.0
        return out

    def post_row(self, row) -> np.ndarray:
        card, rating, _, day, _, dur, _ = row
        out = np.zeros(N_POST, np.float32)
        out[rating - 1] = 1.0
        out[4] = float(rating >= 2)
        out[5] = math.log1p(min(max(dur, 0), E.DUR_CAP_MS) / 1000.0)
        out[6] = float(dur >= E.DUR_CAP_MS)
        self.card_count[card] = self.card_count.get(card, 0) + 1
        self.prev_day = day
        return out


def time_per_review_stats(model, rows: list[tuple], max_card_reviews: int, n_cards: int, n_warm: int = 200) -> dict:
    """Milliseconds per kept review of the live loop (features + step + update), one thread, batch 1:
    {"median_ms", "p90_ms", "n"}. The first n_warm reviews are not counted (when there are more than n_warm + 1)."""
    model.eval()
    lf = LiveFeatures(max_card_reviews)
    state = model.init_state(1, max(1, n_cards), 1, 1, "cpu")
    zero = torch.zeros(1, dtype=torch.long)
    active = torch.ones(1, dtype=torch.bool)
    times = []
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.no_grad():
            for row in rows:
                if not lf.accept(row):
                    continue
                t0 = time.perf_counter_ns()
                pre = torch.as_tensor(lf.pre_row(row)).unsqueeze(0)
                card = torch.tensor([lf.index(row[0])], dtype=torch.long)
                post = torch.as_tensor(lf.post_row(row)).unsqueeze(0)
                model.step(state, pre, card, zero, zero)
                state = model.update(state, pre, post, card, zero, zero, active)
                times.append(time.perf_counter_ns() - t0)
    finally:
        torch.set_num_threads(threads)
    if not times:
        raise ValueError("no reviews survive the stream filter; nothing to time")
    counted = np.asarray(times[n_warm:] if len(times) > n_warm + 1 else times, dtype=np.float64) / 1e6
    return {"median_ms": float(np.median(counted)), "p90_ms": float(np.percentile(counted, 90)),
            "n": int(counted.size)}


def time_per_review(model, rows: list[tuple], max_card_reviews: int, n_cards: int, n_warm: int = 200) -> float:
    """Median milliseconds per kept review (see time_per_review_stats)."""
    return time_per_review_stats(model, rows, max_card_reviews, n_cards, n_warm)["median_ms"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Params and live CPU ms/review for a saved seq model.")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--users", required=True, help="ids, e.g. 8001-8010 or a file")
    ap.add_argument("--data", default=str(E.REPO / "data" / "anki10k"))
    ap.add_argument("--max_rows", type=int, default=None, help="only the first N raw rows per user (quick runs)")
    ap.add_argument("--n_warm", type=int, default=200)
    args = ap.parse_args(argv)

    ids = RUN.parse_ids(args.users)
    for u in ids:
        E.check_user(u)
    data_dir = Path(args.data)
    model, meta = RUN.load_model(args.model_path)
    cfg, _ = E._ctx(data_dir)
    missing = RUN.missing_users(ids, data_dir)
    if missing:
        raise SystemExit(f"revlogs missing for {len(missing)} users, first 10: {missing[:10]}")
    n_params = RUN.n_params(model)
    print(f"model {meta['kind']} size {meta['size']} switches {meta.get('switches', {})}: {n_params} params")
    per_user = {}
    for u in ids:
        raw = pd.read_parquet(data_dir / "revlogs" / f"user_id={u}")
        if args.max_rows is not None:
            raw = raw.iloc[: args.max_rows]
        rows = rows_from_raw(raw)
        st = time_per_review_stats(model, rows, cfg.max_seq_len * 2, raw["card_id"].nunique(), args.n_warm)
        per_user[u] = st
        print(f"user {u}: {len(rows)} raw rows, {st['n']} timed reviews, median {st['median_ms']:.4f} ms/review, "
              f"p90 {st['p90_ms']:.4f} ms/review", flush=True)
    med = float(np.median([st["median_ms"] for st in per_user.values()]))
    p90 = float(np.median([st["p90_ms"] for st in per_user.values()]))
    print(f"over users (median of per-user values): median {med:.4f} ms/review, p90 {p90:.4f} ms/review "
          "(1 thread, batch 1, live features included)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
