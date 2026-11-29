"""Per-review RWKV-Instant (RWKV-P) predictions from the published srs-benchmark checkpoint, RNN mode (CPU/GPU).

Uses srs-benchmark's own RNNProcess (rwkv/run_as_rnn.py) unchanged: for each review it first makes the
"immediate" prediction without the rating/duration (RWKV-P), then feeds the full row. Scores the benchmark test rows
of our seq event cache (test mask, stream review_th). Checkpoint choice keeps RWKV out-of-sample:
users 1-4999 -> RWKV_trained_on_5000_10000.pth, users 5000-10000 -> RWKV_trained_on_101_4999.pth.

Usage: .venv/bin/python -m fsrs_benchmark.srsb.rwkv_re.predict --users 8052 --out results/srsb_rwkv/preds
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SRSB = Path(__file__).resolve().parents[3] / "external" / "srs-benchmark"


def checkpoint_for(uid: int) -> Path:
    name = "RWKV_trained_on_5000_10000.pth" if uid < 5000 else "RWKV_trained_on_101_4999.pth"
    return SRSB / "pretrain" / name


def user_frame(data: Path, uid: int) -> pd.DataFrame:
    df = pd.read_parquet(data / "revlogs" / f"user_id={uid}")
    df = df.reset_index(drop=True)
    cards = pd.read_parquet(data / "cards" / f"user_id={uid}")
    decks = pd.read_parquet(data / "decks" / f"user_id={uid}")
    cards = cards.drop(columns=[c for c in ("user_id",) if c in cards.columns])
    decks = decks.drop(columns=[c for c in ("user_id", "parent_id") if c in decks.columns])
    n = len(df)
    df = df.merge(cards, on="card_id", how="left", validate="many_to_one")
    df = df.merge(decks, on="deck_id", how="left", validate="many_to_one")
    assert len(df) == n
    df["review_th"] = range(1, n + 1)
    return df


@torch.inference_mode()
def predict_user(uid: int, data: Path, device="cpu", want: set | None = None, log=print) -> dict:
    """{review_th: p_recall (RWKV-P immediate)} for every review (or only review_ths in `want`, though the
    stream is always processed in full because the state needs every row)."""
    sys.path.insert(0, str(SRSB))
    from rwkv.run_as_rnn import RNNProcess
    df = user_frame(data, uid)
    rnn = RNNProcess(path=checkpoint_for(uid), device=torch.device(device), dtype=torch.float32)
    out, t0 = {}, time.time()
    for i, row in df.iterrows():
        rt = int(row["review_th"])
        # As srs-benchmark's run_as_rnn: an immediate prediction on EVERY row (it may draw random ID codes, so
        # skipping rows would change them), then the full row updates the state.
        imm = row.copy().drop(labels=["rating", "duration"])
        p = float(rnn.imm_predict(imm).item())          # imm_predict returns 1 - p(Again)
        if want is None or rt in want:
            out[rt] = p
        rnn.process_row(row)
        if (i + 1) % 2000 == 0:
            log(f"  user {uid}: {i + 1}/{len(df)} rows, {(i + 1) / (time.time() - t0):.1f} rows/s")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", required=True)
    ap.add_argument("--data", default="data/anki10k")
    ap.add_argument("--seq_cache", default="data/anki10k/seq_cache")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from fsrs_benchmark.srsb.seq.run import parse_ids
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for uid in parse_ids(a.users):
        with np.load(Path(a.seq_cache) / f"u{uid}.npz") as z:
            rt, test, y = z["review_th"], z["test"], z["y"]
        want = set(int(x) for x in rt[test])
        t0 = time.time()
        pred = predict_user(uid, Path(a.data), a.device, want)
        p = np.array([pred[int(r)] for r in rt[test]])
        yy = y[test].astype(float)
        pc = np.clip(p, 1e-6, 1 - 1e-6)
        ll = float(-np.mean(yy * np.log(pc) + (1 - yy) * np.log1p(-pc)))
        np.savez(out / f"u{uid}.npz", review_th=rt[test], p=p, y=yy)
        print(json.dumps({"user": uid, "n_test": int(test.sum()), "logloss": round(ll, 5),
                          "seconds": round(time.time() - t0, 1)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
