"""Align exported RWKV-P per-review predictions (u<uid>.npz keyed by review_th) to our validation test rows.

Writes one npz {str(uid): p over the user's test rows in our order} -- the format gap_slices.py --seq reads -- for
users whose RWKV test rows equal ours exactly (checked: same review_th set and same labels). Prints per-user
LogLoss of RWKV and of the GBDT (results/srsb_grade/binary.model.txt) on those rows plus the paired bootstrap.

Usage: .venv/bin/python -m fsrs_benchmark.srsb.rwkv_re.align --preds results/srsb_rwkv/preds_val \
          --out results/srsb_rwkv/rwkv_val.preds.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fsrs_benchmark.srsb import grade_target as GT
from fsrs_benchmark.srsb import val_plus as V
from fsrs_benchmark.srsb.seq import events as E


def ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def main(argv=None) -> int:
    import lightgbm as lgb
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="results/srsb_rwkv/preds_val")
    ap.add_argument("--out", default="results/srsb_rwkv/rwkv_val.preds.npz")
    ap.add_argument("--gbdt", default="results/srsb_grade/binary.model.txt")
    ap.add_argument("--data", default="data/anki10k")
    a = ap.parse_args(argv)
    data, seqc = Path(a.data), Path("data/anki10k/seq_cache")
    cols = json.loads(GT.FINAL_RUN_INFO.read_text())["features"]
    b = lgb.Booster(model_file=a.gbdt)
    st = json.loads(Path(a.preds, "status.json").read_text())
    out, rw, gb = {}, {}, {}
    for u in sorted(int(k) for k, v in st.items() if v == "ok"):
        if not 8001 <= u <= 8100:
            raise ValueError("validation users only")
        ev = E.user_events(u, data, seqc)
        t = GT.load_user(u, data, V.cache_dir_for(data), seqc, cols)
        m = t["test"]
        rt = ev["review_th"][ev["scored"]][m]
        r = np.load(Path(a.preds, f"u{u}.npz"))
        pos = {int(k): i for i, k in enumerate(r["review_th"])}
        if len(pos) != len(rt) or any(int(k) not in pos for k in rt):
            print(f"user {u}: test rows differ, skipped")
            continue
        i = np.array([pos[int(k)] for k in rt])
        y = t["y"][m]
        if not np.array_equal(r["y"][i].astype(np.int64), y):
            raise RuntimeError(f"user {u}: labels differ")
        p = r["p"][i]
        out[str(u)] = p
        pg = b.predict(t["X"][m])
        rw[u] = dict(size=len(y), metrics=dict(LogLoss=ll(p, y)))
        gb[u] = dict(size=len(y), metrics=dict(LogLoss=ll(pg, y)))
    np.savez(a.out, **out)
    w = np.array([rw[u]["size"] for u in rw], float)
    f = lambda d: float(np.sum(w * np.array([d[u]["metrics"]["LogLoss"] for u in rw])) / w.sum())
    res = dict(n_users=len(rw), n_rows=int(w.sum()), rwkv_LL_w=round(f(rw), 4), gbdt_LL_w=round(f(gb), 4),
               rwkv_minus_gbdt=GT.paired_boot(gb, rw))
    Path(a.out + ".summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
