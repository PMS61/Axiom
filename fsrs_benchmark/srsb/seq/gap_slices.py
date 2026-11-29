"""Where does the sequence model beat the GBDT? Per-review log-loss difference on validation test rows, by slices.

For each validation user (8001-8100) and test row: d = LL(GBDT) - LL(seq). Rows are grouped by quantile bins of
GBDT features; for each feature the table shows the share of the total gain that falls in each bin, and the mean
gain per row. A feature whose bins concentrate the gain marks the situation where the sequence model has
information the features miss. Analysis only (no model is chosen here).

Usage: .venv/bin/python -m fsrs_benchmark.srsb.seq.gap_slices --seq results/srsb_seq/v12/a_M.jsonl.preds.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fsrs_benchmark.srsb import grade_target as GT
from fsrs_benchmark.srsb import val_plus as V


def main(argv=None) -> int:
    import lightgbm as lgb
    ap = argparse.ArgumentParser()
    ap.add_argument("--gbdt", default="results/srsb_grade/binary.model.txt")
    ap.add_argument("--seq", required=True)
    ap.add_argument("--data", default="data/anki10k")
    ap.add_argument("--out", default="results/srsb_seq/gap_slices")
    ap.add_argument("--bins", type=int, default=5)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    cols = json.loads(GT.FINAL_RUN_INFO.read_text())["features"]
    b = lgb.Booster(model_file=a.gbdt)
    s = np.load(a.seq)
    frames = []
    for u in range(8001, 8101):
        t = GT.load_user(u, data, V.cache_dir_for(data), Path("data/anki10k/seq_cache"), cols)
        m = t["test"]
        if not m.any() or str(u) not in s.files:
            continue
        pg = np.clip(b.predict(t["X"][m]), 1e-6, 1 - 1e-6)
        ps = np.clip(s[str(u)], 1e-6, 1 - 1e-6)
        y = t["y"][m]
        ll = lambda p: -(y * np.log(p) + (1 - y) * np.log1p(-p))
        df = pd.DataFrame(t["X"][m], columns=cols)
        df["d"] = ll(pg) - ll(ps)
        df["user"] = u
        df["grade"] = t["grade"][m]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    tot = df["d"].sum()
    lines = [f"# Where {Path(a.seq).name} beats the GBDT (validation 8001-8100, {len(df)} test rows)\n",
             f"Mean gain per row (GBDT LL - seq LL): {df['d'].mean():+.5f} (positive = sequence model better)\n",
             "Per feature: mean gain per row in each quantile bin (Q1 low .. Q5 high); spread = max - min.\n",
             "| feature | " + " | ".join(f"Q{i + 1}" for i in range(a.bins)) + " | spread |", "|---" * (a.bins + 2) + "|"]
    rows = []
    for c in cols:
        x = df[c]
        if x.nunique() < 2:
            continue
        q = pd.qcut(x.rank(method="first"), a.bins, labels=False)
        means = [df["d"][q == k].mean() for k in range(a.bins)]
        rows.append((max(means) - min(means), c, means))
    for spread, c, means in sorted(rows, reverse=True)[:25]:
        lines.append(f"| {c} | " + " | ".join(f"{v:+.4f}" for v in means) + f" | {spread:.4f} |")
    g = df.groupby("grade")["d"].agg(["mean", "size"])
    lines.append("\nBy the grade of the scored review (1 = Again): " +
                 ", ".join(f"g{k}: {r['mean']:+.4f} ({int(r['size'])} rows)" for k, r in g.iterrows()))
    pu = df.groupby("user")["d"].mean()
    lines.append(f"\nUsers where the sequence model is better: {(pu > 0).sum()} of {len(pu)}")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
