"""Score RWKV input ablations: LogLoss_w of each ablated run vs the unablated run on the same users and rows,
with the paired user-bootstrap 99% CI (positive diff = RWKV is worse without that input = the input carries
information). Reads results/srsb_rwkv/abl_<name>/u<uid>.npz and preds_val/u<uid>.npz.

Usage: .venv/bin/python -m fsrs_benchmark.srsb.rwkv_re.ablate_score [--root results/srsb_rwkv]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fsrs_benchmark.srsb import grade_target as GT


def per_user(d: Path) -> dict:
    out = {}
    for f in sorted(d.glob("u*.npz")):
        z = np.load(f)
        p, y = np.clip(z["p"], 1e-6, 1 - 1e-6), z["y"]
        out[int(f.stem[1:])] = dict(size=len(y), rt=z["review_th"],
                                    metrics=dict(LogLoss=float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/srsb_rwkv")
    a = ap.parse_args(argv)
    root = Path(a.root)
    base = per_user(root / "preds_val")
    users = [int(x) for x in (root / "ablation_users.txt").read_text().split(",")]
    lines = ["| ablation | users | LogLoss_w base | LogLoss_w ablated | diff [99% CI] |", "|---|---|---|---|---|"]
    res = {}
    for d in sorted(root.glob("abl_*")):
        if not d.is_dir():
            continue
        ab = per_user(d)
        common = [u for u in users if u in ab and u in base]
        for u in common:
            if not np.array_equal(ab[u]["rt"], base[u]["rt"]):
                raise RuntimeError(f"{d.name} user {u}: rows differ from the unablated run")
        if not common:
            continue
        b = {u: base[u] for u in common}
        x = {u: ab[u] for u in common}
        w = np.array([b[u]["size"] for u in common], float)
        f = lambda t: float(np.sum(w * np.array([t[u]["metrics"]["LogLoss"] for u in common])) / w.sum())
        pb = GT.paired_boot(b, x)
        res[d.name[4:]] = dict(users=len(common), base=f(b), ablated=f(x), **pb)
        lines.append(f"| {d.name[4:]} | {len(common)} | {f(b):.4f} | {f(x):.4f} | "
                     f"{pb['diff']:+.4f} [{pb['lo']:+.4f}, {pb['hi']:+.4f}] |")
    (root / "ablations.md").write_text("\n".join(lines) + "\n")
    (root / "ablations.json").write_text(json.dumps(res, indent=1))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
