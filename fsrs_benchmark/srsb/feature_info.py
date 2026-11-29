"""Information-theory audit of the 78 GBDT features (relevance, redundancy, mRMR, and what a small set loses).

On a seeded row sample of the train users (2001-2300, never test users):
  relevance   I(f; y) in nats, quantile-binned (32 bins, NaN its own bin), and as a share of H(y);
  redundancy  normalized pairwise MI  I(f; g) / min(H(f), H(g)) on 16-bin codes;
  clusters    features grouped where normalized MI >= 0.5 (average linkage);
  mRMR        greedy order maximizing I(f; y) - mean_{s in chosen} I(f; s)  (MID criterion);
  loss        GBDT (final settings) on the top-k mRMR features, k in {5, 10, 20, 40, 78}, scored on validation
              users 8001-8100 (weighted log loss), to show how many features carry the information.
Also reports H(y), and the GBDT's validation log loss as an upper bound on H(y | features) per scored review.

Usage: .venv/bin/python -m fsrs_benchmark.srsb.feature_info --out results/srsb_grade/feature_info
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fsrs_benchmark.srsb import grade_target as GT
from fsrs_benchmark.srsb import run_gbdt as R
from fsrs_benchmark.srsb import val_plus as V
from fsrs_benchmark.srsb.seq.run import parse_ids


def codes(x: np.ndarray, bins: int) -> np.ndarray:
    """Quantile bin codes 1..bins; NaN -> 0."""
    out = np.zeros(len(x), np.int64)
    ok = np.isfinite(x)
    if ok.sum() == 0:
        return out
    qs = np.unique(np.quantile(x[ok], np.linspace(0, 1, bins + 1)[1:-1]))
    out[ok] = np.searchsorted(qs, x[ok], side="right") + 1
    return out


def entropy(c: np.ndarray) -> float:
    p = np.bincount(c) / len(c)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def mutual_info(a: np.ndarray, b: np.ndarray) -> float:
    ka = a.max() + 1
    joint = np.bincount(a * (b.max() + 1) + b)
    pj = joint[joint > 0] / len(a)
    return entropy(a) + entropy(b) + float((pj * np.log(pj)).sum())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/anki10k")
    ap.add_argument("--train_users", default="2001-2300")
    ap.add_argument("--eval_users", default="8001-8100")
    ap.add_argument("--rows_per_user", type=int, default=3000)
    ap.add_argument("--fit_rows", type=int, default=2_000_000)
    ap.add_argument("--ks", default="5,10,20,40,78")
    ap.add_argument("--out", default="results/srsb_grade/feature_info")
    a = ap.parse_args(argv)
    import lightgbm as lgb
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    ri = json.loads(GT.FINAL_RUN_INFO.read_text())
    cols, params = list(ri["features"]), dict(ri["params"])
    idx = [V.ALL_COLS.index(c) for c in cols]
    fc = V.cache_dir_for(data)

    def table(u):
        with np.load(fc / f"u{u}.npz") as z:
            return z["X"][:, idx], z["y"].astype(np.int64), z["test"], pd.DataFrame({k: z["meta_" + k] for k in V.META_COLS})

    train_ids, eval_ids = parse_ids(a.train_users), parse_ids(a.eval_users)
    V.check_users(train_ids, eval_ids)
    # sample for the information measures
    Xs, ys = [], []
    for u in train_ids:
        X, y, _, _ = table(u)
        k = np.random.default_rng(u).choice(len(y), min(len(y), a.rows_per_user), replace=False)
        Xs.append(X[k]); ys.append(y[k])
    X, y = np.concatenate(Xs), np.concatenate(ys)
    Hy = entropy(y)
    c32 = [codes(X[:, j], 32) for j in range(len(cols))]
    c16 = [codes(X[:, j], 16) for j in range(len(cols))]
    rel = np.array([mutual_info(c, y) for c in c32])
    H16 = np.array([entropy(c) for c in c16])
    n = len(cols)
    mi = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            mi[i, j] = mi[j, i] = mutual_info(c16[i], c16[j])
    nmi = mi / np.maximum(np.minimum.outer(H16, H16), 1e-12)
    np.fill_diagonal(nmi, 1.0)
    # clusters (average linkage on 1 - nmi)
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    lab = fcluster(linkage(squareform(1 - nmi, checks=False), "average"), t=0.5, criterion="distance")
    clusters = {}
    for c, l in zip(cols, lab):
        clusters.setdefault(int(l), []).append(c)
    # mRMR (MID)
    chosen, left = [], list(range(n))
    while left:
        def score(j):
            return rel[j] - (np.mean([mi[j, s] for s in chosen]) if chosen else 0.0)
        j = max(left, key=score)
        chosen.append(j); left.remove(j)
    order = [cols[j] for j in chosen]
    print(f"H(y) = {Hy:.4f} nats on {len(y)} sampled rows; top relevance:", flush=True)
    for j in np.argsort(-rel)[:15]:
        print(f"  {cols[j]:22s} I = {rel[j]:.4f} ({rel[j] / Hy:.1%} of H(y))", flush=True)
    print("mRMR order (first 20):", order[:20], flush=True)
    print(f"{len(clusters)} redundancy clusters (nmi >= 0.5); multi-member:",
          {k: v for k, v in clusters.items() if len(v) > 1}, flush=True)

    # how much do the top-k mRMR features carry? (GBDT on fit rows, scored on validation)
    hold = set(R.holdout_users(train_ids))
    parts = {"fit": [], "hold": []}
    tot = sum(len(table(u)[1]) for u in train_ids)
    for u in train_ids:
        Xu, yu, _, _ = table(u)
        q = max(1, int(len(yu) * a.fit_rows / tot))
        k = np.sort(np.random.default_rng(u + 7).choice(len(yu), min(q, len(yu)), replace=False))
        parts["hold" if u in hold else "fit"].append((Xu[k], yu[k]))
    Xf, yf = (np.concatenate(z) for z in zip(*parts["fit"]))
    Xh, yh = (np.concatenate(z) for z in zip(*parts["hold"]))
    evals = [table(u) for u in eval_ids]
    res_k = {}
    for kk in [int(x) for x in a.ks.split(",")]:
        sel = [cols.index(c) for c in order[:kk]]
        dtr = lgb.Dataset(Xf[:, sel], yf, feature_name=[cols[j] for j in sel], free_raw_data=False)
        dva = lgb.Dataset(Xh[:, sel], yh, reference=dtr)
        b = lgb.train(dict(params, objective="binary", metric="binary_logloss"), dtr, 10000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        tot_ll = tot_n = 0.0
        for Xe, ye, te, _ in evals:
            if not te.any():
                continue
            p = np.clip(b.predict(Xe[te][:, sel], num_iteration=b.best_iteration), 1e-6, 1 - 1e-6)
            yy = ye[te]
            tot_ll += -np.sum(yy * np.log(p) + (1 - yy) * np.log1p(-p)); tot_n += len(yy)
        res_k[kk] = dict(val_logloss_w=round(tot_ll / tot_n, 5), best_iter=int(b.best_iteration))
        print(f"top-{kk} mRMR features: validation log loss {tot_ll / tot_n:.5f} (iters {b.best_iteration})", flush=True)
    summary = dict(H_y=Hy, n_rows=int(len(y)), relevance={c: round(float(r), 5) for c, r in zip(cols, rel)},
                   mrmr_order=order, clusters=clusters, topk=res_k, fit_rows=int(len(yf)),
                   note="val log loss = row-weighted over 8001-8100 test rows = size-weighted user mean")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    pd.DataFrame(nmi, index=cols, columns=cols).round(3).to_csv(out / "nmi.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
