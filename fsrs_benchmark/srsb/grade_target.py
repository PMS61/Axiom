"""Does training on the 4 grades (Again / Hard / Good / Easy) beat training on recalled-or-not?

Same 78 features, train users (2001-2300) and LightGBM settings as the final GBDT; validation users 8001-8100
(never test users). Two targets, fitted on exactly the same rows:

  binary : y = grade > 1 (what the final model does), objective binary.
  grade4 : the grade itself, objective multiclass (4 classes); p(recall) = 1 - p(Again).

Both are scored on the benchmark's binary target (same test rows as the published models). Early stopping for
both uses the BINARY log loss of p(recall) on the fixed 10% holdout of train users, so the comparison is on the
metric that matters. Grade labels come from the seq event cache (seq/events.py), aligned to the GBDT feature
cache rows and checked against its labels.

Usage: .venv/bin/python -m fsrs_benchmark.srsb.grade_target --max_train_rows 4000000 --out results/srsb_grade
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fsrs_benchmark.models import gbdt as G
from fsrs_benchmark.srsb import compare as C
from fsrs_benchmark.srsb import run_gbdt as R
from fsrs_benchmark.srsb import val_plus as V
from fsrs_benchmark.srsb.seq import events as E
from fsrs_benchmark.srsb.seq.run import parse_ids

FINAL_RUN_INFO = Path("results/srsb_beat/final/gbdt_test1000.jsonl.run_info.json")


def load_user(uid: int, data_dir: Path, feat_cache: Path, seq_cache: Path, cols: list[str]) -> dict:
    """GBDT features (scored rows, ds order), binary y, grade 1-4, test mask and meta for one user."""
    with np.load(feat_cache / f"u{uid}.npz") as z:
        X_all, y, test = z["X"], z["y"].astype(np.int64), z["test"]
        meta = pd.DataFrame({k: z["meta_" + k] for k in V.META_COLS})
    idx = [V.ALL_COLS.index(c) for c in cols]
    ev = E.user_events(uid, data_dir, seq_cache)
    grade = ev["post"][ev["scored"], :4].argmax(axis=1).astype(np.int64) + 1
    if len(grade) != len(y) or not np.array_equal((grade > 1).astype(np.int64), y):
        raise RuntimeError(f"user {uid}: grade labels do not line up with the GBDT feature cache")
    return dict(X=X_all[:, idx], y=y, grade=grade, test=test, meta=meta)


def quotas(counts: dict[int, int], cap: int | None) -> dict[int, int]:
    total = sum(counts.values())
    if cap is None or total <= cap:
        return dict(counts)
    return {u: max(1, int(n * cap / total)) for u, n in counts.items()}


def binary_logloss_of(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, G.P_CLIP, 1 - G.P_CLIP)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def fit(kind: str, Xf, yf, gf, Xh, yh, gh, params: dict, names, max_rounds: int, patience: int):
    """Fit one variant; early stopping on the holdout's binary log loss of p(recall)."""
    import lightgbm as lgb
    if kind == "binary":
        p = dict(params, objective="binary", metric="binary_logloss")
        dtr = lgb.Dataset(Xf, yf, feature_name=names, free_raw_data=False)
        dva = lgb.Dataset(Xh, yh, reference=dtr)
        b = lgb.train(p, dtr, max_rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(patience, verbose=False)])
    else:
        p = dict(params, objective="multiclass", num_class=4, metric="None")
        dtr = lgb.Dataset(Xf, gf - 1, feature_name=names, free_raw_data=False)
        dva = lgb.Dataset(Xh, gh - 1, reference=dtr)

        def recall_ll(preds, data):
            pr = preds.reshape(len(yh), 4) if preds.ndim == 1 else preds
            return "recall_logloss", binary_logloss_of(1.0 - pr[:, 0], yh), False

        b = lgb.train(p, dtr, max_rounds, valid_sets=[dva], feval=recall_ll,
                      callbacks=[lgb.early_stopping(patience, verbose=False)])
    return b


def p_recall(kind: str, booster, X) -> np.ndarray:
    pr = booster.predict(X, num_iteration=booster.best_iteration)
    p = pr if kind == "binary" else 1.0 - pr[:, 0]
    return np.clip(p, G.P_CLIP, 1 - G.P_CLIP)


def paired_boot(a: dict, b: dict, n_boot=1000, seed=0, ci=0.99) -> dict:
    """Size-weighted LogLoss of b minus a over common users, with a user-cluster bootstrap CI."""
    users = sorted(set(a) & set(b))
    w = np.array([a[u]["size"] for u in users], float)
    la = np.array([a[u]["metrics"]["LogLoss"] for u in users])
    lb = np.array([b[u]["metrics"]["LogLoss"] for u in users])
    d = float(np.sum(w * (lb - la)) / w.sum())
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(users), len(users))
        bs.append(np.sum(w[i] * (lb[i] - la[i])) / w[i].sum())
    lo, hi = np.quantile(bs, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return dict(diff=round(d, 5), lo=round(float(lo), 5), hi=round(float(hi), 5), n_users=len(users),
                wins_b=int(np.sum(lb < la)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/anki10k")
    ap.add_argument("--train_users", default="2001-2300")
    ap.add_argument("--eval_users", default="8001-8100")
    ap.add_argument("--seq_cache", default="data/anki10k/seq_cache")
    ap.add_argument("--max_train_rows", type=int, default=4_000_000)
    ap.add_argument("--max_rounds", type=int, default=10000)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--variants", default="binary,grade4")
    ap.add_argument("--out", default="results/srsb_grade")
    a = ap.parse_args(argv)
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data_dir = Path(a.data)
    feat_cache = V.cache_dir_for(data_dir)
    ri = json.loads(FINAL_RUN_INFO.read_text())
    cols, params = list(ri["features"]), dict(ri["params"])
    train_ids, eval_ids = parse_ids(a.train_users), parse_ids(a.eval_users)
    V.check_users(train_ids, eval_ids)

    tables = {u: load_user(u, data_dir, feat_cache, Path(a.seq_cache), cols) for u in train_ids}
    hold = set(R.holdout_users(sorted(tables)))
    q = quotas({u: len(t["y"]) for u, t in tables.items()}, a.max_train_rows)
    parts = {"fit": [], "hold": []}
    for u in sorted(tables):
        t = tables[u]
        rng = np.random.default_rng(u)
        keep = np.sort(rng.choice(len(t["y"]), q[u], replace=False)) if q[u] < len(t["y"]) else np.arange(len(t["y"]))
        parts["hold" if u in hold else "fit"].append((t["X"][keep], t["y"][keep], t["grade"][keep]))
    Xf, yf, gf = (np.concatenate(z) for z in zip(*parts["fit"]))
    Xh, yh, gh = (np.concatenate(z) for z in zip(*parts["hold"]))
    del tables
    grade_share = {int(k): round(float(np.mean(gf == k)), 4) for k in (1, 2, 3, 4)}
    print(f"fit rows {len(yf)}, holdout rows {len(yh)}, grade shares {grade_share}", flush=True)

    evals = {u: load_user(u, data_dir, feat_cache, Path(a.seq_cache), cols) for u in eval_ids}
    results, summary = {}, dict(fit_rows=int(len(yf)), hold_rows=int(len(yh)), grade_share=grade_share,
                                params=params, features=len(cols), variants={})
    for kind in a.variants.split(","):
        ts = time.time()
        b = fit(kind, Xf, yf, gf, Xh, yh, gh, params, cols, a.max_rounds, a.patience)
        lines = {}
        for u, t in evals.items():
            m = t["test"]
            if not m.any():
                continue
            p = p_recall(kind, b, t["X"][m])
            lines[u] = {"metrics": R.user_metrics(t["y"][m].astype(float), p, t["meta"][m].reset_index(drop=True)),
                        "user": int(u), "size": int(m.sum())}
        path = out / f"{kind}.jsonl"
        path.write_text("".join(json.dumps(lines[u]) + "\n" for u in sorted(lines)))
        b.save_model(str(out / f"{kind}.model.txt"))
        try:
            cmp = C.compare(path)
        except Exception as e:
            cmp = {"error": str(e)}
        results[kind] = lines
        summary["variants"][kind] = dict(best_iter=int(b.best_iteration), minutes=round((time.time() - ts) / 60, 1),
                                         holdout_recall_logloss=binary_logloss_of(p_recall(kind, b, Xh), yh),
                                         compare=cmp)
        print(kind, json.dumps(summary["variants"][kind], default=str)[:1500], flush=True)
    if "binary" in results and "grade4" in results:
        summary["grade4_minus_binary"] = paired_boot(results["binary"], results["grade4"])
        print("grade4 - binary:", summary["grade4_minus_binary"], flush=True)
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
