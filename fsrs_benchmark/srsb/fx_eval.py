"""Evaluate feature groups (features_x) on top of the base GBDT (plan task 1.2).

Two LightGBM models are trained on the same rows: BASE on the 78 base features, NEW on the 78 plus the columns
of the requested groups. Both use the final GBDT settings (run_info of gbdt_test1000), binary objective and early
stopping on the fixed 10% holdout of the train users. Both are scored on the validation users' test rows (the
base cache's test mask). The output has per-user jsonl for both, a summary.json with the weighted log loss and
AUC_w (compare.compare), the paired user-bootstrap difference new - base (negative = better), best iterations and
the LightGBM gain of each new column with its rank among all columns.

Group tables come from features_x.user_group_table, computed first in a spawn pool (--workers) and cached.

Usage (from the repo root):
  .venv/bin/python -m fsrs_benchmark.srsb.fx_eval --groups ratios --out results/srsb_fx/ratios \
      [--train_users 2001-2300] [--eval_users 8001-8100] [--max_train_rows 4000000] [--workers 4] \
      [--base_cache results/srsb_fx/base] [--save_preds]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import time
from pathlib import Path

import numpy as np

from fsrs_benchmark.srsb import compare as C
from fsrs_benchmark.srsb import features_x as FX
from fsrs_benchmark.srsb import grade_target as GT
from fsrs_benchmark.srsb import run_gbdt as R
from fsrs_benchmark.srsb import val_plus as V
from fsrs_benchmark.srsb.seq.run import parse_ids

FINAL_RUN_INFO = GT.FINAL_RUN_INFO
NAME_BASE, NAME_NEW = "base", "new"


def _warm(task) -> int:
    """Compute and cache every requested group for one user (runs in a pool worker)."""
    uid, groups, data_dir, fx_cache = task
    for g in groups:
        FX.user_group_table(uid, g, data_dir=Path(data_dir), cache_dir=Path(fx_cache))
    return uid


def warm_cache(uids, groups, data_dir: Path, fx_cache: Path, workers: int) -> None:
    tasks = [(u, tuple(groups), str(data_dir), str(fx_cache)) for u in uids]
    if workers <= 1 or len(tasks) < 2:
        for t in tasks:
            _warm(t)
        return
    with mp.get_context("spawn").Pool(workers) as pool:
        for _ in pool.imap_unordered(_warm, tasks, chunksize=1):
            pass


def _user(uid: int, cols, groups, data_dir: Path, feat_cache: Path, seq_cache: Path, fx_cache: Path) -> dict:
    """grade_target.load_user plus the group columns: X = base 78 (cols order), Xn = base + groups."""
    t = GT.load_user(uid, data_dir, feat_cache, seq_cache, cols)
    if groups:
        G = np.hstack([FX.user_group_table(uid, g, data_dir=data_dir, cache_dir=fx_cache) for g in groups])
        if len(G) != len(t["y"]):
            raise RuntimeError(f"user {uid}: group rows {len(G)} != base rows {len(t['y'])}")
        t["Xn"] = np.hstack([t["X"], G]).astype(np.float32)
    else:
        t["Xn"] = t["X"]
    del t["X"]
    return t


def run(groups, train_ids, eval_ids, out: Path, data_dir: Path, seq_cache: Path, fx_cache: Path,
        max_train_rows: int, max_rounds: int, patience: int, workers: int, base_cache: Path | None,
        base_groups=(), save_preds: bool = False) -> dict:
    train_ids, eval_ids = sorted(train_ids), sorted(eval_ids)
    _guard_users(train_ids, eval_ids)                 # before anything is read or written
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    feat_cache = V.cache_dir_for(data_dir)
    ri = json.loads(FINAL_RUN_INFO.read_text())
    cols, params = list(ri["features"]), dict(ri["params"])
    cols78 = list(cols)
    base_groups = list(base_groups)
    if set(base_groups) & set(groups):
        raise ValueError(f"a group is in both --base_groups and --groups: {set(base_groups) & set(groups)}")
    cols = cols + [c for g in base_groups for c in FX.group_columns(g)]   # BASE = 78 (+ base groups)
    all_groups = base_groups + list(groups)
    NB = len(cols)
    new_names = [c for g in groups for c in FX.group_columns(g)]
    if len(set(new_names)) != len(new_names) or set(new_names) & set(cols) or len(set(cols)) != len(cols):
        raise ValueError(f"group column names collide: {new_names}")
    warm_cache(train_ids + eval_ids, all_groups, data_dir, fx_cache, workers)

    # row counts from the base cache only, then the same seeded per-user sample as grade_target
    counts = {}
    for u in train_ids:
        with np.load(feat_cache / f"u{u}.npz") as z:
            counts[u] = len(z["y"])
    q = GT.quotas(counts, max_train_rows)
    hold = set(R.holdout_users(train_ids))
    parts = {"fit": [], "hold": []}
    for u in train_ids:
        t = _user(u, cols78, all_groups, data_dir, feat_cache, seq_cache, fx_cache)
        n = len(t["y"])
        rng = np.random.default_rng(u)
        keep = np.sort(rng.choice(n, q[u], replace=False)) if q[u] < n else np.arange(n)
        parts["hold" if u in hold else "fit"].append((t["Xn"][keep], t["y"][keep]))
        del t
    Xf, yf = (np.concatenate(z) for z in zip(*parts["fit"]))
    Xh, yh = (np.concatenate(z) for z in zip(*parts["hold"]))
    del parts
    print(f"fit rows {len(yf)}, holdout rows {len(yh)}, base features {NB}, new columns {len(new_names)}",
          flush=True)

    summary = dict(groups=list(groups), base_groups=base_groups, new_columns=new_names, train_users=train_ids, eval_users=eval_ids,
                   max_train_rows=max_train_rows, max_rounds=max_rounds, patience=patience, features=cols,
                   params=params, feat_cache=feat_cache.name,
                   fit_rows=int(len(yf)), hold_rows=int(len(yh)))

    # BASE: reuse a previous run's base model and scores when the settings match
    base_reused = False
    if base_cache is not None and (base_cache / f"{NAME_BASE}.jsonl").is_file() \
            and (base_cache / "summary.json").is_file():
        prev = json.loads((base_cache / "summary.json").read_text())
        keys = ("max_train_rows", "train_users", "eval_users", "features", "max_rounds", "patience", "params",
                "feat_cache", "base_groups")
        if all(prev.get(k) == summary[k] for k in keys):
            base_reused = True
            if base_cache.resolve() != out.resolve():
                shutil.copyfile(base_cache / f"{NAME_BASE}.jsonl", out / f"{NAME_BASE}.jsonl")
            base_best = prev["base"]["best_iter"]
            print(f"base reused from {base_cache}", flush=True)
    if not base_reused:
        b_base, base_best = _fit(Xf[:, :NB], yf, Xh[:, :NB], yh, cols, params, max_rounds, patience)

    b_new, new_best = _fit(Xf, yf, Xh, yh, cols + new_names, params, max_rounds, patience)
    del Xf, yf, Xh, yh

    base_lines, new_lines, new_preds = {}, {}, {}
    for u in eval_ids:
        t = _user(u, cols78, all_groups, data_dir, feat_cache, seq_cache, fx_cache)
        m = t["test"]
        if not m.any():
            continue
        yt = t["y"][m].astype(np.float64)
        meta = t["meta"][m].reset_index(drop=True)
        if not base_reused:
            p = GT.p_recall("binary", b_base, t["Xn"][m][:, :NB])
            base_lines[u] = {"metrics": R.user_metrics(yt, p, meta), "user": int(u), "size": int(m.sum())}
        p = GT.p_recall("binary", b_new, t["Xn"][m])
        new_preds[u] = p
        new_lines[u] = {"metrics": R.user_metrics(yt, p, meta), "user": int(u), "size": int(m.sum())}
        del t
    if base_reused:
        base_lines = {int(json.loads(x)["user"]): json.loads(x) for x in
                      (out / f"{NAME_BASE}.jsonl").read_text().splitlines() if x.strip()}
    else:
        _write_lines(out / f"{NAME_BASE}.jsonl", base_lines)
    _write_lines(out / f"{NAME_NEW}.jsonl", new_lines)
    if save_preds:                          # p of the NEW model on each eval user's test rows (GT.load_user order)
        np.savez(out / f"{NAME_NEW}.preds.npz", **{str(u): new_preds[u] for u in sorted(new_preds)})

    summary["base"] = dict(reused=base_reused, best_iter=int(base_best), compare=_cmp(out / f"{NAME_BASE}.jsonl"))
    summary["new"] = dict(best_iter=int(new_best), compare=_cmp(out / f"{NAME_NEW}.jsonl"))
    summary["new_minus_base"] = GT.paired_boot(base_lines, new_lines)
    gain = b_new.feature_importance("gain")
    names = b_new.feature_name()
    order = np.argsort(-gain, kind="stable")
    rank = {names[i]: int(r + 1) for r, i in enumerate(order)}
    summary["gain_new"] = {c: float(gain[names.index(c)]) for c in new_names}
    summary["gain_rank_new"] = {c: rank[c] for c in new_names}
    summary["n_columns"] = len(names)
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    _print(summary)
    return summary


def _guard_users(train_ids, eval_ids) -> None:
    """Plan rules for this task: train users 2001-8000, eval users 8001-8100 (validation); never 1-2000 or >= 9000."""
    if len(train_ids) < 2:
        raise ValueError(f"need at least 2 train users (one for the holdout), got {len(train_ids)}")
    bad = [u for u in train_ids if not 2001 <= u <= 8000]
    if bad:
        raise ValueError(f"train users must be in 2001-8000, got {bad[:10]}")
    bad = [u for u in eval_ids if not 8001 <= u <= 8100]
    if bad:
        raise ValueError(f"eval users must be in 8001-8100 (validation), got {bad[:10]}")
    V.check_users(train_ids, eval_ids)


def _fit(Xf, yf, Xh, yh, names, params, max_rounds, patience):
    b = GT.fit("binary", Xf, yf, None, Xh, yh, None, params, names, max_rounds, patience)
    return b, int(b.best_iteration)


def _write_lines(path: Path, lines: dict) -> None:
    path.write_text("".join(json.dumps(lines[u]) + "\n" for u in sorted(lines)))


def _cmp(path: Path) -> dict:
    try:
        return C.compare(path)
    except Exception as e:                 # the published reference files may not cover these users
        return {"error": str(e)}


def _print(summary: dict) -> None:
    for name in (NAME_BASE, NAME_NEW):
        cmp = summary[name]["compare"]
        rows = [r for r in cmp.get("table", []) if r.get("model") == "GBDT (ours)"]
        if rows:
            r = rows[0]
            print(f"{name}: LogLoss_w {r.get('LogLoss_w')}  AUC_w {r.get('AUC_w')}  best_iter "
                  f"{summary[name]['best_iter']}", flush=True)
        else:
            print(f"{name}: best_iter {summary[name]['best_iter']} compare {str(cmp)[:200]}", flush=True)
    print("new - base (LogLoss, size-weighted, 99% CI):", summary["new_minus_base"], flush=True)
    print("gain rank of new columns:", summary["gain_rank_new"], "of", summary["n_columns"], flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--groups", required=True, help="comma list of feature groups (features_x.GROUPS)")
    ap.add_argument("--train_users", default="2001-2300")
    ap.add_argument("--eval_users", default="8001-8100")
    ap.add_argument("--max_train_rows", type=int, default=4_000_000)
    ap.add_argument("--max_rounds", type=int, default=10000)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base_cache", default=None, help="a previous run's out dir with base.jsonl + summary.json")
    ap.add_argument("--data", default="data/anki10k")
    ap.add_argument("--seq_cache", default="data/anki10k/seq_cache")
    ap.add_argument("--fx_cache", default=str(FX.CACHE_DIR))
    ap.add_argument("--base_groups", default="", help="comma list of groups added to the BASE model too")
    ap.add_argument("--save_preds", action="store_true",
                    help="also write <out>/new.preds.npz: NEW model p on each eval user's test rows")
    a = ap.parse_args(argv)
    groups = [g for g in a.groups.split(",") if g]
    base_groups = [g for g in a.base_groups.split(",") if g]
    for g in groups + base_groups:
        FX.group_columns(g)                # raises on an unknown group before any work
    run(groups, parse_ids(a.train_users), parse_ids(a.eval_users), Path(a.out), Path(a.data), Path(a.seq_cache),
        Path(a.fx_cache), a.max_train_rows, a.max_rounds, a.patience, a.workers,
        None if a.base_cache is None else Path(a.base_cache), base_groups, save_preds=a.save_preds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
