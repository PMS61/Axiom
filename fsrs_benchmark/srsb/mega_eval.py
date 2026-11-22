"""Train the GBDT on EVERYTHING (base 78 + cached feature groups + ~1000 MEGA columns), rank all columns, then
condense: retrain on the top-K columns.

Screening (no --keep): three models on the same seeded rows (same per-user sample as fx_eval): "base" (78),
"groups" (78 + the cached groups), "all" (+ every MEGA column). Writes per-user jsonl, summary.json (LogLoss_w,
paired CIs vs base and vs groups) and ranking.json (LightGBM gain of every column of "all", sorted).
Condensed (--keep ranking.json --top K [K ...]): for each K, one model on the top-K columns of that ranking, plus
the base; paired CI vs base.

MEGA columns are computed on the fly in a spawn pool (never cached); eval users are scored one at a time.

  .venv/bin/python -m fsrs_benchmark.srsb.mega_eval --out results/srsb_fx/mega --max_train_rows 1000000
  .venv/bin/python -m fsrs_benchmark.srsb.mega_eval --out results/srsb_fx/mega_top --keep \
      results/srsb_fx/mega/ranking.json --top 50 100 200 --max_train_rows 4000000
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from fsrs_benchmark.srsb import features_x as FX
from fsrs_benchmark.srsb import fx_eval as FE
from fsrs_benchmark.srsb import grade_target as GT
from fsrs_benchmark.srsb import mega as M
from fsrs_benchmark.srsb import online_adapt as OA
from fsrs_benchmark.srsb import run_gbdt as R
from fsrs_benchmark.srsb import val_plus as V
from fsrs_benchmark.srsb.seq.run import parse_ids

DEFAULT_GROUPS = ["ratios", "carddepth", "tod", "interference", "weekday", "session", "deckrecent", "profile",
                  "siblings", "lags", "condrates", "condrates2"]


class LRCombiner:
    """FSRS-cheap combiner: logistic regression on the selected columns. Each column x becomes
    [t(x), isnan(x)] with t = logit(clip(x, 1e-3, 1 - 1e-3)) for columns inside [0, 1] on the training rows (rates)
    and x itself otherwise, NaN filled with the training median, standardized. Exposes the booster methods used here."""

    def __init__(self, names):
        self.names = list(names)
        self.best_iteration = 1

    def _t1(self, X):
        """Transform one chunk (float32) with the fitted statistics."""
        X = np.asarray(X, np.float32)
        nan = ~np.isfinite(X)
        Z = np.where(nan, np.float32(0.5), X)
        r = self.rate
        if r.any():
            c = np.clip(Z[:, r], 1e-3, 1 - 1e-3)
            Z[:, r] = np.log(c / (1 - c))
        Z = np.where(nan, self.med[None, :], Z)
        Z -= self.mu[None, :]
        Z /= self.sd[None, :]
        return np.hstack([Z, nan.astype(np.float32)])

    def _t(self, X):
        return np.vstack([self._t1(X[i:i + 500_000]) for i in range(0, len(X), 500_000)]) if len(X) else \
            np.zeros((0, 2 * len(self.names)), np.float32)

    def fit(self, X, y, max_rows=1_500_000, seed=0):
        from sklearn.linear_model import LogisticRegression
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(y), max_rows, replace=False)) if len(y) > max_rows else np.arange(len(y))
        S = np.asarray(X[idx], np.float32)
        fin = np.where(np.isfinite(S), S, np.nan)
        lo, hi = np.nanmin(fin, axis=0), np.nanmax(fin, axis=0)
        self.rate = np.nan_to_num(lo, nan=-1) >= 0
        self.rate &= np.nan_to_num(hi, nan=2) <= 1
        c = np.clip(fin, 1e-3, 1 - 1e-3)
        Zs = np.where(self.rate[None, :], np.log(c / (1 - c)), fin)
        self.med = np.nan_to_num(np.nanmedian(Zs, axis=0)).astype(np.float32)
        Zs = np.where(np.isnan(Zs), self.med[None, :], Zs)
        self.mu = Zs.mean(0).astype(np.float32)
        self.sd = (Zs.std(0) + 1e-6).astype(np.float32)
        del fin, c, Zs
        self.m = LogisticRegression(C=1.0, max_iter=300).fit(self._t(S), y[idx])
        return self

    def predict(self, X, raw_score=False, num_iteration=None):
        z = self.m.decision_function(self._t(X))
        return z if raw_score else 1 / (1 + np.exp(-z))

    def feature_importance(self, kind="gain"):
        k = len(self.names)
        return np.abs(self.m.coef_[0][:k])

    def feature_name(self):
        return self.names

    def free_dataset(self):
        pass

    def save_model(self, path, num_iteration=None):
        pass


def _mega_task(task):
    uid, data_dir, names, keep, test_only = task
    X = M.user_mega(uid, Path(data_dir), names)
    if keep is not None:
        X = X[keep]
    if test_only:                                   # only the scored test rows travel back to the parent
        with np.load(V.cache_dir_for(Path(data_dir)) / f"u{uid}.npz") as z:
            X = X[z["test"]]
    return uid, X


def run(a) -> dict:
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data_dir, seq_cache, fx_cache = Path(a.data), Path(a.seq_cache), Path(a.fx_cache)
    train_ids, eval_ids = sorted(parse_ids(a.train_users)), sorted(parse_ids(a.eval_users))
    FE._guard_users(train_ids, eval_ids)
    feat_cache = V.cache_dir_for(data_dir)
    ri = json.loads(FE.FINAL_RUN_INFO.read_text())
    cols, params = list(ri["features"]), dict(ri["params"])
    if a.lgb:
        params.update(json.loads(a.lgb))
    groups = list(a.groups.split(",")) if a.groups else []
    gnames = [c for g in groups for c in FX.group_columns(g)]
    universe = cols + gnames + M.ALL_NAMES
    FE.warm_cache(train_ids + eval_ids, groups, data_dir, fx_cache, a.workers)

    # models: name -> list of column names (subsets of universe)
    if a.keep:
        ranked = [r[0] for r in json.loads(Path(a.keep).read_text())["ranking"]]
        models = {"base": cols}
        for k in a.top:
            models[f"top{k}"] = ranked[:k]
            if a.add_m2:
                models[f"top{k}_m2"] = ranked[:k] + [c for c in M.NAMES2 if c not in ranked[:k]]
    else:
        models = {"base": cols, "groups": cols + gnames, "all": universe}
    if a.only:
        keepm = set(a.only.split(","))
        models = {m: c for m, c in models.items() if m in keepm}
    need = sorted(set().union(*map(set, models.values())), key=universe.index)
    need_mega = [c for c in need if c in set(M.ALL_NAMES)]
    need_bg = [universe.index(c) for c in need if c not in set(M.ALL_NAMES)]      # indices into base+groups
    col_of = {c: j for j, c in enumerate([universe[i] for i in need_bg] + need_mega)}
    print(f"models {[(m, len(c)) for m, c in models.items()]}; columns loaded {len(col_of)} "
          f"({len(need_mega)} mega)", flush=True)

    ctx = mp.get_context("spawn")
    all_reuse = a.reuse and a.combiner != "lr" and all((out / f"{m}.model.txt").is_file() for m in models)
    if all_reuse:                                   # every model is on disk: no training matrix needed
        Xf = Xh = yf = yh = np.zeros((0, len(col_of)), np.float32)
        print("all models reused; training matrix skipped", flush=True)
    else:
        counts = {}
        for u in train_ids:
            with np.load(feat_cache / f"u{u}.npz") as z:
                counts[u] = len(z["y"])
        q = GT.quotas(counts, a.max_train_rows)
        keeps = {}
        for u in train_ids:
            rng = np.random.default_rng(u)
            n = counts[u]
            keeps[u] = np.sort(rng.choice(n, q[u], replace=False)) if q[u] < n else np.arange(n)
        hold = set(R.holdout_users(train_ids))
        parts = {"fit": [], "hold": []}

        with ctx.Pool(a.workers) as pool:
            tasks = [(u, str(data_dir), need_mega, keeps[u], False) for u in train_ids]
            for u, Xm in pool.imap(_mega_task, tasks, chunksize=1):
                t = FE._user(u, cols, groups, data_dir, feat_cache, seq_cache, fx_cache)
                Xbg = t["Xn"][keeps[u]][:, need_bg]
                parts["hold" if u in hold else "fit"].append((np.hstack([Xbg, Xm]).astype(np.float32),
                                                              t["y"][keeps[u]]))
                del t
        Xf, yf = (np.concatenate(z) for z in zip(*parts["fit"]))
        Xh, yh = (np.concatenate(z) for z in zip(*parts["hold"]))
        del parts
        print(f"fit rows {len(yf)}, holdout rows {len(yh)}, matrix {Xf.shape} "
              f"({Xf.nbytes / 2**30:.1f} GB), {(time.time() - t0) / 60:.1f} min", flush=True)

    col_eval = dict(col_of)                         # eval matrices keep the original column order
    if len(models) == 1 and not all_reuse:          # one model: reorder the matrix to its column order in place
        (mc0,) = models.values()
        perm = np.array([col_of[c] for c in mc0])
        if len(perm) == Xf.shape[1] and (perm != np.arange(len(perm))).any():
            for X_ in (Xf, Xh):
                for i in range(0, len(X_), 200_000):
                    X_[i:i + 200_000] = X_[i:i + 200_000][:, perm]
            col_of = {c: k for k, c in enumerate(mc0)}

    boosters = {}
    for m, mc in models.items():
        idx = [col_of[c] for c in mc]
        ts = time.time()
        whole = idx == list(range(Xf.shape[1]))
        mpath = out / f"{m}.model.txt"
        reuse_m = a.reuse and mpath.is_file() and a.combiner != "lr"
        Xa = Xf if (whole or reuse_m) else np.ascontiguousarray(Xf[:, idx])      # no copy of the full matrix
        Xb = Xh if (whole or reuse_m) else np.ascontiguousarray(Xh[:, idx])
        if a.reuse and mpath.is_file() and a.combiner != "lr":
            import lightgbm as lgb
            b = lgb.Booster(model_file=str(mpath))
            b.best_iteration = b.current_iteration()
        elif a.combiner == "lr":
            b = LRCombiner(mc).fit(Xa, yf)
        else:
            b = GT.fit("binary", Xa, yf, None, Xb, yh, None, params, mc, a.max_rounds, a.patience)
            b.save_model(str(mpath), num_iteration=b.best_iteration)
            b.free_dataset()                        # the booster would otherwise keep the training matrix alive
        del Xa, Xb
        boosters[m] = (b, [col_eval[c] for c in mc])
        print(f"fit {m}: {len(mc)} columns, best_iter {b.best_iteration}, {(time.time() - ts) / 60:.1f} min",
              flush=True)
    del Xf, yf, Xh, yh

    lines = {m: {} for m in models}
    with ctx.Pool(a.workers) as pool:
        tasks = [(u, str(data_dir), need_mega, None, not a.online) for u in eval_ids]
        for u, Xm in pool.imap(_mega_task, tasks, chunksize=1):
            t = FE._user(u, cols, groups, data_dir, feat_cache, seq_cache, fx_cache)
            msk = t["test"]
            if not msk.any():
                continue
            yt = t["y"][msk].astype(np.float64)
            meta = t["meta"][msk].reset_index(drop=True)
            if a.online:                                  # all scored rows in stream order (online updates)
                Xall = np.hstack([t["Xn"][:, need_bg], Xm]).astype(np.float32)
                yall = t["y"].astype(np.float64)
                for m, (b, idx) in boosters.items():
                    mg = b.predict(Xall[:, idx], raw_score=True, num_iteration=b.best_iteration).astype(np.float64)
                    p = np.clip(1 / (1 + np.exp(-mg[msk])), OA.P_CLIP, 1 - OA.P_CLIP)
                    lines[m][u] = {"metrics": R.user_metrics(yt, p, meta), "user": int(u), "size": int(msk.sum())}
                    D = OA.design(mg, None, "A")
                    for lr in OA.LRS:
                        po = OA.online_kernel(D, yall, np.ones(len(yall), bool), OA.w0_for("A"), lr, OA.LAMBDA)
                        po = np.clip(po[msk], OA.P_CLIP, 1 - OA.P_CLIP)
                        lines.setdefault(f"{m}_ol{lr}", {})[u] = {"metrics": R.user_metrics(yt, po, meta),
                                                                  "user": int(u), "size": int(msk.sum())}
                del Xall
            else:
                X = np.hstack([t["Xn"][msk][:, need_bg], Xm]).astype(np.float32)
                for m, (b, idx) in boosters.items():
                    p = GT.p_recall("binary", b, X[:, idx])
                    lines[m][u] = {"metrics": R.user_metrics(yt, p, meta), "user": int(u), "size": int(msk.sum())}
                del X
            del t

    summary = dict(groups=groups, n_mega=len(M.ALL_NAMES), max_train_rows=a.max_train_rows,
                   models={m: len(c) for m, c in models.items()}, keep=a.keep, top=a.top, lgb=a.lgb)
    for m in [x for x in lines if "_ol" in x]:          # online-layer variants: lr chosen on 8001-8050
        base_m = m.split("_ol")[0]
        FE._write_lines(out / f"{m}.jsonl", lines[m])
        sel = [u for u in lines[m] if 8001 <= u <= 8050]
        ll = lambda L: sum(L[u]["metrics"]["LogLoss"] * L[u]["size"] for u in sel) / max(1, sum(L[u]["size"] for u in sel))
        summary[m] = dict(sel_LogLoss_w=round(ll(lines[m]), 5), minus_model=GT.paired_boot(lines[base_m], lines[m]))
        if "base" in lines:
            summary[m]["minus_base"] = GT.paired_boot(lines["base"], lines[m])
        cmp = FE._cmp(out / f"{m}.jsonl")
        row = [r for r in cmp.get("table", []) if r.get("model") == "GBDT (ours)"]
        summary[m]["LogLoss_w"] = row[0].get("LogLoss_w") if row else None
        print(m, summary[m], flush=True)
    for m in models:
        FE._write_lines(out / f"{m}.jsonl", lines[m])
        cmp = FE._cmp(out / f"{m}.jsonl")
        row = [r for r in cmp.get("table", []) if r.get("model") == "GBDT (ours)"]
        bm = boosters[m][0]
        mc = models[m]
        cost = dict(trees=int(bm.best_iteration), leaves=int(params.get("num_leaves", 31)),
                    keyed_states=sum(c.startswith(("m_", "m2_", "cr_", "c2_")) for c in mc), columns=len(mc))
        summary[m] = dict(cost=cost, best_iter=int(boosters[m][0].best_iteration),
                          LogLoss_w=row[0].get("LogLoss_w") if row else None,
                          AUC_w=row[0].get("AUC_w") if row else None)
        if m != "base" and "base" in lines:
            summary[m]["minus_base"] = GT.paired_boot(lines["base"], lines[m])
        if m.endswith("_m2") and m[:-3] in lines:
            summary[m]["minus_" + m[:-3]] = GT.paired_boot(lines[m[:-3]], lines[m])
        if m == "all":
            summary[m]["minus_groups"] = GT.paired_boot(lines["groups"], lines[m])
        print(m, summary[m], flush=True)
    big = "all" if "all" in boosters else list(boosters)[-1]
    b = boosters[big][0]
    gain = b.feature_importance("gain")
    names = b.feature_name()
    order = np.argsort(-gain, kind="stable")
    (out / "ranking.json").write_text(json.dumps(
        {"model": big, "ranking": [[names[i], float(gain[i])] for i in order]}, indent=0) + "\n")
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print("top 25:", [names[i] for i in order[:25]], flush=True)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", default=",".join(DEFAULT_GROUPS))
    ap.add_argument("--keep", default=None, help="ranking.json of a screening run (condensed mode)")
    ap.add_argument("--top", type=int, nargs="*", default=[50, 100, 200])
    ap.add_argument("--train_users", default="2001-2300")
    ap.add_argument("--eval_users", default="8001-8100")
    ap.add_argument("--max_train_rows", type=int, default=1_000_000)
    ap.add_argument("--max_rounds", type=int, default=10000)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--add_m2", action="store_true", help="with --keep: also each top-K plus all MEGA2 columns")
    ap.add_argument("--lgb", default=None, help="JSON overrides of the LightGBM params, e.g. {\"num_leaves\": 15}")
    ap.add_argument("--online", action="store_true", help="also score the per-user online layer (variant A)")
    ap.add_argument("--only", default=None, help="comma list: train only these models (e.g. base,top200_m2)")
    ap.add_argument("--combiner", default="gbdt", choices=["gbdt", "lr"], help="lr = logistic regression (FSRS-cheap)")
    ap.add_argument("--reuse", action="store_true", help="load <out>/<model>.model.txt instead of refitting")
    ap.add_argument("--data", default="data/anki10k")
    ap.add_argument("--seq_cache", default="data/anki10k/seq_cache")
    ap.add_argument("--fx_cache", default=str(FX.CACHE_DIR))
    run(ap.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
