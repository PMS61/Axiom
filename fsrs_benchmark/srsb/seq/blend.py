"""Blend the GBDT with sequence-model predictions on validation users (does the sequence model add information?).

p = sigmoid(sum_k w_k * logit(p_k)) over the GBDT and one or more sequence models, on the benchmark's test rows of
users 8001-8100. Weights are chosen on 8001-8050 (grid) and reported on 8051-8100 and on all 100, with paired
user-bootstrap CIs against the GBDT alone and RWKV-Instant. Alignment of the rows is checked through the labels.

Usage: .venv/bin/python -m fsrs_benchmark.srsb.seq.blend --gbdt results/srsb_grade/binary.model.txt \
         --seq a=results/srsb_seq/v12/a_M.jsonl.preds.npz [--seq b=...] --out results/srsb_seq/blend
       or with the GBDT predictions saved by fx_eval --save_preds instead of the model file:
       --gbdt_preds <out>/new.preds.npz (exactly one of --gbdt and --gbdt_preds is required)
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from fsrs_benchmark.srsb import compare as C
from fsrs_benchmark.srsb import grade_target as GT
from fsrs_benchmark.srsb import run_gbdt as R
from fsrs_benchmark.srsb import val_plus as V
from fsrs_benchmark.srsb.seq import events as E

SEL, REP = range(8001, 8051), range(8051, 8101)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def main(argv=None) -> int:
    import lightgbm as lgb
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gbdt", help="LightGBM model file (text)")
    src.add_argument("--gbdt_preds", help=".preds.npz of the GBDT on the test rows, keyed by user (fx_eval --save_preds)")
    ap.add_argument("--seq", action="append", required=True, help="name=path to a .preds.npz")
    ap.add_argument("--data", default="data/anki10k")
    ap.add_argument("--seq_cache", default="data/anki10k/seq_cache")
    ap.add_argument("--out", default="results/srsb_seq/blend")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    cols = json.loads(GT.FINAL_RUN_INFO.read_text())["features"]
    booster = lgb.Booster(model_file=a.gbdt) if a.gbdt else None
    gbdt_npz = np.load(a.gbdt_preds) if a.gbdt_preds else None
    seqs = {kv.split("=")[0]: np.load(kv.split("=")[1]) for kv in a.seq}
    names = ["gbdt"] + list(seqs)
    users = {}
    for u in list(SEL) + list(REP):
        t = GT.load_user(u, data, V.cache_dir_for(data), Path(a.seq_cache), cols)
        m = t["test"]
        if not m.any():
            continue
        ev = E.user_events(u, data, Path(a.seq_cache))
        if not np.array_equal(ev["y"][ev["test"]].astype(int), t["y"][m]):
            raise RuntimeError(f"user {u}: test rows differ between the GBDT and sequence caches")
        if gbdt_npz is not None:
            if str(u) not in gbdt_npz.files:
                raise RuntimeError(f"user {u}: no GBDT predictions in {a.gbdt_preds}")
            p_g = np.asarray(gbdt_npz[str(u)], float)
            if len(p_g) != m.sum():
                raise RuntimeError(f"user {u}: GBDT predictions {len(p_g)} != test rows {m.sum()}")
            g_col = logit(p_g)
        else:
            g_col = logit(booster.predict(t["X"][m]))
        Z = [g_col] + [logit(s[str(u)]) for s in seqs.values()]
        if any(len(z) != m.sum() for z in Z):
            raise RuntimeError(f"user {u}: prediction lengths differ")
        users[u] = dict(Z=np.stack(Z, 1), y=t["y"][m].astype(float), meta=t["meta"][m].reset_index(drop=True))

    def ll(w, us):
        tot = n = 0.0
        for u in us:
            p = np.clip(1 / (1 + np.exp(-(users[u]["Z"] @ w))), 1e-6, 1 - 1e-6)
            y = users[u]["y"]
            tot += -np.sum(y * np.log(p) + (1 - y) * np.log1p(-p)); n += len(y)
        return tot / n

    grid = [np.array(w) for w in itertools.product(np.arange(0, 1.01, 0.1), repeat=len(names))
            if abs(sum(w) - 1) > 1e-9 or True]
    grid = [w for w in grid if 0.8 <= w.sum() <= 1.3]           # allow mild sharpening
    sel = [u for u in SEL if u in users]
    best = min(grid, key=lambda w: ll(w, sel))
    res = {"names": names, "weights": [round(float(x), 2) for x in best], "sel_ll": ll(best, sel),
           "sel_ll_gbdt": ll(np.eye(len(names))[0], sel)}
    lines = []
    for u in sorted(users):
        p = np.clip(1 / (1 + np.exp(-(users[u]["Z"] @ best))), 1e-6, 1 - 1e-6)
        lines.append({"metrics": R.user_metrics(users[u]["y"], p, users[u]["meta"]), "user": int(u), "size": len(p)})
    path = out / ("blend_" + "_".join(names) + ".jsonl")
    path.write_text("".join(json.dumps(l) + "\n" for l in lines))
    gb = out / "gbdt_only.jsonl"
    gb.write_text("".join(json.dumps({"metrics": R.user_metrics(users[u]["y"], np.clip(1 / (1 + np.exp(-users[u]["Z"][:, 0])), 1e-6, 1 - 1e-6), users[u]["meta"]), "user": int(u), "size": len(users[u]["y"])}) + "\n" for u in sorted(users)))
    rows_b, rows_g = C.load_rows(path), C.load_rows(gb)
    for tag, us in [("report_8051_8100", REP), ("all_100", list(SEL) + list(REP))]:
        b = {u: rows_b[u] for u in us if u in rows_b}; g = {u: rows_g[u] for u in us if u in rows_g}
        res[tag] = {"blend_minus_gbdt": GT.paired_boot(g, b)}
        sub = out / f"_tmp_{tag}.jsonl"; sub.write_text("".join(json.dumps({"metrics": b[u]["metrics"], "user": u, "size": b[u]["size"]}) + "\n" for u in sorted(b)))
        c = C.compare(sub)
        res[tag]["table"] = {r["model"]: (r["LogLoss_w"], r["AUC_w"]) for r in c["table"][:3]}
        res[tag]["blend_minus_rwkv"] = c["bootstrap"].get("GBDT - RWKV-Instant")
    (out / ("summary_" + "_".join(names) + ".json")).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
