"""CLI for the cheap sequence models (Task 6).

Trains model A or B on a user range, scores the eval range on srs-benchmark's TimeSeriesSplit test rows, and writes:
  <out>                 srs-benchmark style jsonl, one line per eval user: {"user", "size", "metrics"}
  <out>.preds.npz       per eval user, p on the test rows (key = user id), for --model avg
  <out>.model.pt        the trained model (state dict, kind, size, switches); not written for avg or --load
  <out>.run_info.json   every argument, parameter count, users used and skipped, epoch losses, and the
                        comparison with published models (fsrs_benchmark.srsb.compare.compare)

Examples:
  python -m fsrs_benchmark.srsb.seq.run --model a --size S --train_users 2301-2302 --eval_users 8002 --out out/a.jsonl
  python -m fsrs_benchmark.srsb.seq.run --model avg --avg_of out/a.jsonl.preds.npz out/b.jsonl.preds.npz \
      --eval_users 8002 --out out/avg.jsonl

Users 1-2000 are always refused. 9000-9999 need --final and a tracked paper/docs/PREREG-SEQ.md (events.check_user).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fsrs_benchmark import data as D
from fsrs_benchmark.srsb import compare as C
from fsrs_benchmark.srsb import run_gbdt as R
from fsrs_benchmark.srsb.seq import events as E
from fsrs_benchmark.srsb.seq import train as T
from fsrs_benchmark.srsb.seq.model_a import build_a
from fsrs_benchmark.srsb.seq.model_b import build_b

SWITCHES_A = ("grade_head", "deck_slot", "time_cycles")
P_CLIP = T.P_CLIP


def n_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_model(kind: str, size: str, switches: dict):
    if kind == "a":
        return build_a(size, **{k: bool(switches.get(k, False)) for k in SWITCHES_A})
    if kind == "b":
        if switches.get("deck_slot") or switches.get("time_cycles"):
            raise ValueError("deck_slot and time_cycles are model A switches; model B has only grade_head")
        return build_b(size, grade_head=bool(switches.get("grade_head", False)))
    raise ValueError(f"unknown model kind {kind!r}")


def save_model(model, path, meta: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_model(path):
    """(model in eval mode, meta) from a file written by save_model."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    model = build_model(meta["kind"], meta["size"], meta.get("switches", {}))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, meta


def parse_ids(spec: str) -> list[int]:
    """User ids from '2301-2310', '8002', comma or space lists of those, or a file (one id per line or JSON)."""
    if Path(spec).exists():
        return R.load_ids(spec)
    ids: list[int] = []
    for tok in spec.replace(",", " ").split():
        if "-" in tok:
            lo, hi = tok.split("-", 1)
            ids.extend(range(int(lo), int(hi) + 1))
        else:
            ids.append(int(tok))
    return list(dict.fromkeys(ids))


def missing_users(ids, data_dir) -> list[int]:
    """Ids whose revlog file is not on disk (no download)."""
    base = Path(data_dir) / "revlogs"
    return [int(u) for u in ids if not (base / f"user_id={int(u)}").exists()]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def user_test_metrics(uid: int, ev: dict, p_test: np.ndarray) -> dict:
    """srs-benchmark metrics on one user's test rows (same fields as train.score_users)."""
    m = ev["test"]
    y = ev["y"][m].astype(np.int64)
    meta = pd.DataFrame({"y": y.astype(np.float64), "elapsed_days": ev["meta_gap"][m],
                         "i": ev["meta_i"][m], "rmse_bins_lapse": ev["meta_rmse"][m]})
    return {"user": int(uid), "size": int(m.sum()), "metrics": R.user_metrics(y, p_test, meta)}


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, P_CLIP, 1 - P_CLIP)
    return np.log(p) - np.log1p(-p)


def average_logits(p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
    """Mean of the two logits, mapped back to a probability (clipped like the models' outputs)."""
    z = 0.5 * (_logit(p_a) + _logit(p_b))
    return np.clip(1.0 / (1.0 + np.exp(-z)), P_CLIP, 1 - P_CLIP)


def _parse(argv):
    ap = argparse.ArgumentParser(description="Train and score the cheap sequence models (A, B or avg).")
    ap.add_argument("--model", choices=["a", "b", "avg"], required=True)
    ap.add_argument("--size", choices=["S", "M", "L"], default=None, help="default S; with --load it must match")
    ap.add_argument("--train_users", default="2301-2302", help="ids, a range like 2301-5300, or a file")
    ap.add_argument("--eval_users", default="8002", help="ids, a range like 8001-8100, or a file")
    ap.add_argument("--data", default=str(E.REPO / "data" / "anki10k"))
    ap.add_argument("--cache_dir", default=None, help="event cache dir (default <data>/seq_cache)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch_users", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=2048, help="truncated-BPTT chunk length (reviews)")
    ap.add_argument("--max_events", type=int, default=32768, help="cut each training stream to its first N reviews")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--grade_head", action="store_true", help="4-way grade auxiliary loss (models A and B)")
    ap.add_argument("--deck_slot", action="store_true", help="model A: deck memory slot")
    ap.add_argument("--time_cycles", action="store_true", help="model A: sin/cos of the card gap")
    ap.add_argument("--train_all_rows", action="store_true", help="loss on every non-first row, not only scored rows")
    ap.add_argument("--eval_batch", type=int, default=16, help="eval users predicted together (same predictions, faster)")
    ap.add_argument("--download", action="store_true", help="download revlogs and side tables first")
    ap.add_argument("--final", action="store_true", help="allow users 9000-9999 (needs the pre-registration)")
    ap.add_argument("--load", default=None, help="model file to score instead of training")
    ap.add_argument("--avg_of", nargs=2, default=None, metavar=("A_PREDS", "B_PREDS"),
                    help="for --model avg: two .preds.npz files to average in logit space")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = _parse(argv)
    t_start = time.time()
    if args.model == "avg" and (args.avg_of is None or args.load is not None):
        raise SystemExit("--model avg needs --avg_of A.preds.npz B.preds.npz (and no --load)")
    if args.model != "avg" and args.avg_of is not None:
        raise SystemExit("--avg_of is only used with --model avg")

    if args.model == "b" and (args.deck_slot or args.time_cycles):
        raise ValueError("deck_slot and time_cycles are model A switches; model B has only grade_head")
    train_ids = parse_ids(args.train_users) if args.model != "avg" and args.load is None else []
    eval_ids = parse_ids(args.eval_users)
    overlap = sorted(set(train_ids) & set(eval_ids))
    if overlap:
        raise ValueError(f"train and eval user sets overlap: {overlap[:10]}")
    # Training never uses the final range (9000-9999): a training list that names any of them is refused outright,
    # before any download or training. Everything else in the training list is checked without --final. Only the
    # eval ids may use --final.
    final_in_train = [u for u in train_ids if E.FINAL_LO <= u <= E.FINAL_HI]
    if final_in_train:
        raise ValueError(f"training ids in the final range (9000-9999) are refused: {final_in_train[:10]}")
    for u in train_ids:
        E.check_user(u, final=False)
    for u in eval_ids:
        E.check_user(u, args.final)

    data_dir = Path(args.data)
    cache = Path(args.cache_dir) if args.cache_dir else data_dir / "seq_cache"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Users with a valid event cache need no raw data (see build_cache.py); only the others are downloaded/checked.
    need = [u for u in sorted(set(train_ids) | set(eval_ids)) if not E.has_cache(u, data_dir, cache, final=args.final)]
    print(f"{len(set(train_ids) | set(eval_ids)) - len(need)} users read from the event cache, {len(need)} need raw data",
          flush=True)
    if args.download and need:
        want = need
        _, missing_rev = D.download_revlogs(want, str(data_dir))
        side = D.download_side_tables(want, str(data_dir))
        print(f"download: revlogs missing {missing_rev}; side-table files missing {len(side['missing'])}", flush=True)
    missing = missing_users(need, data_dir)
    if missing:
        raise SystemExit(f"revlogs missing for {len(missing)} users, first 10: {missing[:10]}; "
                         "fetch them with --download")

    switches = {k: bool(getattr(args, k)) for k in SWITCHES_A}
    size = args.size or "S"
    info = {"args": vars(args), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "device": args.device}
    model = None
    kind_meta = {"kind": args.model, "size": size, "switches": switches}

    if args.model != "avg":
        if args.load is not None:
            model, meta = load_model(args.load)
            mismatch = []
            if args.model != meta["kind"]:
                mismatch.append(f"--model {args.model} but the file is {meta['kind']}")
            if args.size is not None and args.size != meta["size"]:
                mismatch.append(f"--size {args.size} but the file is {meta['size']}")
            file_sw = meta.get("switches", {})
            for k in SWITCHES_A:
                if switches[k] != bool(file_sw.get(k, False)):
                    mismatch.append(f"--{k} is {switches[k]} but the file has {bool(file_sw.get(k, False))}")
            if mismatch:
                raise SystemExit("--load: the flags disagree with the model file: " + "; ".join(mismatch))
            kind_meta = {k: meta[k] for k in ("kind", "size", "switches")}
            info["loaded_from"] = str(args.load)
        else:
            model = build_model(args.model, size, switches)
            train_evs, skipped_train = [], []
            t_ev = time.time()
            for i_u, u in enumerate(train_ids):
                if i_u and i_u % 100 == 0:
                    print(f"  events: {i_u}/{len(train_ids)} users, {(time.time() - t_ev) / 60:.1f} min", flush=True)
                ev = E.user_events(u, data_dir, cache, final=False)
                if ev["loss"].any():
                    train_evs.append(ev)
                else:
                    skipped_train.append(int(u))
            if not train_evs:
                raise SystemExit("no training user has loss rows")
            print(f"events built for {len(train_evs)} users in {(time.time() - t_ev) / 60:.1f} min", flush=True)
            torch.manual_seed(args.seed)
            epoch_losses = T.train(model, train_evs, epochs=args.epochs, lr=args.lr,
                                   batch_users=args.batch_users, chunk=args.chunk, max_events=args.max_events,
                                   seed=args.seed, device=args.device, train_all_rows=args.train_all_rows)
            info["train_users_used"] = [int(u) for u in train_ids if u not in skipped_train]
            info["train_users_skipped"] = skipped_train
            info["epoch_losses"] = epoch_losses
            save_model(model, str(out) + ".model.pt", {**kind_meta, "n_params": n_params(model)})
        info["n_params"] = n_params(model)
        info["switches"] = switches if args.load is None else kind_meta["switches"]

    # Per-user predictions on the test rows (model) or the averaged preds (avg).
    preds, eval_evs = {}, {}
    for u in eval_ids:
        eval_evs[u] = E.user_events(u, data_dir, cache, final=args.final)
    if args.model == "avg":
        a = np.load(args.avg_of[0])
        b = np.load(args.avg_of[1])
        for key in sorted(set(a.files) & set(b.files), key=int):
            preds[int(key)] = average_logits(a[key], b[key])
        info["avg_of"] = list(args.avg_of)
    else:
        todo = sorted([u for u in eval_ids if eval_evs[u]["test"].any()], key=lambda u: len(eval_evs[u]["y"]))
        t_pred = time.time()
        for i in range(0, len(todo), args.eval_batch):
            group = todo[i:i + args.eval_batch]   # similar lengths (sorted), so little padding
            for u, p in zip(group, T.predict_users(model, [eval_evs[u] for u in group], args.device)):
                preds[u] = p[eval_evs[u]["test"]]
            print(f"  predict: {min(i + args.eval_batch, len(todo))}/{len(todo)} users, "
                  f"{(time.time() - t_pred) / 60:.1f} min", flush=True)

    lines, skipped_eval = [], []
    for u in eval_ids:
        if int(u) not in preds:
            skipped_eval.append(int(u))
            continue
        lines.append(user_test_metrics(u, eval_evs[u], preds[int(u)]))
    _atomic_write_text(out, "".join(json.dumps(line, default=_json_default) + "\n" for line in lines))
    np.savez(str(out) + ".preds.npz", **{str(u): p for u, p in preds.items()})
    info["eval_users_used"] = [line["user"] for line in lines]
    info["eval_users_skipped"] = skipped_eval

    try:
        info["compare"] = C.compare(out)
    except Exception as e:  # a user set the published files do not cover is reported, not fatal
        info["compare"] = {"error": f"{type(e).__name__}: {e}"}
    info["seconds"] = round(time.time() - t_start, 1)
    _atomic_write_text(Path(str(out) + ".run_info.json"),
                       json.dumps(info, indent=2, default=_json_default) + "\n")
    print(f"wrote {out}: {len(lines)} users scored, {len(skipped_eval)} skipped", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
