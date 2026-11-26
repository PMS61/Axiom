"""CLI for the small-Transformer kill test (model C). Plan: docs/superpowers/plans/2026-11-26-transformer-kill-test.md (Task 2).

Trains ModelC (seq/model_c.py) on train users, keeps the epoch with the best holdout loss, and scores the eval users
on their TimeSeriesSplit test rows. Writes:
  <out>                 srs-benchmark style jsonl, one line per eval user (run.user_test_metrics)
  <out>.preds.npz       per eval user, p on the test rows (key = str(user id)), for seq/blend.py
  <out>.run_info.json   arguments, parameter count, users used and skipped, per-epoch losses, speed, peak RSS

Example (smoke):
  python -m fsrs_benchmark.srsb.seq.run_c --train_users 2001-2002 --eval_users 8002-8003 --epochs 1 \
      --max_train_rows 20000 --out out/c_smoke.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
import torch

from fsrs_benchmark.srsb import compare as C
from fsrs_benchmark.srsb import grade_target as GT
from fsrs_benchmark.srsb import run_gbdt as R
from fsrs_benchmark.srsb.seq import events as E
from fsrs_benchmark.srsb.seq import model_c as MC
from fsrs_benchmark.srsb.seq import run as RUN
from fsrs_benchmark.srsb.seq import windows as W

HOLDOUT_CAP = 200_000       # holdout rows used for early stopping (quota rule)
PRINT_EVERY = 200


def _parse(argv):
    ap = argparse.ArgumentParser(description="Train and score model C (small Transformer).")
    ap.add_argument("--train_users", default="2001-2300")
    ap.add_argument("--eval_users", default="8001-8100")
    ap.add_argument("--data", default=str(E.REPO / "data" / "anki10k"))
    ap.add_argument("--cache_dir", default=None, help="event cache dir (default <data>/seq_cache)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max_train_rows", type=int, default=4_000_000)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--amp", action="store_true", help="fp16 autocast + GradScaler on CUDA (ignored on CPU)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _peak_rss_mb() -> float:
    """Peak resident set size of this process (ru_maxrss is in kB on Linux)."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _pick(uids: list[int], loss_local: dict, cap: int | None, rng) -> dict[int, np.ndarray]:
    """Local loss rows drawn per user with the quota rule of grade_target.quotas (sorted per user)."""
    counts = {u: len(loss_local[u]) for u in uids if len(loss_local[u]) > 0}
    quota = GT.quotas(counts, cap)
    return {u: np.sort(rng.choice(loss_local[u], size=quota[u], replace=False)) for u in sorted(counts)}


def train(model, T: MC.Tables, fit_rows: np.ndarray, hold_rows: np.ndarray, args, device, rng, amp: bool):
    """Returns (best state dict on the CPU, per-epoch records, train rows per second)."""
    T.to(device)
    model.to(device)
    T.check_stored(fit_rows)
    T.check_stored(hold_rows)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    steps_per_epoch = max(1, math.ceil(len(fit_rows) / args.batch))
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    best, best_state, epochs, step = float("inf"), None, [], 0
    t_train, n_seen = 0.0, 0
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(fit_rows)
        loss_sum = torch.zeros((), device=device, dtype=torch.float64)   # stays on the device within the epoch
        ep_n = 0
        t0 = time.time()
        for s in range(0, len(perm), args.batch):
            rows = torch.from_numpy(perm[s:s + args.batch]).to(device)
            tok, mask, qf = MC.batch_inputs(T, rows)
            y = T.t["y"][rows].float()
            with MC.autocast(device, amp):
                logit = model(tok, mask, qf)
            loss = bce(logit.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.detach().double() * len(rows)
            ep_n += len(rows)
            step += 1
            if step % PRINT_EVERY == 0:                       # the only host sync inside the loop
                rate = ep_n / max(time.time() - t0, 1e-9)
                print(f"step {step} loss {float(loss.detach()):.4f} rows/s {rate:.0f}", flush=True)
        dt = time.time() - t0
        t_train += dt
        n_seen += ep_n
        train_loss = float(loss_sum) / max(ep_n, 1)
        hold = MC.mean_bce(model, T, hold_rows, amp=amp) if len(hold_rows) else float("nan")
        rec = {"epoch": ep + 1, "train_loss": train_loss, "holdout_loss": hold,
               "train_rows": ep_n, "seconds": round(dt, 1)}
        epochs.append(rec)
        print(f"epoch {ep + 1}: train {train_loss:.4f} holdout {hold:.4f} ({dt:.0f}s)", flush=True)
        score = hold if len(hold_rows) else train_loss
        if best_state is None or score <= best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            rec["best"] = True
    rows_per_s = n_seen / t_train if t_train > 0 else 0.0
    return best_state, epochs, rows_per_s


def main(argv=None) -> int:
    args = _parse(argv)
    torch.set_num_threads(args.threads)
    t_start = time.time()
    rng = np.random.default_rng(args.seed)
    device = _device(args.device)
    amp = bool(args.amp and device.type == "cuda")
    if args.amp and not amp:
        print("--amp is CUDA only; running in fp32", flush=True)

    train_ids = RUN.parse_ids(args.train_users)
    eval_ids = RUN.parse_ids(args.eval_users)
    overlap = sorted(set(train_ids) & set(eval_ids))
    if overlap:
        raise ValueError(f"train and eval user sets overlap: {overlap[:10]}")
    final_in_train = [u for u in train_ids if E.FINAL_LO <= u <= E.FINAL_HI]
    if final_in_train:
        raise ValueError(f"training ids in the final range (9000-9999) are refused: {final_in_train[:10]}")
    for u in train_ids + eval_ids:
        E.check_user(u, final=False)
    data_dir = Path(args.data)
    cache = Path(args.cache_dir) if args.cache_dir else data_dir / "seq_cache"
    all_ids = sorted(set(train_ids) | set(eval_ids))
    missing = RUN.missing_users(all_ids, data_dir)
    if missing:
        raise SystemExit(f"raw revlogs missing for users {missing[:10]} (not downloaded here)")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Pass 0: sizes, global row offsets, loss and test rows per user (event cache only, no windows yet).
    starts, n_of, loss_local, test_local, eval_meta = {}, {}, {}, {}, {}
    s = 0
    for u in all_ids:
        ev = E.user_events(u, data_dir, cache)
        starts[u], n_of[u] = s, len(ev["y"])
        s += n_of[u]
        if u in train_ids:
            loss_local[u] = np.nonzero(ev["loss"])[0].astype(np.int64)
        else:
            test_local[u] = np.nonzero(ev["test"])[0].astype(np.int64)
            eval_meta[u] = {k: ev[k] for k in ("y", "test", "meta_gap", "meta_i", "meta_rmse")}
    N = s

    # Picks: fit and holdout training rows (quota rule), eval test rows.
    usable = [u for u in train_ids if len(loss_local[u]) > 0]
    hold_ids = R.holdout_users(usable)
    fit_ids = [u for u in usable if u not in hold_ids]
    fit_pick = _pick(fit_ids, loss_local, args.max_train_rows, rng)
    hold_pick = _pick(hold_ids, loss_local, HOLDOUT_CAP, rng)
    need = {}
    for u in all_ids:
        parts = []
        if u in fit_pick:
            parts.append(fit_pick[u])
        if u in hold_pick:
            parts.append(hold_pick[u])
        if u in test_local:
            parts.append(test_local[u])
        need[u] = np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.int64)
    n_need = sum(len(v) for v in need.values())
    fit_rows = np.concatenate([starts[u] + fit_pick[u] for u in fit_ids if u in fit_pick] or [np.zeros(0, np.int64)])
    hold_rows = np.concatenate([starts[u] + hold_pick[u] for u in hold_ids if u in hold_pick] or [np.zeros(0, np.int64)])

    # Pass 1: windows per user, copied into the preallocated tables (window indices only for needed rows).
    T = MC.Tables(N, n_need)
    for u in all_ids:
        w = W.user_windows(u, data_dir, cache)
        if len(w["y"]) != n_of[u]:
            raise RuntimeError(f"user {u}: event count changed between passes")
        T.add_user(u, w, starts[u], need[u])
        del w
    print(f"tables: {N} events, {n_need} stored window rows, {len(all_ids)} users, "
          f"{time.time() - t_start:.0f}s, peak RSS {_peak_rss_mb()} MB", flush=True)

    model = MC.new_model(args.seed)
    n_p = MC.n_params(model)
    print(f"model C: {n_p} params; fit {len(fit_rows)} rows from {len(fit_ids)} users; "
          f"holdout {len(hold_rows)} rows from {len(hold_ids)} users; device {device}, amp {amp}", flush=True)
    best_state, epochs, rows_per_s = train(model, T, fit_rows, hold_rows, args, device, rng, amp)
    model.load_state_dict(best_state)

    lines, preds, skipped = [], {}, []
    for u in eval_ids:
        if len(test_local.get(u, [])) == 0:
            skipped.append(u)
            continue
        rows = starts[u] + test_local[u]
        p = MC.predict_rows(model, T, rows, amp=amp)
        preds[u] = p
        lines.append(RUN.user_test_metrics(u, eval_meta[u], p))
    RUN._atomic_write_text(out, "".join(json.dumps(line, default=RUN._json_default) + "\n" for line in lines))
    np.savez(str(out) + ".preds.npz", **{str(u): p for u, p in preds.items()})
    info = {
        "args": vars(args), "n_params": n_p, "device": str(device), "amp": amp,
        "fit_users": fit_ids, "holdout_users": hold_ids, "eval_users_scored": sorted(preds),
        "eval_users_skipped": skipped, "fit_rows": int(len(fit_rows)), "holdout_rows": int(len(hold_rows)),
        "stored_window_rows": int(n_need), "events": int(N),
        "epochs": epochs, "train_rows_per_s": round(rows_per_s, 1),
        "minutes": round((time.time() - t_start) / 60.0, 2), "peak_rss_mb": _peak_rss_mb(),
    }
    try:
        info["compare"] = C.compare(out)
    except Exception as e:  # a user set the published files do not cover is reported, not fatal
        info["compare"] = {"error": f"{type(e).__name__}: {e}"}
    RUN._atomic_write_text(Path(str(out) + ".run_info.json"),
                           json.dumps(info, indent=2, default=RUN._json_default) + "\n")
    print(f"wrote {out}: {len(lines)} users scored, {len(skipped)} skipped, {rows_per_s:.0f} train rows/s, "
          f"{info['minutes']} min, peak RSS {info['peak_rss_mb']} MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
