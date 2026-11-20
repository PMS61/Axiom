"""Build the per-user event cache (seq/events.py user_events) for many users in parallel.

The slow part of user_events is srs-benchmark's own UserDataLoader (about 25 s per user, single core), so a
training run on 1,000 users would spend hours there before training starts. This builds the cache once, with one
process per CPU core, so later runs (run.py with the same --data and --cache_dir) read it in seconds.

Usage:
  python -m fsrs_benchmark.srsb.seq.build_cache --users 2301-3300,8001-8200 --data DATA --cache_dir CACHE \
      [--workers 4] [--download]

Never builds users 1-2000; users 9000-9999 only with --final (and a committed pre-registration), as user_events.
Writes <cache_dir>/build_summary.json with built / failed users.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

from fsrs_benchmark import data as D
from fsrs_benchmark.srsb.seq import events as E
from fsrs_benchmark.srsb.seq.run import missing_users, parse_ids

_ARGS: dict = {}


def _init(data_dir: str, cache_dir: str, final: bool) -> None:
    _ARGS.update(data=Path(data_dir), cache=Path(cache_dir), final=final)


def _one(uid: int):
    try:
        ev = E.user_events(uid, _ARGS["data"], _ARGS["cache"], final=_ARGS["final"])
        return uid, len(ev["y"]), None
    except Exception as e:  # reported per user; one bad user does not stop the build
        return uid, 0, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"


def build(ids: list[int], data_dir, cache_dir, workers: int, final: bool = False, log=print) -> dict:
    """Build the cache for ids with `workers` processes. Returns {"built": [...], "failed": {uid: error}}.
    Every id is checked with check_user before any work starts (a refused id raises ValueError)."""
    for u in ids:
        E.check_user(u, final)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    built, failed, t0 = [], {}, time.time()
    ctx = get_context("spawn")  # torch threads are live in the parent; fork could deadlock
    with ctx.Pool(max(1, workers), initializer=_init, initargs=(str(data_dir), str(cache_dir), final)) as pool:
        for k, (uid, n, err) in enumerate(pool.imap_unordered(_one, ids), 1):
            if err is None:
                built.append(int(uid))
            else:
                failed[int(uid)] = err
            if k % 50 == 0 or k == len(ids):
                log(f"  cache: {k}/{len(ids)} users ({len(failed)} failed), {(time.time() - t0) / 60:.1f} min")
    return {"built": sorted(built), "failed": failed, "seconds": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--users", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args(argv)
    ids = parse_ids(a.users)
    for u in ids:
        E.check_user(u, a.final)
    # Users already in the cache (e.g. unpacked from an earlier run's output) need no raw data.
    todo = [u for u in ids if not E.has_cache(u, a.data, a.cache_dir, a.final)]
    print(f"{len(ids) - len(todo)} users already cached, {len(todo)} to build", flush=True)
    if a.download and todo:
        _, miss = D.download_revlogs(todo, a.data)
        side = D.download_side_tables(todo, a.data)
        print(f"download: revlogs missing {miss}; side-table files missing {len(side['missing'])}", flush=True)
    miss = missing_users(todo, Path(a.data))
    if miss:
        raise SystemExit(f"revlogs missing for {len(miss)} users, first 10: {miss[:10]}")
    res = build(todo, a.data, a.cache_dir, a.workers, a.final, log=lambda s: print(s, flush=True))
    Path(a.cache_dir, "build_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"built {len(res['built'])}, failed {len(res['failed'])} in {res['seconds'] / 60:.1f} min", flush=True)
    return 1 if res["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
