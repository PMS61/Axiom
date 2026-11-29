"""Run srs-benchmark's own RWKV pipeline (parallel mode) on a user range and export per-review RWKV-P predictions.

Steps, all srs-benchmark code unchanged, run in a work copy of external/srs-benchmark (configs written there):
  1. rwkv.find_equalize_test_reviews  (SECS=false: the "without same-day reviews" test rows the paper compares on)
  2. rwkv.data_processing            (test config, only this user range)
  3. rwkv.get_result                 (RAW=true -> raw/RWKV-P-short-secs.jsonl with p, y, review_th, p_all per review)
Three local runner fixes, none touching the model: --config accepted by the main parser in step 1 (upstream bug),
map_location=cpu when no GPU, numpy values in the raw JSON output. PYTORCH_JIT=0 (TorchScript cannot script the
custom autograd op on this torch version; the model is the same in eager mode).
Checkpoint: users >= 5000 -> RWKV_trained_on_101_4999.pth (out-of-sample), < 5000 -> RWKV_trained_on_5000_10000.pth.
Checked: users 8052 and 8086 reproduce result/RWKV-P.jsonl (LogLoss 0.004446 vs 0.00445; 0.2951 vs 0.2951).

Usage: .venv/bin/python -m fsrs_benchmark.srsb.rwkv_re.batch --start 8001 --end 8100 --work data/rwkv_work \
          --out results/srsb_rwkv/preds_val [--device cpu]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SRSB = REPO / "external" / "srs-benchmark"

RUN_LABEL = '''import config as C
_orig = C.create_parser
def _patched():
    p = _orig()
    p.add_argument("--config")
    return p
C.create_parser = _patched
import rwkv.find_equalize_test_reviews as F
if __name__ == "__main__":
    F.main()
'''

RUN_RESULT = '''import json as _json
import torch
if not torch.cuda.is_available():
    _load = torch.load
    torch.load = lambda *a, **k: _load(*a, **{**k, "map_location": "cpu"})
import rwkv.get_result as G
class _J:
    def __getattr__(self, k): return getattr(_json, k)
    @staticmethod
    def dumps(o, **k): return _json.dumps(o, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x), **k)
G.json = _J()
from rwkv.parse_toml import parse_toml
if __name__ == "__main__":
    G.main(parse_toml())
'''


ABLATIONS = {
    # name -> (CARD_FEATURE_COLUMNS set to 0 on every row [scaled columns: 0 = the training mean], id remap)
    "duration": (["scaled_duration"], False),
    "secs": (["scaled_elapsed_seconds", "elapsed_seconds_sin", "elapsed_seconds_cos",
              "scaled_elapsed_seconds_cumulative", "elapsed_seconds_cumulative_sin", "elapsed_seconds_cumulative_cos"],
             False),
    "days": (["scaled_elapsed_days", "scaled_elapsed_days_cumulative", "day_offset_diff"], False),
    "dow": (["day_of_week"], False),
    "workload": (["diff_new_cards", "diff_reviews", "cum_new_cards_today", "cum_reviews_today"], False),
    "state": (["scaled_state"], False),
    "grades4to2": ([], False),   # history grades Hard/Easy shown as Good (pass/fail only)
    "ids": ([], True),           # note/deck/preset ids := card id (no sharing across cards of a note/deck/preset)
}

RUN_DATA = '''import os
import rwkv.data_processing as D
ABL = os.environ.get("RWKV_ABLATE", "")
COLS, REMAP = __ABLATIONS__.get(ABL, ([], False))
_orig = D.add_segment_features
def _patched(df, *a, **k):
    df = _orig(df, *a, **k)
    for c in COLS:
        df[c] = 0.0
    if ABL == "grades4to2":
        p = (df["rating_2"] + df["rating_3"] + df["rating_4"]) > 0
        df["rating_2"] = 0; df["rating_4"] = 0; df["rating_3"] = p.astype(df["rating_3"].dtype)
    if REMAP:
        for c in ("note_id", "deck_id", "preset_id"):
            df[c] = df["card_id"]
    return df
D.add_segment_features = _patched
from rwkv.parse_toml import parse_toml
if __name__ == "__main__":
    D.main(parse_toml())
'''


def write_configs(w: Path, data: Path, start: int, end: int, device: str, procs: int, tag: str = "") -> None:
    ckpt = "RWKV_trained_on_101_4999.pth" if start >= 5000 else "RWKV_trained_on_5000_10000.pth"
    if (start >= 5000) != (end >= 5000):
        raise ValueError("a range must not cross 5000 (two different checkpoints)")
    dtype = "float" if device == "cpu" else "bfloat16"
    (w / "cfg_label.toml").write_text(f'''DATA_PATH = "{data}"
LABEL_FILTER_LMDB_PATH = "label_filter_db"
LABEL_FILTER_LMDB_SIZE = 2_000_000_000
ALGO = "FSRS-6"
SHORT = true
SECS = false
USER_START = {start}
USER_END = {end}
PROCESSES = {procs}
''')
    (w / "cfg_data.toml").write_text(f'''DEVICE = "{device}"
DTYPE = "{dtype}"
DATA_PATH = "{data}"
LMDB_PATH = "test_db{tag}"
LMDB_SIZE = 60_000_000_000
LABEL_FILTER_LMDB_PATH = "label_filter_db"
LABEL_FILTER_LMDB_SIZE = 2_000_000_000
USER_START = {start}
USER_END = {end}
MAX_BATCH_SIZE = 2097152
RWKV_SUBMODULES = ["card_id", "note_id", "deck_id", "preset_id", "user_id"]
''')
    (w / "cfg_result.toml").write_text(f'''FILE_AHEAD = "RWKV-short-secs{tag}"
FILE_IMM = "RWKV-P-short-secs{tag}"
MODEL_PATH = "pretrain/{ckpt}"
DEVICE = "{device}"
DTYPE = "{dtype}"
DATASET_LMDB_PATH = "test_db{tag}"
DATASET_LMDB_SIZE = 60_000_000_000
LABEL_FILTER_LMDB_PATH = "label_filter_db"
LABEL_FILTER_LMDB_SIZE = 2_000_000_000
RAW = true
RAW_DB_PATH = "raw/result_db{tag}"
RAW_DB_SIZE = 20_000_000_000
USER_START = {start}
USER_END = {end}
NUM_FETCH_PROCESSES = 1
''')


def export(work: Path, out: Path, tag: str = "") -> int:
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(work / "raw" / f"RWKV-P-short-secs{tag}.jsonl") as f:
        for line in f:
            d = json.loads(line)
            np.savez(out / f"u{d['user']}.npz", review_th=np.asarray(d["review_th"], np.int64),
                     p=np.asarray(d["p"], np.float64), y=np.asarray(d["y"], np.float64),
                     p_all=np.asarray(d["p_all"], np.float32))
            n += 1
    return n


def run_per_user(a, work: Path, env: dict, py: str) -> int:
    """Each user in its own processes (label, data, result), shortest stream first, memory-capped. A user whose
    result step fails (e.g. MemoryError at the cap) is logged and skipped. Exports after every user."""
    import time
    import pyarrow.parquet as pq
    data = Path(a.data).resolve()
    rows = {u: pq.ParquetFile(data / "revlogs" / f"user_id={u}" / "data.parquet").metadata.num_rows
            for u in range(a.start, a.end + 1) if (data / "revlogs" / f"user_id={u}").exists()}
    order = sorted(rows, key=rows.get)
    if a.users:
        keep = {int(x) for x in a.users.split(",")}
        order = [u for u in order if u in keep]
    if a.max_rows:
        order = [u for u in order if rows[u] <= a.max_rows]
    limit_kb = int(a.mem_gb * 1024 ** 2)

    def tree_rss_kb(pid: int) -> int:
        """Resident memory of a process and its children (from /proc), in kB."""
        tot, todo = 0, [pid]
        while todo:
            q = todo.pop()
            try:
                for line in open(f"/proc/{q}/status"):
                    if line.startswith("VmRSS:"):
                        tot += int(line.split()[1])
                for t in os.listdir(f"/proc/{q}/task"):
                    todo += [int(c) for c in open(f"/proc/{q}/task/{t}/children").read().split()]
            except (FileNotFoundError, ProcessLookupError, ValueError):
                pass
        return tot

    def run_capped(cmd) -> tuple[int, str]:
        """Run cmd; kill it (and its children) if their resident memory exceeds the cap."""
        import signal
        pr = subprocess.Popen(cmd, cwd=work, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                              start_new_session=True)
        while pr.poll() is None:
            if tree_rss_kb(pr.pid) > limit_kb:
                os.killpg(pr.pid, signal.SIGKILL)
                pr.wait()
                return -9, f"killed: resident memory above {a.mem_gb} GB"
            time.sleep(1)
        err = pr.stderr.read().strip().splitlines()
        return pr.returncode, (err[-1] if err else "")

    status = {}
    for u in order:
        write_configs(work, data, u, u, a.device, 1, a.tag)
        ok = True
        for cmd in ([py, "_run_label.py", "--config", "cfg_label.toml"],
                    [py, "_run_data.py", "--config", "cfg_data.toml"],
                    [py, "_run_result.py", "--config", "cfg_result.toml"]):
            code, msg = run_capped(cmd)
            if code != 0:
                ok = False
                status[u] = f"failed at {cmd[1]}: {msg}"
                break
        if ok:
            status[u] = "ok"
        print(f"user {u} ({rows[u]} rows): {status[u]}", flush=True)
        if ok:
            export(work, Path(a.out), a.tag)
    Path(a.out, "status.json").write_text(json.dumps({str(k): v for k, v in status.items()}, indent=1))
    print(f"done: {sum(v == 'ok' for v in status.values())} ok of {len(status)}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--data", default=str(REPO / "data" / "anki10k"))
    ap.add_argument("--work", default=str(REPO / "data" / "rwkv_work"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--extra_path", default="", help="extra PYTHONPATH (e.g. a dir with psutil)")
    ap.add_argument("--per_user", action="store_true",
                    help="one process per user, shortest first, each under --mem_gb (RLIMIT_AS); failures are skipped")
    ap.add_argument("--mem_gb", type=float, default=10.0)
    ap.add_argument("--max_rows", type=int, default=None, help="with --per_user: skip users with more revlog rows")
    ap.add_argument("--users", default="", help="with --per_user: comma-separated subset of the range")
    ap.add_argument("--ablate", default="", choices=[""] + list(ABLATIONS),
                    help="neutralise one input group (frozen weights); own LMDB/result files per ablation")
    a = ap.parse_args(argv)
    a.tag = f"_{a.ablate}" if a.ablate else ""
    if a.start <= 2000 or a.end >= 9000:
        raise ValueError("users 1-2000 and >= 9000 are test sets; not run here")
    work = Path(a.work)
    if not work.exists():
        shutil.copytree(SRSB, work, ignore=shutil.ignore_patterns(".git", "result", "result-20k", "plots", "notebook",
                                                                  "__pycache__"))
    (work / "raw").mkdir(exist_ok=True)
    (work / "_run_label.py").write_text(RUN_LABEL)
    (work / "_run_result.py").write_text(RUN_RESULT)
    (work / "_run_data.py").write_text(RUN_DATA.replace("__ABLATIONS__", repr(ABLATIONS)))
    write_configs(work, Path(a.data).resolve(), a.start, a.end, a.device, a.procs, a.tag)
    env = dict(os.environ, PYTORCH_JIT="0", RWKV_ABLATE=a.ablate, PYTHONPATH=os.pathsep.join(p for p in [a.extra_path, "."] if p))
    py = sys.executable
    if a.per_user:
        return run_per_user(a, work, env, py)
    for cmd in ([py, "_run_label.py", "--config", "cfg_label.toml"],
                [py, "_run_data.py", "--config", "cfg_data.toml"],
                [py, "_run_result.py", "--config", "cfg_result.toml"]):
        print("RUN", " ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, cwd=work, env=env, check=True)
    n = export(work, Path(a.out), a.tag)
    print(f"exported {n} users to {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
