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


def write_configs(w: Path, data: Path, start: int, end: int, device: str, procs: int) -> None:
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
LMDB_PATH = "test_db"
LMDB_SIZE = 60_000_000_000
LABEL_FILTER_LMDB_PATH = "label_filter_db"
LABEL_FILTER_LMDB_SIZE = 2_000_000_000
USER_START = {start}
USER_END = {end}
MAX_BATCH_SIZE = 2097152
RWKV_SUBMODULES = ["card_id", "note_id", "deck_id", "preset_id", "user_id"]
''')
    (w / "cfg_result.toml").write_text(f'''FILE_AHEAD = "RWKV-short-secs"
FILE_IMM = "RWKV-P-short-secs"
MODEL_PATH = "pretrain/{ckpt}"
DEVICE = "{device}"
DTYPE = "{dtype}"
DATASET_LMDB_PATH = "test_db"
DATASET_LMDB_SIZE = 60_000_000_000
LABEL_FILTER_LMDB_PATH = "label_filter_db"
LABEL_FILTER_LMDB_SIZE = 2_000_000_000
RAW = true
RAW_DB_PATH = "raw/result_db"
RAW_DB_SIZE = 20_000_000_000
USER_START = {start}
USER_END = {end}
NUM_FETCH_PROCESSES = 1
''')


def export(work: Path, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(work / "raw" / "RWKV-P-short-secs.jsonl") as f:
        for line in f:
            d = json.loads(line)
            np.savez(out / f"u{d['user']}.npz", review_th=np.asarray(d["review_th"], np.int64),
                     p=np.asarray(d["p"], np.float64), y=np.asarray(d["y"], np.float64),
                     p_all=np.asarray(d["p_all"], np.float32))
            n += 1
    return n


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
    a = ap.parse_args(argv)
    if a.start <= 2000 or a.end >= 9000:
        raise ValueError("users 1-2000 and >= 9000 are test sets; not run here")
    work = Path(a.work)
    if not work.exists():
        shutil.copytree(SRSB, work, ignore=shutil.ignore_patterns(".git", "result", "result-20k", "plots", "notebook",
                                                                  "__pycache__"))
    (work / "raw").mkdir(exist_ok=True)
    (work / "_run_label.py").write_text(RUN_LABEL)
    (work / "_run_result.py").write_text(RUN_RESULT)
    write_configs(work, Path(a.data).resolve(), a.start, a.end, a.device, a.procs)
    env = dict(os.environ, PYTORCH_JIT="0", PYTHONPATH=os.pathsep.join(p for p in [a.extra_path, "."] if p))
    py = sys.executable
    for cmd in ([py, "_run_label.py", "--config", "cfg_label.toml"],
                [py, "-m", "rwkv.data_processing", "--config", "cfg_data.toml"],
                [py, "_run_result.py", "--config", "cfg_result.toml"]):
        print("RUN", " ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, cwd=work, env=env, check=True)
    n = export(work, Path(a.out))
    print(f"exported {n} users to {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
