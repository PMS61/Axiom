import json, sys, numpy as np
from pathlib import Path
from fsrs_benchmark.srsb import grade_target as GT, val_plus as V
cols = json.loads(Path("results/srsb_beat/final/gbdt_test1000.jsonl.run_info.json").read_text())["features"]
data = Path("data/anki10k"); X=[]; Y=[]; U=[]; W=[]
for u in range(8001, 8101):
    t = GT.load_user(u, data, V.cache_dir_for(data), data/"seq_cache", cols)
    m = t["test"]
    if not m.any(): continue
    X.append(t["X"][m]); Y.append(t["y"][m]); U.append(np.full(m.sum(), u))
np.savez(sys.argv[1], X=np.concatenate(X).astype(np.float64), y=np.concatenate(Y), u=np.concatenate(U))
print("rows", sum(len(y) for y in Y), "cols", len(cols))
