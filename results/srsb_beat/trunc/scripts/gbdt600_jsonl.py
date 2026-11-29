import json, sys, numpy as np, lightgbm as lgb
from pathlib import Path
from fsrs_benchmark.srsb import grade_target as GT, val_plus as V, run_gbdt as R
cols = json.loads(Path("results/srsb_beat/sweep_a_l63_side.jsonl.run_info.json").read_text())["features"]
b = lgb.Booster(model_file="results/srsb_beat/sweep_a_l63_side.jsonl.model.txt")
data = Path("data/anki10k"); out = []
for u in range(8001, 8101):
    t = GT.load_user(u, data, V.cache_dir_for(data), data/"seq_cache", cols); m = t["test"]
    if not m.any(): continue
    p = np.clip(b.predict(t["X"][m], num_iteration=int(sys.argv[2])), 1e-6, 1-1e-6)
    out.append(json.dumps({"metrics": R.user_metrics(t["y"][m].astype(float), p, t["meta"][m].reset_index(drop=True)), "user": u, "size": int(m.sum())}))
Path(sys.argv[1]).write_text("\n".join(out) + "\n"); print("wrote", len(out))
