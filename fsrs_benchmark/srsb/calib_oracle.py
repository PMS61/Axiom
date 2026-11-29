"""Oracle recalibration bound for the GBDT on validation 8001-8100: how much log loss ANY probability-adjusting layer
could gain at most (isotonic / per-user Platt fitted on the validation answers themselves). Analysis only."""
import json, numpy as np, lightgbm as lgb
from pathlib import Path
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from fsrs_benchmark.srsb import grade_target as GT, val_plus as V
data = Path("data/anki10k"); cols = json.loads(GT.FINAL_RUN_INFO.read_text())["features"]
b = lgb.Booster(model_file="results/srsb_grade/binary.model.txt")
P, Y, U = [], [], []
for u in range(8001, 8101):
    t = GT.load_user(u, data, V.cache_dir_for(data), Path("data/anki10k/seq_cache"), cols)
    m = t["test"]
    if not m.any(): continue
    P.append(np.clip(b.predict(t["X"][m]), 1e-6, 1-1e-6)); Y.append(t["y"][m]); U.append(np.full(m.sum(), u))
p, y, u = np.concatenate(P), np.concatenate(Y).astype(float), np.concatenate(U)
ll = lambda q: float(-np.mean(y*np.log(np.clip(q,1e-6,1-1e-6)) + (1-y)*np.log1p(-np.clip(q,1e-6,1-1e-6))))
z = np.log(p) - np.log1p(-p)
base = ll(p)
iso = IsotonicRegression(out_of_bounds="clip").fit(p, y).predict(p)
q_user = np.empty_like(p)
for k in np.unique(u):
    i = u == k
    if len(np.unique(y[i])) < 2: q_user[i] = np.clip(y[i].mean(), 1e-6, 1-1e-6); continue
    lr = LogisticRegression(C=1e6).fit(z[i, None], y[i]); q_user[i] = lr.predict_proba(z[i, None])[:, 1]
q_user_iso = np.empty_like(p)
for k in np.unique(u):
    i = u == k
    q_user_iso[i] = IsotonicRegression(out_of_bounds="clip").fit(p[i], y[i]).predict(p[i])
print(f"rows {len(y)}  H(y) per row {ll(np.full_like(p, y.mean())):.4f}")
print(f"GBDT                         {base:.4f}  AUC(pooled) {roc_auc_score(y, p):.4f}")
print(f"oracle global isotonic       {ll(iso):.4f}  gain {base-ll(iso):+.4f}")
print(f"oracle per-user Platt (a,b)  {ll(q_user):.4f}  gain {base-ll(q_user):+.4f}")
print(f"oracle per-user isotonic     {ll(q_user_iso):.4f}  gain {base-ll(q_user_iso):+.4f}")
print("gap to RWKV-Instant on these rows: 0.3138 -> 0.2966 = 0.0172")
