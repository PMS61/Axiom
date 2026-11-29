import sys, time, json, numpy as np, lightgbm as lgb, lleaves
model, npz, cache = sys.argv[1], sys.argv[2], sys.argv[3]
z = np.load(npz); X, y = z["X"], z["y"].astype(float)
b = lgb.Booster(model_file=model)
nt = b.num_trees(); print("trees", nt)
def ll(p): p = np.clip(p, 1e-6, 1-1e-6); return float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p)))
sub = slice(0, 200000)
t=time.perf_counter(); p_l = b.predict(X[sub], num_threads=1); t_l=(time.perf_counter()-t)/200000*1e6
m = lleaves.Model(model_file=model); t=time.perf_counter(); m.compile(cache=cache); print("compile s", round(time.perf_counter()-t,1))
t=time.perf_counter(); p_c = m.predict(X[sub], n_jobs=1); t_c=(time.perf_counter()-t)/200000*1e6
# small batches (one user's live call ~ 1 row)
xs = X[:2000]
t=time.perf_counter()
for i in range(2000): b.predict(xs[i:i+1], num_threads=1)
t_l1=(time.perf_counter()-t)/2000*1e6
t=time.perf_counter()
for i in range(2000): m.predict(xs[i:i+1], n_jobs=1)
t_c1=(time.perf_counter()-t)/2000*1e6
print(json.dumps({"us_per_row_batch": {"lightgbm": round(t_l,2), "lleaves": round(t_c,2)}, "us_single_row": {"lightgbm": round(t_l1,1), "lleaves": round(t_c1,1)}, "max_abs_dp": float(np.max(np.abs(p_l-p_c)))}))
# full-set loss lightgbm vs lleaves (all threads)
pa = b.predict(X); pc = m.predict(X)
print("LL lightgbm", ll(pa), "LL lleaves", ll(pc), "max_abs_dp_all", float(np.max(np.abs(pa-pc))))
