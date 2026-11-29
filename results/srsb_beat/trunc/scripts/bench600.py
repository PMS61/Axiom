import sys, time, json, numpy as np, lightgbm as lgb, lleaves
b = lgb.Booster(model_file=sys.argv[1]); b.save_model(sys.argv[2], num_iteration=int(sys.argv[5]))
z = np.load(sys.argv[3]); X = z["X"][:200000]
m = lleaves.Model(model_file=sys.argv[2]); t=time.perf_counter(); m.compile(cache=sys.argv[4]); c=time.perf_counter()-t
b6 = lgb.Booster(model_file=sys.argv[2])
t=time.perf_counter(); pl=b6.predict(X, num_threads=1); tl=(time.perf_counter()-t)/len(X)*1e6
t=time.perf_counter(); pc=m.predict(X, n_jobs=1); tc=(time.perf_counter()-t)/len(X)*1e6
pref = b.predict(X, num_iteration=int(sys.argv[5]), num_threads=8)
print(json.dumps({"compile_s": round(c,1), "lgb600_us": round(tl,2), "lleaves600_us": round(tc,2), "max_dp_vs_lgb600": float(np.max(np.abs(pc-pl))), "max_dp_vs_num_iteration": float(np.max(np.abs(pl-pref)))}))
