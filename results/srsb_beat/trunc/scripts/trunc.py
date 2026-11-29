import sys, json, numpy as np, lightgbm as lgb
z = np.load(sys.argv[2]); X, y, u = z["X"], z["y"].astype(float), z["u"]
b = lgb.Booster(model_file=sys.argv[1])
def ll(p): p = np.clip(p, 1e-6, 1-1e-6); return -(y*np.log(p)+(1-y)*np.log1p(-p))
# per-user size-weighted == row mean; also paired user bootstrap vs full
full = ll(b.predict(X)); users = np.unique(u)
def peruser(v): return np.array([v[u==k].mean() for k in users]), np.array([(u==k).sum() for k in users])
fu, w = peruser(full)
rng = np.random.default_rng(0); B = [rng.integers(0, len(users), len(users)) for _ in range(1000)]
out = {"full_1047": round(float(full.mean()), 5)}
for k in [200, 400, 600, 700, 800, 900, 1000]:
    v = ll(b.predict(X, num_iteration=k)); ku, _ = peruser(v); d = ku - fu
    bs = [np.sum(w[i]*d[i])/w[i].sum() for i in B]
    out[k] = dict(LL=round(float(v.mean()), 5), diff=round(float(np.sum(w*d)/w.sum()), 5), ci=[round(float(np.quantile(bs, .005)), 5), round(float(np.quantile(bs, .995)), 5)])
    print(k, out[k], flush=True)
imp = b.feature_importance("split"); names = b.feature_name()
out["unused_features"] = [n for n, c in zip(names, imp) if c == 0]
print(json.dumps(out))
