
import sys, time, json, numpy as np, pandas as pd, numba
from pathlib import Path
numba.set_num_threads(1)
from numba import njit
W = np.array([0.212,1.2931,2.3065,8.2956,6.4133,0.8334,3.0194,0.001,1.8722,0.1666,0.796,1.4835,0.0614,0.2629,1.6483,0.6014,1.8729,0.5425,0.0912,0.0658,0.1542])
@njit(cache=True)
def fsrs6(card, rating, el, n_cards, w, out):
    S = np.zeros(n_cards); D = np.zeros(n_cards); seen = np.zeros(n_cards, np.bool_)
    decay = -w[20]; f = 0.9 ** (1.0/decay) - 1.0
    for i in range(card.shape[0]):
        c = card[i]; g = rating[i]
        if not seen[c]:
            out[i] = np.nan
            S[c] = w[g-1]; D[c] = min(max(w[4] - np.exp(w[5]*(g-1)) + 1, 1.0), 10.0); seen[c] = True
            continue
        t = el[i]; s = S[c]; d = D[c]
        r = (1 + f * t / s) ** decay
        out[i] = r
        if t < 1:
            s2 = s * np.exp(w[17]*(g-3+w[18])) * s ** (-w[19])
        elif g == 1:
            s2 = min(w[11] * d ** (-w[12]) * ((s+1) ** w[13] - 1) * np.exp(w[14]*(1-r)), s)
        else:
            hp = w[15] if g == 2 else 1.0; eb = w[16] if g == 4 else 1.0
            s2 = s * (1 + np.exp(w[8]) * (11-d) * s ** (-w[9]) * (np.exp(w[10]*(1-r)) - 1) * hp * eb)
        dd = -w[6]*(g-3); d2 = d + dd*(10-d)/9
        d2 = w[7]*(w[4]-np.exp(w[5]*3)+1) + (1-w[7])*d2
        S[c] = max(s2, 0.001); D[c] = min(max(d2, 1.0), 10.0)

data = Path(sys.argv[1]); users = [int(u) for u in sys.argv[2].split(",")]
res = []
from fsrs import Scheduler, Card, Rating
from datetime import datetime, timezone, timedelta
for u in users:
    df = pd.read_parquet(data/"revlogs"/f"user_id={u}")
    df = df[df.rating.between(1,4)]
    codes, uniq = pd.factorize(df.card_id)
    card = codes.astype(np.int64); rating = df.rating.to_numpy(np.int64)
    el = df.elapsed_days.to_numpy(np.float64) if "elapsed_days" in df else df.elapsed_seconds.to_numpy(np.float64)/86400
    el = np.maximum(el, 0)
    out = np.empty(len(df))
    fsrs6(card[:100], rating[:100], el[:100], len(uniq), W, out[:100])   # compile
    best = 1e9
    for _ in range(5):
        t = time.perf_counter(); fsrs6(card, rating, el, len(uniq), W, out); best = min(best, time.perf_counter()-t)
    nb = best/len(df)*1e6
    # py-fsrs (pure Python library), first 20k reviews
    n = min(len(df), 20000)
    sch = Scheduler(enable_fuzzing=False); cards = {}; now = datetime(2020,1,1,tzinfo=timezone.utc)
    dsec = df.elapsed_seconds.to_numpy() if "elapsed_seconds" in df else None
    t = time.perf_counter()
    for i in range(n):
        c = card[i]
        if c in cards:
            cd, last = cards[c]; when = last + timedelta(days=float(el[i]))
            sch.get_card_retrievability(cd, when)
        else:
            cd = Card(); when = now
        cd, _ = sch.review_card(cd, Rating(int(rating[i])), when)
        cards[c] = (cd, when)
    py = (time.perf_counter()-t)/n*1e6
    res.append(dict(user=u, reviews=len(df), fsrs6_numba_us=round(nb,3), pyfsrs_us=round(py,1)))
    print(res[-1], flush=True)
tot = sum(r["reviews"] for r in res)
print(json.dumps({"ALL_numba_us": round(sum(r["fsrs6_numba_us"]*r["reviews"] for r in res)/tot,3),
                  "ALL_pyfsrs_us": round(sum(r["pyfsrs_us"]*r["reviews"] for r in res)/tot,1)}))
