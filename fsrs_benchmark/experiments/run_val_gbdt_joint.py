"""Experiment 5.B (joint FSRS + GBDT by alternating optimisation), VALIDATION ONLY.

    python -m fsrs_benchmark.experiments.run_val_gbdt_joint --dataset anki --out results/exp_learned_fsrs

Model: p = sigmoid(logit R_w(x) + F(x)), with R_w the FSRS-6 recall from shared weights w (21 numbers, one set
for all users) and F a LightGBM margin on the frozen GBDT features (whose FSRS group is replayed with w).
Round 0: w = FSRS-6 defaults. Each round: (1) train F with init_score = logit R_w on FIT rows (features from
the w-replay); (2) refit w by Adam on the FIT-row log loss with F held fixed. ROUNDS is fixed in advance (3)
and every round is reported; the last round is the result (no selection on validation).
Baselines on the same validation rows: the frozen GBDT (default features, no offset) and FSRS-6 with w only.
"""
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from fsrs.scheduler import DEFAULT_PARAMETERS, LOWER_BOUNDS_PARAMETERS, UPPER_BOUNDS_PARAMETERS

from fsrs_benchmark.experiments.exp_common import Timer, load_events, save, score, user_group
from fsrs_benchmark.models.gbdt import FROZEN_KWARGS, GBDT, Aggregates, base_features
from fsrs_benchmark.models.ours_v2 import S_MAX, S_MIN, _Seq

ROUNDS = 3
EPOCHS = 8
LR = 0.03
CHUNK_CARDS = 15000
P = 1e-6
LCLIP = 6.0   # clip logit R offsets (R near 1 on same-day replays otherwise gives logit ~14)


class SharedFSRS:
    """FSRS-6 replay in torch with one shared weight vector, w = w0 * exp(theta), clamped to py-fsrs bounds."""

    def __init__(self):
        self.w0 = torch.as_tensor(DEFAULT_PARAMETERS, dtype=torch.float32)
        self.lo = torch.as_tensor(LOWER_BOUNDS_PARAMETERS, dtype=torch.float32)
        self.hi = torch.as_tensor(UPPER_BOUNDS_PARAMETERS, dtype=torch.float32)
        self.theta = torch.zeros(21, requires_grad=True)

    def w(self):
        return (self.w0 * torch.exp(self.theta)).clamp(self.lo, self.hi)

    def replay(self, seq, offset, loss_rows, want_logit):
        """Returns (loss_sum, n_loss, logitR per row). offset/loss_rows are tensors aligned with seq rows."""
        w = self.w()
        loss, nl = torch.zeros(()), 0
        out = torch.full((seq.n_rows,), float("nan")) if want_logit else None
        S = D = None
        for k in range(seq.n_steps):
            n = seq.n_active[k]
            idx = seq.start[:n] + k
            g = seq.grade[idx]
            gf = g.float()
            if k == 0:
                S = w[g - 1].clamp(S_MIN, S_MAX)
                D = (w[4] - torch.exp(w[5] * (gf - 1)) + 1).clamp(1.0, 10.0)
                continue
            S, D = S[:n], D[:n]
            t = seq.gap[idx]
            decay = w[20].clamp(0.1, 0.8)
            factor = 0.9 ** (-1.0 / decay) - 1.0
            R = (1 + factor * t / S) ** (-decay)
            lg = torch.logit(R.clamp(P, 1 - P)).clamp(-LCLIP, LCLIP)
            if want_logit:
                out[idx] = lg.detach()
            m = loss_rows[idx]
            if m.any():
                pf = torch.sigmoid(lg[m] + offset[idx][m]).clamp(P, 1 - P)
                yv = seq.y[idx][m]
                loss = loss - (yv * torch.log(pf) + (1 - yv) * torch.log1p(-pf)).sum()
                nl += int(m.sum())
            Rc = R.clamp(1e-4, 1.0)
            hard = torch.where(g == 2, w[15], torch.ones_like(w[15]))
            easy = torch.where(g == 4, w[16], torch.ones_like(w[16]))
            inc = torch.exp(w[8]) * (11 - D) * S ** (-w[9]) * (torch.exp(w[10] * (1 - Rc)) - 1) * hard * easy
            S_rec = S * (1 + inc)
            S_fail = torch.minimum(w[11] * D ** (-w[12]) * ((S + 1) ** w[13] - 1) * torch.exp((1 - Rc) * w[14]),
                                   S / torch.exp(w[17] * w[18]))
            S_long = torch.where(g == 1, S_fail, S_rec)
            sti = torch.exp(w[17] * (gf - 3 + w[18])) * S ** (-w[19])
            sti = torch.where(g >= 2, sti.clamp(min=1.0), sti)
            S = torch.where(t < 1, S * sti, S_long).clamp(S_MIN, S_MAX)
            d_tmp = D + (10.0 - D) * (-(w[6] * (gf - 3))) / 9.0
            D = (w[7] * (w[4] - torch.exp(w[5] * 3) + 1) + (1 - w[7]) * d_tmp).clamp(1.0, 10.0)
        return loss, nl, out


def chunks_of(ev):
    nc = ev.groupby("user_id")["card_id"].nunique()
    out, cur, cnt = [], [], 0
    for u, c in nc.items():
        if cur and cnt + c > CHUNK_CARDS:
            out.append(cur); cur, cnt = [], 0
        cur.append(u); cnt += c
    if cur:
        out.append(cur)
    return [_Seq(ev[ev["user_id"].isin(us)], lambda a: np.zeros(len(a), np.int64), lambda d: np.zeros(len(d), bool))
            for us in out]


def logit_r_all(model, seqs):
    """logit R_w for every row (NaN on first reviews), as a Series by event_id."""
    ids, vals = [], []
    with torch.no_grad():
        for s in seqs:
            _, _, lg = model.replay(s, torch.zeros(s.n_rows), torch.zeros(s.n_rows, dtype=torch.bool), True)
            ids.append(s.event_id); vals.append(lg.numpy())
    return pd.Series(np.concatenate(vals), index=np.concatenate(ids)).sort_index()


def gbdt_margin(ev, w_np, init, ug, seed=0):
    """Train LightGBM (frozen settings) with init_score on FIT non-first rows; return (raw margin for all rows
    WITHOUT init, best_iter). Features use the w-replay for every user."""
    g = GBDT(seed=seed, user_group=ug, **FROZEN_KWARGS)
    params_all = {int(u): w_np for u in ev["user_id"].unique()}
    base = base_features(ev, user_group=ug, fsrs_params=params_all)
    g.names_ = g.feature_names(ev)
    g.agg_ = Aggregates(ev, base, g.m_user, g.m_lex)
    X = g.design(ev, base, g.agg_)[g.names_]
    y = ev["y"].to_numpy(float)
    rows = ev["is_train"].to_numpy(bool) & ~ev["is_first"].to_numpy(bool) & (ev["elapsed_days"].to_numpy() >= 1)
    users = ev["user_id"].to_numpy(np.int64)
    hold = (pd.util.hash_array(users + 7919 * (seed + 1)) % np.uint64(1000)) < np.uint64(int(g.holdout_frac * 1000))
    tr, ho = rows & ~hold, rows & hold
    init_np = np.clip(np.nan_to_num(init.loc[ev["event_id"].to_numpy()].to_numpy(), nan=0.0), -LCLIP, LCLIP)
    prm = dict(objective="binary", metric="binary_logloss", num_leaves=g.num_leaves, learning_rate=g.learning_rate,
               min_data_in_leaf=g.min_data_in_leaf, feature_fraction=g.feature_fraction, bagging_fraction=0.8,
               bagging_freq=1, lambda_l2=g.lambda_l2, num_threads=4, seed=seed, deterministic=True,
               force_row_wise=True, verbose=-1)
    if ho.sum() < 50 or tr.sum() < 50:        # tiny data (smoke tests): no inner holdout, as GBDT.fit does
        tr = rows
        b = lgb.train(prm, lgb.Dataset(X[tr], y[tr], init_score=init_np[tr]), min(g.max_rounds, 200))
    else:
        dtr = lgb.Dataset(X[tr], y[tr], init_score=init_np[tr])
        dho = lgb.Dataset(X[ho], y[ho], init_score=init_np[ho], reference=dtr)
        b = lgb.train(prm, dtr, g.max_rounds, valid_sets=[dho],
                      callbacks=[lgb.early_stopping(g.patience, verbose=False)])
    it = b.best_iteration or b.current_iteration()
    F = b.predict(X, num_iteration=it, raw_score=True)
    return pd.Series(F, index=ev["event_id"].to_numpy()).sort_index(), int(it)


def refit_w(model, seqs, F):
    opt = torch.optim.Adam([model.theta], lr=LR)
    rng = np.random.default_rng(0)
    hist = []
    for _ in range(EPOCHS):
        tot, nt = 0.0, 0
        for j in rng.permutation(len(seqs)):
            s = seqs[j]
            off = torch.as_tensor(np.nan_to_num(F.loc[s.event_id].to_numpy(), nan=0.0), dtype=torch.float32)
            opt.zero_grad()
            loss, nl, _ = model.replay(s, off, s.loss_flag, False)
            if nl == 0:
                continue
            (loss / nl).backward()
            opt.step()
            tot += float(loss.detach()); nt += nl
        hist.append(tot / max(nt, 1))
        print(f"    w epoch log loss {hist[-1]:.5f}", flush=True)
    return hist


def run(dataset, outdir, n_users=None):
    t = Timer()
    ev = load_events(dataset, n_users)
    ug = user_group(dataset)
    print(f"{dataset}: rows {len(ev)}, fit {int(ev.is_train.sum())}, val scored {int(ev.scored.sum())}", flush=True)
    sc_ids = np.sort(ev.loc[ev["scored"], "event_id"].to_numpy())
    # FSRS loss rows: FIT rows that are not first reviews (same rows the GBDT trains on)
    ev = ev.copy()
    seqs_fit_mask = lambda d: d["is_train"].to_numpy(bool) & ~d["is_first"].to_numpy(bool)
    seqs = []
    for s in chunks_of(ev):
        seqs.append(s)
    for s in seqs:
        d = ev.set_index("event_id").loc[s.event_id]
        s.loss_flag = torch.as_tensor(d["is_train"].to_numpy(bool) & ~d["is_first"].to_numpy(bool) & (d["elapsed_days"].to_numpy() >= 1))
    t.mark("load")
    preds = {}
    gb = GBDT(seed=0, user_group=ug, **FROZEN_KWARGS)
    b0 = base_features(ev, user_group=ug)
    gb.fit(ev, b0)
    preds["gbdt_base"] = gb.predict(ev, b0)
    t.mark("gbdt_base")
    model = SharedFSRS()
    rounds = []
    for r in range(ROUNDS):
        lgR = logit_r_all(model, seqs)
        w_np = model.w().detach().numpy().astype(np.float64)
        if r == 0:
            preds["fsrs_default_shared"] = pd.Series(1 / (1 + np.exp(-lgR.loc[sc_ids].to_numpy())), index=sc_ids)
        F, it = gbdt_margin(ev, w_np, lgR, ug)
        z = np.clip(lgR.loc[sc_ids].to_numpy(), -LCLIP, LCLIP) + F.loc[sc_ids].to_numpy()
        preds[f"joint_r{r}"] = pd.Series(np.clip(1 / (1 + np.exp(-z)), P, 1 - P), index=sc_ids)
        t.mark(f"round{r}_gbdt")
        hist = refit_w(model, seqs, F)
        rounds.append({"round": r, "gbdt_iter": it, "w_fit_logloss": hist, "w": w_np.round(4).tolist()})
        t.mark(f"round{r}_w")
    lgR = logit_r_all(model, seqs)
    preds["fsrs_joint_w_only"] = pd.Series(1 / (1 + np.exp(-lgR.loc[sc_ids].to_numpy())), index=sc_ids)
    preds = {k: v.loc[sc_ids].clip(P, 1 - P) for k, v in preds.items()}
    summary = score(ev, preds, "gbdt_base")
    summary.update(dataset=dataset, experiment="5.B joint (alternating)", rounds=rounds,
                   final_w=model.w().detach().numpy().round(4).tolist(), seconds=t.log,
                   note=f"result = joint_r{ROUNDS - 1} (fixed in advance); earlier rounds reported for transparency")
    save(outdir, dataset, "joint", ev, preds, summary)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["anki", "duolingo"], required=True)
    ap.add_argument("--out", default="results/exp_learned_fsrs")
    ap.add_argument("--n_users", type=int, default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(4)
    run(a.dataset, a.out, a.n_users)


if __name__ == "__main__":
    main()
