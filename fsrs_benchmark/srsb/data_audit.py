"""Data-noise audit of anki-revlogs-10k (analysis only, no model selection).

Per user: possible noise indicators in the raw revlog, then where the log-loss gap between our final model
(GBDT + online layer) and RWKV-Instant sits with respect to those indicators.

Usage: .venv/bin/python -m fsrs_benchmark.srsb.data_audit --users 1-1000 --out results/srsb_beat/audit
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data/anki10k")


def user_stats(uid):
    p = DATA / "revlogs" / f"user_id={uid}" / "data.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p)
    d = d.reset_index(drop=True)
    d["row"] = np.arange(len(d))
    n = len(d)
    first = d["elapsed_days"] == -1
    # a card's earlier rows; a "first" row on a card that already had rows = reset to new (Forget / reschedule)
    seen_before = d.groupby("card_id").cumcount() > 0
    reset = first & seen_before
    scored = (d["elapsed_days"] >= 1) & ~first
    s = d[scored]
    y = (s["rating"] > 1)
    dur = d["duration"]
    dup = d.duplicated(["card_id", "day_offset", "rating", "duration", "elapsed_seconds"]).mean()
    # elapsed_days vs day_offset difference of consecutive rows of a card
    g = d.sort_values(["card_id", "row"])
    prev_day = g.groupby("card_id")["day_offset"].shift()
    nf = g["elapsed_days"] >= 0
    diff = (g["day_offset"] - prev_day)[nf & prev_day.notna()]
    el = g["elapsed_days"][nf & prev_day.notna()]
    el_mismatch = float((np.abs(diff - el) > 1).mean()) if len(el) else np.nan
    # elapsed seconds that disagree with elapsed days (more than 1 day apart)
    es = g["elapsed_seconds"][nf & prev_day.notna()]
    sec_mismatch = float((np.abs(es / 86400 - el) > 1.5).mean()) if len(el) else np.nan
    days = np.sort(d["day_offset"].unique())
    gaps = np.diff(days) if len(days) > 1 else np.array([0])
    per_day = d.groupby("day_offset").size()
    sr = s["rating"].value_counts(normalize=True)
    # same-day reviews (elapsed 0, not first)
    same_day = ((d["elapsed_days"] == 0) & ~first).mean()
    # outcome run-lengths on scored rows: long all-success streaks per user (button mashing)
    return dict(
        user=uid, n_rows=n, n_scored=int(scored.sum()), n_cards=d["card_id"].nunique(),
        frac_first=float(first.mean()), frac_reset=float(reset.mean()), frac_dup=float(dup),
        frac_same_day=float(same_day),
        again_rate=float(1 - y.mean()) if len(s) else np.nan,
        hard_share=float(sr.get(2, 0)), easy_share=float(sr.get(4, 0)), good_share=float(sr.get(3, 0)),
        dur_zero=float((dur <= 0).mean()), dur_fast=float(((dur > 0) & (dur < 1000)).mean()),
        dur_ge60=float((dur >= 60000).mean()), dur_cap60=float((dur == 60000).mean()),
        dur_median_s=float(dur[dur > 0].median() / 1000) if (dur > 0).any() else np.nan,
        el_mismatch=el_mismatch, sec_mismatch=sec_mismatch,
        active_days=len(days), max_break_days=int(gaps.max()), mean_reviews_per_day=float(per_day.mean()),
        max_reviews_per_day=int(per_day.max()),
        scored_dur_fast=float((s["duration"] < 1500).mean()) if len(s) else np.nan,
    )


def parse_users(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def load_metric(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        rows[r["user"]] = (r["size"], r["metrics"]["LogLoss"], r["metrics"].get("AUC", np.nan))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", default="1-1000")
    ap.add_argument("--out", default="results/srsb_beat/audit")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    users = parse_users(a.users)
    with Pool(a.workers) as p:
        st = [r for r in p.map(user_stats, users) if r]
    df = pd.DataFrame(st).set_index("user")
    ours = load_metric("results/srsb_beat/final/online_test1000.jsonl")
    rwkv = load_metric("external/srs-benchmark/result/RWKV-P.jsonl")
    fsrs = load_metric("external/srs-benchmark/result/FSRS-6-short.jsonl") if Path(
        "external/srs-benchmark/result/FSRS-6-short.jsonl").exists() else {}
    for u in df.index:
        if u in ours and u in rwkv:
            df.loc[u, "size"] = ours[u][0]
            df.loc[u, "ll_ours"], df.loc[u, "ll_rwkv"] = ours[u][1], rwkv[u][1]
            df.loc[u, "auc_ours"], df.loc[u, "auc_rwkv"] = ours[u][2], rwkv[u][2]
            if u in fsrs:
                df.loc[u, "ll_fsrs"] = fsrs[u][1]
    df["gap"] = df["ll_ours"] - df["ll_rwkv"]
    df.to_csv(out / "user_audit.csv")

    lines = [f"# Data-noise audit, users {a.users} ({len(df)} users)\n", "## Prevalence (share of users / rows)\n"]
    tot = df["n_rows"].sum()
    def wmean(c): return float((df[c] * df["n_rows"]).sum() / tot)
    for c, label in [("frac_dup", "exact duplicate rows"), ("frac_reset", "card reset to new after reviews"),
                     ("dur_zero", "duration 0"), ("dur_fast", "duration under 1 s"),
                     ("dur_cap60", "duration exactly 60 s (cap)"), ("dur_ge60", "duration 60 s or more"),
                     ("el_mismatch", "elapsed_days disagrees with day_offset by >1"),
                     ("sec_mismatch", "elapsed_seconds disagrees with elapsed_days by >1.5 d"),
                     ("frac_same_day", "same-day repeat reviews"), ("frac_first", "first reviews")]:
        lines.append(f"- {label}: row-weighted {wmean(c):.4f}; users with >5%: {(df[c] > 0.05).sum()}")
    lines.append(f"- users with Again rate < 2% on scored reviews: {(df['again_rate'] < 0.02).sum()}")
    lines.append(f"- users with Again rate > 40%: {(df['again_rate'] > 0.40).sum()}")
    lines.append(f"- users with Hard share > 30%: {(df['hard_share'] > 0.30).sum()}")
    lines.append(f"- users with a break > 180 days: {(df['max_break_days'] > 180).sum()}")

    m = df.dropna(subset=["gap"])
    w = m["size"]
    total_gap = float((m["gap"] * w).sum() / w.sum())
    lines.append(f"\n## Where the gap (ours - RWKV-Instant, weighted log loss = {total_gap:+.4f}) sits\n")
    lines.append("Users split into quintiles of each indicator; size-weighted gap per quintile (Q1 low ... Q5 high), "
                 "and Q5's share of the total gap.\n")
    lines.append("| Indicator | Q1 | Q2 | Q3 | Q4 | Q5 | Q5 share of gap |\n|---|---|---|---|---|---|---|")
    contrib = m["gap"] * w
    for c in ["again_rate", "hard_share", "easy_share", "frac_same_day", "frac_reset", "frac_dup", "dur_fast",
              "scored_dur_fast", "dur_ge60", "el_mismatch", "sec_mismatch", "max_break_days",
              "mean_reviews_per_day", "n_scored", "frac_first", "dur_median_s"]:
        x = m[c].rank(method="first")
        q = pd.qcut(x, 5, labels=False)
        vals = [float((m["gap"][q == k] * w[q == k]).sum() / w[q == k].sum()) for k in range(5)]
        share = float(contrib[q == 4].sum() / contrib.sum())
        lines.append(f"| {c} | " + " | ".join(f"{v:+.4f}" for v in vals) + f" | {share:.0%} |")
    lines.append(f"\nSpearman correlation of per-user gap with indicators:")
    for c in ["again_rate", "frac_same_day", "frac_reset", "dur_fast", "el_mismatch", "sec_mismatch", "hard_share"]:
        lines.append(f"- {c}: {m['gap'].corr(m[c], method='spearman'):+.3f}")
    # concentration: how many users carry the gap
    order = contrib.sort_values(ascending=False)
    cum = order.cumsum() / contrib.sum()
    lines.append(f"\nGap concentration: top 10 users carry {cum.iloc[9]:.0%}, top 50 carry {cum.iloc[49]:.0%}, "
                 f"top 100 carry {cum.iloc[99]:.0%} of the total gap; users where we beat RWKV: {(m['gap'] < 0).sum()}")
    (out / "audit_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
