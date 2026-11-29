"""Shared helpers for the learned-FSRS GBDT experiments (branch exp/gbdt-learned-fsrs). VALIDATION ONLY.

The validation split is the EVALUATION 11.3 split: within each user's TRAIN period, the first 80% of days are
FIT rows (is_train=True) and the last 20% are validation rows; test rows are dropped before anything else.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fsrs_benchmark import data, duolingo, metrics, split
from fsrs_benchmark.experiments.validation import make_validation_split

DUO_CSV = Path("data/duolingo/settles.acl16.learning_traces.13m.csv.gz")
DUO_URL = "https://dataverse.harvard.edu/api/access/datafile/3091087"
CACHE = Path("results/exp_learned_fsrs/cache")


def load_events(dataset, n_users=None):
    """Same development tables as Phases 6-7: Anki 100 users (seed 0, max 1000 cards); Duolingo 5,000-user dev
    sample with lexeme and raw timestamp. Built from raw data when no cache exists (Kaggle)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"{dataset}_events.parquet"
    if out.exists():
        ev = pd.read_parquet(out)
    elif dataset == "anki":
        p6 = Path("results/phase6_validation/cache/anki_events.parquet")
        if p6.exists():
            ev = pd.read_parquet(p6)
        else:
            paths = data.download_users(100, 0, "data/anki10k")
            ev = split.make_split(pd.concat([data.load_user(p) for p in paths], ignore_index=True),
                                  max_cards=1000, seed=0)
        ev.to_parquet(out, index=False)
    else:
        p7 = Path("results/phase7_validation/cache/duolingo_events_lex_ts.parquet")
        if p7.exists():
            ev = pd.read_parquet(p7)
        else:
            if not DUO_CSV.exists():
                import urllib.request
                DUO_CSV.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(DUO_URL, DUO_CSV)
            counts, t0 = duolingo.scan(DUO_CSV, DUO_CSV.parent / "duolingo_counts.parquet")
            users = duolingo.sample_users(counts, 5000, seed=0, min_rows=1)
            ev = split.make_split(duolingo.load_users(DUO_CSV, users, counts, t0, with_lexeme=True, with_ts=True),
                                  max_cards=10**9, seed=0)
        ev.to_parquet(out, index=False)
    if n_users:
        keep = np.sort(ev["user_id"].unique())[:n_users]
        ev = ev[ev["user_id"].isin(keep)]
    return make_validation_split(ev)


def user_group(dataset):
    return "row" if dataset == "anki" else "auto"


def score(events, preds, ref_name):
    """preds: {name: Series indexed by event_id}. Metrics per model and paired bootstrap of each vs ref_name."""
    sc = events[events["scored"]].set_index("event_id")
    ids = preds[ref_name].index
    y = sc.loc[ids, "y"].to_numpy()
    users = sc.loc[ids, "user_id"].to_numpy()
    out = {"n_scored": int(len(ids)), "n_users": int(len(np.unique(users))), "models": {}, "vs_" + ref_name: {}}
    for name, p in preds.items():
        p = p.loc[ids].to_numpy()
        out["models"][name] = {k: float(v) for k, v in metrics.summarize(y, p).items()}
        if name != ref_name:
            r = metrics.paired_bootstrap(users, y, p, preds[ref_name].loc[ids].to_numpy(), "log_loss",
                                         n_boot=1000, seed=0)
            out["vs_" + ref_name][name] = {k: float(v) for k, v in r.items()}
    return out


def save(outdir, dataset, tag, events, preds, summary):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(preds).rename_axis("event_id").reset_index().to_parquet(outdir / f"val_preds_{tag}_{dataset}.parquet")
    (outdir / f"summary_{tag}_{dataset}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


class Timer:
    def __init__(self):
        self.t = time.perf_counter()
        self.log = {}

    def mark(self, name):
        now = time.perf_counter()
        self.log[name] = round(now - self.t, 1)
        self.t = now
        print(f"[{name}] {self.log[name]} s", flush=True)
