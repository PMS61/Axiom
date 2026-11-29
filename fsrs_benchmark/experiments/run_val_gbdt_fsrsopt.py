"""Experiment 5.A (two-stage), VALIDATION ONLY: per-user optimised FSRS-6 weights -> FSRS state features -> GBDT.

    python -m fsrs_benchmark.experiments.run_val_gbdt_fsrsopt --dataset anki --out results/exp_learned_fsrs --workers 4

1. FSRSModel(optimize=True) is fitted per user on FIT rows only (is_train after make_validation_split).
2. The frozen GBDT is trained twice on the same FIT rows: baseline (default FSRS weights in the card replay) and
   fsrsopt (each user's optimised weights in the replay). Users that fell back keep the defaults.
3. Both are scored on the validation rows; paired user bootstrap of fsrsopt - baseline.
"""
import argparse

from fsrs_benchmark.experiments.exp_common import Timer, load_events, save, score, user_group
from fsrs_benchmark.models.fsrs_model import FSRSModel
from fsrs_benchmark.models.gbdt import FROZEN_KWARGS, GBDT, base_features


def run(dataset, outdir, workers=4, n_users=None):
    t = Timer()
    ev = load_events(dataset, n_users)
    print(f"{dataset}: rows {len(ev)}, fit {int(ev.is_train.sum())}, val scored {int(ev.scored.sum())}, "
          f"users {ev.user_id.nunique()}", flush=True)
    t.mark("load")
    ug = user_group(dataset)
    fs = FSRSModel(optimize=True, n_workers=workers).fit(ev)   # fit() reads is_train (FIT) rows only
    t.mark("fsrs_fit")
    preds = {}
    base0 = base_features(ev, user_group=ug)
    m0 = GBDT(seed=0, user_group=ug, **FROZEN_KWARGS).fit(ev, base0)
    preds["gbdt_base"] = m0.predict(ev, base0)
    t.mark("gbdt_base")
    base1 = base_features(ev, user_group=ug, fsrs_params=fs.params_)
    m1 = GBDT(seed=0, user_group=ug, **FROZEN_KWARGS).fit(ev, base1)
    preds["gbdt_fsrsopt"] = m1.predict(ev, base1)
    t.mark("gbdt_fsrsopt")
    fo = FSRSModel(optimize=True, n_workers=workers)
    fo.params_, fo.fallback_ = fs.params_, fs.fallback_
    preds["fsrs_opt"] = fo.predict(ev)
    t.mark("fsrs_opt_predict")
    summary = score(ev, preds, "gbdt_base")
    summary.update(dataset=dataset, experiment="5.A two-stage", fsrs_fallback_users=len(fs.fallback_),
                   rounds={"gbdt_base": int(m0.best_iter_), "gbdt_fsrsopt": int(m1.best_iter_)}, seconds=t.log)
    save(outdir, dataset, "fsrsopt", ev, preds, summary)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["anki", "duolingo"], required=True)
    ap.add_argument("--out", default="results/exp_learned_fsrs")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n_users", type=int, default=None)
    a = ap.parse_args(argv)
    run(a.dataset, a.out, a.workers, a.n_users)


if __name__ == "__main__":
    main()
