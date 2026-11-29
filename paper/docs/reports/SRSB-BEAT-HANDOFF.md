# SRS-Beat handoff (2026-11-18 ~18:00 IST) — read this first

## Goal and rules
- Goal: beat **RWKV-Instant** on srs-benchmark (`--algo FSRS-6 --short` test folds; published per-user file
  `external/srs-benchmark/result/RWKV-P.jsonl`). Plan + all user decisions: `paper/docs/SRSB_BEAT.md` (read its
  "Decisions" section). Design notes: `paper/docs/SRSB_ARCH.md`. Results table: `paper/docs/reports/SRSB-BEAT-RESULTS.md`.
- Repo `/home/amal/fyp/Axiom`, branch **exp/srsb-beat** (temp branch; commit locally, never push). Python `.venv/bin/python`.
- **Users 1-1000 = final test set: never touched.** The final test runs ONCE and only after the user's OK.
- Validation users **8001-8100** (8001-8300 reserved). Training users come from 2001-8000 / 9001-9999.
- Choose settings on 8001-8050, report on 8051-8100 (or cross-fit by user halves). Every feature is past-only.
- **Small runs only** (about 150-300 train users) until something beats RWKV-Instant on validation.
- PC has 19 GB RAM: **one heavy local job at a time**; the PC is shared with the "CPAD lab mini project" session
  (they message before heavy work; take turns). Lessons: memory note `colab-kaggle-runbook`.

## Where we are (validation 8001-8100, size-weighted log loss; gap = ours minus RWKV-Instant)
| Model | Gap | Files |
|---|---|---|
| GBDT+ (63 leaves, all features incl. umem, side tables fixed), 300 train users | +0.0174 | results/srsb_beat/sweep_a_l63_side.* |
| **+ online per-user layer (variant B, lr 0.003)** | **+0.0133** (held-out half +0.0118) | results/srsb_beat/online_adapt_side.* |
| + residual GRU (train users 2301-2500, 3 CPU epochs) | +0.0161 | results/srsb_beat/resid_gru_side.* |
| GBDT at 1500 train users (no side, no online) | +0.0151 | Kaggle notebook52e4915672 v3 output only |
| TAM (attention), 300 train users | ~0.008 WORSE than GBDT on 8001-8019 (partial) | Kaggle notebook3f6f101d42 v7 output |
RWKV-Instant: 0.2966 weighted / 0.2683 unweighted on these users; AUC gap is the bigger one (ours ~0.762 vs 0.796 weighted).
**Nothing beats RWKV-Instant yet.** GBDT line looks near its ceiling; per-user adaptation helps most.

## In progress
1. **Mixture of experts** (`fsrs_benchmark/srsb/moe.py`, commit d5f23cb): gate over experts (GBDT, GBDT+online,
   FSRS-6 R, GRU, TAM) with context features; logistic or small LightGBM gate; 2-fold cross-fit by user half.
   - KNOWN: `fsrs_benchmark/tests/test_moe.py` has 1 failing test (crossfit test, KeyError 'p_fsrs': the test
     frame lacks the column; a fix was attempted, check and finish).
   - Inputs needed: `online_adapt --dump_preds <parquet>` (per-row GBDT + online preds + context; heavy-ish local
     run, ~5 GB), GRU per-row preds (resid_gru has a saved model `results/srsb_beat/resid_gru_side.jsonl.model.pt`;
     add a dump/eval-only path if missing), TAM per-row preds (Kaggle notebook3f6f101d42 v7 output folder
     `/kaggle/working/tam_t300_v100.jsonl.preds/<uid>.parquet`, needs download).
2. **TAM eval-only** on Kaggle notebook3f6f101d42 **v7** (GPU, started ~13:55; at 14:20 it was 19/100 users,
   running LogLoss 0.2704 vs GBDT 0.2627 / RWKV-Instant 0.2464 on 8001-8019). Should be finished; read its log.

## Kaggle (Playwright Firefox, account amalverma27)
- Notebooks: notebook52e4915672 (TAM training v5; has HF secret but it holds the OLD token), notebook3f6f101d42.
- Runs are **token-free** now: data comes from private dataset `axiom-srsb-data-400` (users 2001-2300 + 8001-8100,
  revlogs/cards/decks). Code: datasets `axiom-srsb-beat-code-v5` (latest code incl. TAM GPU fix) .. v2.
- Code zip builder: `/tmp/claude-1000/-home-amal-fyp/0ec4f035-c6ee-4083-9604-bad6a2e7ad1c/scratchpad/build_kaggle_zip.sh`
  (scratch; may vanish). Notebook cells used: `/home/amal/fyp/.playwright-mcp/kaggle_*_cell.py`.
- Gotchas: pin packages (pandas==3.0.6 numpy==2.5.4 numba==0.68.0 statsmodels==0.15.0 scikit-learn==1.9.1
  lightgbm==4.6.0 fsrs==6.3.2 + `--no-deps fsrs-optimizer==6.5.0 pyrefly-shape-extensions==1.4.0`); Kaggle hides
  logs of FAILED versions, so wrap cells in try/except + print; a notebook-output input follows the source
  notebook's LATEST version; TAM `--eval_batch` > 512 runs out of GPU memory; datasets mount at
  `/kaggle/input/datasets/amalverma27/<name>/`.
- HF token: cycled on 2026-11-18; the working one is in `Axiom/.secrets/hf_token` (gitignored, never print it).
  It was pasted in chat once, so refresh it again on HF (settings/tokens -> Invalidate and refresh) when done.
  The assistant must not type tokens into web forms; the user pastes Kaggle secrets themselves.

## Ideas not tried yet
- Bigger/longer sequence model training (GRU/TAM on 1000+ users, GPU) — breaks the small-runs rule; ask the user.
- Online layer on top of the 1500-user GBDT (needs that model; it's only in notebook52e4915672 v3 output).
- Missing features: day of week, time within session.
