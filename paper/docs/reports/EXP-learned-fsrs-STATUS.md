# Experiment status: GBDT with learned FSRS (2026-11-17, ~02:20 local time)

This is an experiment on branch **exp/gbdt-learned-fsrs**, at commit 1817951. BayesianScheduler is untouched.
It uses VALIDATION ONLY (the EVALUATION 11.3 split), so the test set is not used.

## Running overnight on Kaggle (2 notebooks, parallel)
| Notebook | Experiment | Script |
|---|---|---|
| kaggle.com/code/amalverma27/notebook8f676349c8 (Version 3) | 5.A two-stage: per-user optimised FSRS weights (fit on FIT rows) → FSRS features → frozen GBDT | `fsrs_benchmark/experiments/run_val_gbdt_fsrsopt.py` |
| kaggle.com/code/amalverma27/notebookbe7b428099 (Version 1) | 5.B joint: shared FSRS weights and GBDT, 3 alternating rounds (p = sigmoid(logit R_w + F)) | `fsrs_benchmark/experiments/run_val_gbdt_joint.py` |

- Each notebook runs Anki (100 users, downloaded with the HF_TOKEN secret) and then the Duolingo dev sample (5,000 users, from the cache inside the dataset zip).
- Code dataset: private `amalverma27/axiom-exp-code` (axiom_exp_code.zip).
- Outputs are in `/kaggle/working/exp/`: `summary_{fsrsopt,joint}_{anki,duolingo}.json`, `val_preds_*.parquet` and `log_{anki,duolingo}.txt`.

## How to collect
1. Open each notebook's Output tab and click the file in the tree under exp/.
2. The preview's download icon opens a signed storage.googleapis.com URL in a new tab. Fetch that URL with curl. Sibling files need their own signed URL, because swapping the name breaks the signature.
3. Save the files to `Axiom/results/exp_learned_fsrs/`.

## How to read the results
- In `summary_*.json`, `vs_gbdt_base` holds the paired user bootstrap (95% CI) of each variant minus the frozen GBDT, on the same validation rows.
- 5.A result: `gbdt_fsrsopt`.
- 5.B result: `joint_r2`, which was fixed in advance as the last round. `joint_r0` and `joint_r1` are reported for transparency.
- Sanity check: Anki `gbdt_base` validation log loss should be about 0.3614 (EVALUATION 11.4(d)).

## Known risk
All old HF tokens were deleted at about 02:16, at the user's request, while notebook 1 was about 4 minutes into its run.
- If notebook 1's Anki download had not finished, its Anki stage fails, but its Duolingo stage still runs. In that case, re-run notebook 1 with the HF_TOKEN secret, which now holds the new token `kaggle-exp`.
- The local `~/.cache/huggingface/token` is now invalid. Create a new token before any local Anki download.

## Then
- Write a short report.
- If either variant WINS on validation on both datasets, ask the user before any test-set run (it would be a third look).
- Merge nothing into BayesianScheduler without the user's say.
