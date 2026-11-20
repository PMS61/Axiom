# Cheap sequence models: run status

## Phase 3 validation grid (launched 2026-11-19 ~23:20 IST, Kaggle, GPU T4 x2)
Code: Kaggle dataset `amalverma27/axiom-srsb-beat-code-v11` (= exp/srsb-seq at 55f5e8d, built from
`.playwright-mcp/code_v11.zip`). Train users 2301-3300 (1,000), validation 8001-8100, 4 epochs, chunk 8192,
batch 32 users. Cells: `/home/amal/fyp/.playwright-mcp/kaggle_seq_{a,b}_cell.py`.

| Notebook | Version | Runs (in order) | Status |
|---|---|---|---|
| notebook52e4915672 | v10 (scriptVersionId 371520261) | a_M, a_M_sw (grade_head+time_cycles+deck_slot+train_all_rows), a_S, a_L | key test OK, downloading |
| notebook3f6f101d42 | v10 | b_M, b_M_all (train_all_rows), b_S, b_L | started |

Outputs: /kaggle/working/results/<name>.jsonl (+ .run_info.json with compare vs published, .preds.npz, .model.pt, .log).
Next: collect, write validation_summary.md, then the 3,000-user step for the best size of each (Task 7 step 3-4).
GPU quota at launch: 23 h left this week.

## 2026-11-20 update: first launch FAILED, fix ready, relaunch pending
- Both v10 runs crashed right after the 27-min download: 6 users have no cards file on the Hub
  (2311, 2394, 2747, 2902, 3137, 8064); the empty directory was read as a table with no columns -> KeyError 'card_id'.
  Exit codes looked like 0 because of `| tee` (cells now use `set -o pipefail`).
- Fixed in b19e526 (events._read_opt returns None for missing/empty/keyless side tables; regression test).
- New code dataset uploaded: amalverma27/axiom-srsb-beat-code-v12. Cells updated to "v12":
  /home/amal/fyp/.playwright-mcp/kaggle_seq_{a,b}_cell.py.
- TODO: in notebook52e4915672 (A) and notebook3f6f101d42 (B): Add Input v12, paste the cell, GPU T4 x2, Save Version.

## 2026-11-20 relaunch
- notebook52e4915672 v11 (model A) and notebook3f6f101d42 v11 (model B) launched with code v12, GPU T4 x2,
  pipefail exit codes. Expect ~27 min download, then training.

## 2026-11-20 ~05:20: v11 stopped, v12 launched (code v13)

- v11 (A 371555690, B 371556030) ran 2 h with no epoch: the per-user event build calls srs-benchmark's
  UserDataLoader (~25 s/user, one core), so 1,100 users = ~7 h of preprocessing before training. Stopped both.
- Fix (commits 86ac1fc, 03c4545): `seq/build_cache.py` builds the cache with one process per core (spawn);
  run.py skips download/raw checks for cached users; progress lines during event build and every 8 batches.
  139 seq tests pass. Code dataset `axiom-srsb-beat-code-v13`.
- v12 (both notebooks, GPU T4 x2): build cache 2301-3300 + 8001-8100 with 4 workers (expect ~2 h), tar it to
  output (`seq_cache_t1000.tar`, reusable as input later), then the same 4 runs per model.
- Unused draft notebook `notebookb2289859b8` (editor would not render) can be deleted.

## 2026-11-20 ~07:50: v12 progress (A 371604133, B 371604583)

- Cache build worked: B 56 min, A 114 min (its HF download took 57 min), 0 failures.
- Training speed (GPU, 1,000 users, batch 32, chunk 8192): B 68 min/epoch (epoch-1 train loss 0.3148);
  A ~122 min/epoch. So each session fits only ONE 4-epoch run per model (b_M ~6 h in, a_M ~10 h in);
  the second run will hit the 12 h limit.
- Next launch (template `.playwright-mcp/kaggle_seq_v14_template.py`, needs code v14 = commit 5385965):
  reuse the cache tar from the other notebook's output, two runs at once (one per T4), time guard,
  validation summary printed to the log.

## 2026-11-20 afternoon: v12 results, GPU quota exhausted

- Outputs DO survive the 12 h timeout (a_M finished scoring just in time; b_M_all / a_M_sw were cut off).
- Validation (8001-8100): a_M 0.3225 (AUC 0.761, 111k params), b_M 0.3258 (AUC 0.723, 10k params); RWKV-Instant
  0.2966; GBDT alone 0.3138. Full table: `validation_summary.md`. Results and preds in `v12/`.
- Scoring was ~4 h one user at a time -> batched (commit d6d60b3). Model B grade head added (37fa2da).
- Kaggle GPU quota (30 h/week) used up; resets ~2026-11-21 05:00 IST. Ready to launch then:
  `.playwright-mcp/kaggle_seq_v15_a.py` (a_M_long = max_events 65536 + a_M_grade, two GPUs; model A notebook already has v15 + B's
  output attached and the cell set). Running now on CPU (no quota): b_M_grade in notebook3f6f101d42 v13.

## 2026-11-20 ~20:40 IST

- b_M_grade on CPU (notebook3f6f101d42 v13) stopped: CPU epoch ~3.4 h, 3 epochs would end just past the 12 h limit.
  The grade-head test moves to model A on GPU (a_M_grade, queued).
- notebook3f6f101d42 v14 (CPU, no quota): builds the event cache for 2301-5300 + 8001-8200 (3,200 users) and saves
  `seq_cache_all3200.tar` as output (expect ~5-6 h). GPU sessions then attach that output and skip the 1-2 h rebuild;
  it also covers the 3,000-user step.
- Calibration check: oracle per-user recalibration gains only 0.003 of the 0.017 gap -> the gap is ranking.

## 2026-11-20 ~22:30 IST: upstream srs-benchmark update

- external/srs-benchmark fast-forwarded 4ddb9fd -> 57c0b07 ("Speed up data preprocessing 17-52x with
  bit-identical outputs", #362; plus a README fix). Checked: user_events for 2001, 8011, 8002 are identical to the
  existing cache; 2001 now 1.0 s instead of ~25 s. 60 seq/fx tests pass. The next Kaggle code dataset must include
  this version (cache builds become minutes, not hours) and the RWKV checkpoints (pretrain/RWKV_*.pth).
- RWKV checkpoint reproduction (RNN mode, CPU): user 8052 LL 0.00433 (published 0.00445), user 8011 LL 0.4265 /
  AUC 0.775 (published 0.4270 / 0.774); our GBDT on 8011: 0.4402 / 0.756.
