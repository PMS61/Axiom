# Paper backlog (LOW findings)

## Phase 1
- report.py:435-437: no check that events.parquet matches the predictions (stale events file -> silent wrong baselines). (Being fixed in 1.2.)
- report.py:387,401: "bold best" can land on a constant (Anki ECE 0.004 for const_global). (Being fixed in 1.2.)
- const_user is unsmoothed: on Duolingo 9,351 users have train rate 1.0 and 92 have 0.0, so const_user (0.3725) is worse than const_global (0.2792). 298,282 of 1,189,355 scored Duolingo rows fall back to global. Disclose in FACTS.md and the paper.
- test_report_constants_verify.py:69-71: leftover comment and redundant `events =` assignment.
- paper_export.py update_facts: a half marker (start marker without an end marker) appends a duplicate block; raise instead.
- paper_export.py: unused PAIRED_OUT/OVERALL/GAP constants; "Scored events" n is read from the first model's row.
- report.py check_events_match checks only scored rows; also check train count or cutoff against run_info.
- test_report_constants.py build_report tests take ~35 s each; mark them slow or cache them.
- Duolingo run_info.json "users_zero_train" (64254) is not defined anywhere; document it.
- metrics.py _paired_bootstrap_reference: two docstrings in a row; merge them.
- paper_export.py: smoothed-wins FACTS lines don't name their reference in the line itself.
- srs remove_outliers picks scored rows from full-user counts (shared with FSRS-6, so fair); mention in the paper.
- srsb jsonl omits smECE, precision@90 and recall@90.
- srsb TrainPool.parts holds all train X until finalize() (about 2x peak memory).
- FACTS 'frozen settings' claim for seed 0 hlr/fsrs cannot be checked from run_info (it only says resumed).
- Add the FSRS-opt fallback counts for seeds 1 and 2 (4 and 6 users) to FACTS.
- Figure captions still say 'Caption TODO' (fill in 3.4); the reliability_duolingo legend touches markers; the seeds table sits alone on page 3.
- paired.tex shows v3 Duolingo user win as 72% (0.7150, which rounds half-up); decide on one rounding rule.
- R-hat and ESS are undefined in models.tex:47 and discussion.tex:20.
- Audit F2: results/paper_duolingo/events.parquet lacks ts and lexeme; a GBDT rebuild from it silently uses day grouping and no lexeme group. Make it warn or fail.
- Optionally state the 19.5% calendar-later share of lexeme source rows (300-user audit sample) in limitations (e).
- (6.1) features_plus sib_days_since is a whole day_offset difference, not fractional (no absolute time in the stream).
- (6.1) data.download_side_tables: hf_hub_download with local_dir leaves a .cache folder in out_dir.
- (LOW, Phase 8) curve.py since_first_j = since_first(i) - el(i): exact only while elapsed_days equals the day difference (held on users 2001, 8002); use row j's since_first instead.
- (LOW, Phase 8) curve.py: `state` classed FROM_J (conservative); document the choice.

## Cheap sequence models (exp/srsb-seq), Phase 1 LOW items
- seq/events.py `_ctx` calls R._init_worker, which resets the global R._W (another loader in the same process is clobbered).
- seq/events.py log_user_gap_days spans reviews dropped by the max_seq_len*2 card cap (gap to the previous kept review); document.
- seq/events.py `np.clip(state, 0, 4)` maps invalid states to 4 silently instead of raising.
- seq/events.py cache files are created mode 0600 (mkstemp); chmod if the cache is shared.
- seq/events.py `_read_cache` recomputes silently on a corrupt cache (no log line).
- Pre-existing test failures found in the seq Phase 1 full-suite run (not seq code): test_moe.py::test_crossfit_scores_each_half_with_the_other_half_and_stays_in_range (8001-8006 in left set) and test_task52_54_verify.py::test_resume_config_records_thin_for_gpu_draws.
- seq train(): max_events=32768 cuts long users (2301 uses ~19k of ~78k loss rows per epoch); revisit when sizing Kaggle runs.
- seq/model_a.py: unused alias `ar_card`; update()/run_chunk() mutate the state dict in place (document); grade_head recomputes the trunk for aux_loss (reuse features); train.py keeps the graph of a no-loss chunk alive until the next chunk (memory only).
- seq model A speed (1 thread, M + all switches): predict ~0.55 ms/review, train ~2.5 ms/review on CPU.
- seq Phase 3 RISK: model B's synthetic check needed full-stream backprop (chunk 300 = whole stream); truncated chunks (75/150) failed. On real data a card's reviews are spread over thousands of events, so chunked training cuts the gradient through card memory for both A and B. Use the largest chunk that fits GPU memory and compare chunk lengths on validation.
- (Phase 5, LOW) FACTS srsb_test / srsb_gap prose intro lines have no (source:), same convention as other sections.
- (Phase 5, LOW) discussion.tex: PROTOCOL tag on the \needspace line is unnecessary.
- (Phase 5, LOW) page 8: some white space at the foot of the left column before Discussion (\needspace).
- (Phase 5, LOW) '13 largest users' is supported by results/srsb_rwkv/RESULTS.md (Coverage), not by a JSON file.
- (Phase 5, LOW) tab:srsb caption is long; 'The paper GBDT is pooled' could be shortened.
