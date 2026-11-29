# Research paper: final report (2026-11-17)

## What exists
- **Anonymous submission PDF**: `paper/build/main.pdf`, 10 pages. The body ended on page 9 at that date; after the 2026-11-22 update it ends on page 10 (see below). The abstract is 199 words, and the paper uses the official EDM template.
- **Camera-ready PDF**: `paper/build/main_camera.pdf`, 10 pages. It has the author block (Amal Verma, Vedaang Pagnis, Prathamesh Sankhe and Vaishvi Khandelwal of VJTI, Mumbai), but the author order, the emails, the supervisor's name, the acknowledgements and the code link are all placeholders (TBD).
- **Working title**: "Beating the Floor: A Leakage-Audited Benchmark of Recall Prediction for Spaced Repetition".
- **Build**: `cd paper && ./build.sh` builds both PDFs. `.venv/bin/python paper/scripts/check_paper.py` then checks that every number traces to `paper/FACTS.md`, that every number line is tagged, that nothing de-anonymises the submission, and the page count.
- **Regenerating everything from results**:
  1. `fsrs_benchmark/paper_export.py` writes `paper/data` and `FACTS.md`.
  2. `paper/scripts/make_tables.py` and `make_figures.py` write the tables and figures.
  3. `build.sh` builds the PDFs.

  `paper/scripts/README.md` gives the full order.

## Main findings (all from FACTS.md)
1. **Floors.** On Duolingo, a smoothed per-user constant (log loss 0.2723) beats FSRS-6 (optimised, 0.3003), v2, v3, LagLogit and HLR. Only GBDT (0.2588) and the Bayesian MCMC model v1 (0.2682) beat it, and v1 only by −0.0040 [−0.0045, −0.0035]. HLR does worse than the constant on both datasets.
2. **GBDT.** It beats FSRS-6 (optimised) on Anki (−0.0210, with a CI that excludes 0), and does so again on two more 100-user Anki samples (−0.0226 and −0.0210). On Duolingo the margin is −0.0415.
3. **srs-benchmark.** These are 1,000 held-out users, and all 1,000 match the benchmark's own test rows. The pooled GBDT scores 0.3211 (unweighted per-user mean), against 0.3580 for FSRS-6, 0.3441 for GRU and 0.2860 for RWKV-Instant. The size-weighted difference against FSRS-6 is −0.0235, with a 99% CI of [−0.0286, −0.0183]. GBDT ties RWKV-Curve and trails RWKV-Instant. Its boosting hit the round cap, so this is a lower bound.
4. **Leakage.** In the Duolingo traces, rows from the same session share a timestamp. Letting them see each other inflated validation log loss (0.2473 vs 0.2578). This pitfall is documented and fixed.

## How it was checked
- Every task had a Haiku builder and a separate Haiku verifier, with fix loops until the verifier reported NO FINDINGS.
- The verifiers recomputed the headline numbers independently.
- The paper checker was itself attacked with planted errors, and it caught every one.
- The full test suite was run file by file. The only failures are one known old test (`test_task52_54_verify.py::test_resume_config_records_thin_for_gpu_draws`) and one expected xfail.

## Commits (local, BayesianScheduler, NOT pushed)
d29dd07 … through the Phase 4 commit. See `git log --oneline` from d29dd07 onwards.

## 2026-11-22 update (Phase 5: final srs-benchmark results)
- **Pages.** Both PDFs: body on pages 1-10, references on pages 10-11. This supersedes the 2026-11-17 page count above. The abstract is 236 words (pdftotext of main.pdf, the words between ABSTRACT and Keywords).
- **Pre-registered result.** A benchmark-tuned LightGBM (63 leaves, 78 past-only features) with a per-user online layer reaches weighted log loss 0.2999 on 1,000 srs-benchmark test users (scored once). It is second among the published models, behind RWKV-Instant (0.2828). Paired differences with 99% user-bootstrap intervals: minus the GBDT alone -0.0052 [-0.0067, -0.0042]; minus RWKV-Curve -0.0143 [-0.0195, -0.0101]; minus FSRS-6 -0.0384 [-0.0442, -0.0333]; minus RWKV-Instant +0.0171 [+0.0154, +0.0191].
- **Validation gap (validation users 8001-8100 only, no test user).** RWKV-Instant's inputs matter most for sibling structure (+0.0150 when the ids are replaced), then exact timing and review state. On 87 users with reproduced predictions, keyed recall statistics and the per-user online layer together close 55% of the gap (weighted log loss difference against RWKV-Instant 0.0169 to 0.0075). Keyed statistics alone close less (0.0169 to 0.0086). They narrow the gap but do not close it. The RWKV-Instant ablations use 34 users; the sibling effect is an upper bound.
- **Claims not made.** No claim of beating or tying RWKV-Instant; no test-set claim for keyed statistics. (Speed numbers were added on 2026-11-27, see below.)
- **Detail.** `paper/docs/reports/phase-5.md`.

## 2026-11-27 / 2026-11-29 update (after the freeze)
- **Second test set.** The frozen final model scored once on srs-benchmark users 1001-2000: weighted log loss 0.2962, same order (RWKV-Instant ahead by +0.0160 [+0.0143, +0.0177]; ahead of RWKV-Curve by -0.0121 [-0.0175, -0.0078]). In Results and the Conclusion.
- **Speed.** The final model compiled with lleaves gives identical predictions and runs about 19.4 µs per review on one CPU thread, against 0.1 µs for compiled FSRS-6. In the Discussion.
- **Two last validation attempts (negative).** Sibling windows -0.0006 [-0.0013, -0.0001]; a 107,073-parameter Transformer 0.3136 alone, -0.0009 [-0.0023, +0.0004] in a blend. In Results.
- **Learned FSRS in GBDT (validation only, added 2026-11-29).** Per-user optimised FSRS-6 state (two-stage) ties the frozen GBDT; joint FSRS+GBDT fitting is slightly worse (Anki +0.0011, Duolingo +0.0023). It replaces the old "hybrid is a natural next step" sentence in the Discussion. Facts in the hand-written section of FACTS.md; the Duolingo numbers come from the Kaggle run recorded in EXP-learned-fsrs-RESULTS.md.
- **Pages.** Body still on pages 1-10, references 10-11. `check_paper.py`: 0 problems.
- **Branch.** Everything is on BayesianScheduler (merged 2026-11-29); the exp/* branches are superseded.

### Only the user can do
- Author order, emails, the supervisor's name and the acknowledgements in `paper/main_camera.tex` (all TBD).
- The code-release link, for the camera-ready version only.
- Check the EDM 2027 call when it is published, since the page limit and format rules are taken from the 2026 call.
- Revoke the Kaggle / Hugging Face token used for the remote runs, once the runs are finished.
- Commit and push: the work is uncommitted for the orchestrator to commit, and nothing has been pushed.

## What is missing / only the user can do
- **The EDM 2027 call for papers.** Check the page limit, the deadlines (expected around 8 Feb 2027 for abstracts and 15 Feb 2027 for papers) and the anonymity rules once the call is published. The paper currently has 9 body pages.
- **Authors.** Give the supervisor's name and the author order. Fill in the emails and the acknowledgements in `paper/main_camera.tex`.
- **Code release.** Decide whether to release the code. If so, push the branch or make a cleaned repo, then fill in the `\url{TBD}` in intro.tex (camera-ready only). Nothing has been pushed.
- **Kaggle.** The notebook `notebook8f676349c8` holds the `HF_TOKEN` secret, which is a read-only HF token named `kaggle-anki-paper`. Revoke it on Hugging Face (Settings → Tokens) when it is no longer needed. The private datasets `axiom-paper-code` and `axiom-paper-code-srsb` hold code only. The Anki data is downloaded at run time and never uploaded.
- **Optional, to strengthen the paper:**
  - re-run the srs-benchmark GBDT with more boosting rounds, since it hit the cap;
  - evaluate on more of the ~10k users;
  - run a scheduling simulation;
  - get a converged v1 chain.
- **Backlog.** See `paper/docs/BACKLOG.md`. The LOW items include the remaining overfull boxes under 10 pt and the rounding of one user-win share.
