# FACTS.md — the single source of truth for the black book

Every number, claim and model description in the book MUST come from this file
(or from the result files it cites). If something is not here, do not write it.
Verified by the orchestrator on 2026-11-03 against the code and result files.

Repo root: `/home/amal/fyp/Axiom` (branch `BayesianScheduler`).

## 0. Project identity (front matter)

- Title: "A Continuous-Time Hierarchical Bayesian State-Space Model for Spaced
  Repetition: Pólya-Gamma Augmented Gibbs Sampling with Exact OU Discretisation"
  (short title for headers: "Bayesian State-Space Model for Spaced Repetition")
- Students (name — roll no., exactly as given by the user):
  - Amal Verma — 231080076
  - Vedaang Pagnis — 231080045
  - Prathamesh Sankhe — 231080061
  - Vaishvi Khandelwal — 231081074
- Department of Computer Engineering and Information Technology,
  Veermata Jijabai Technological Institute (VJTI), Mumbai. (Affiliated to University of Mumbai.)
- Placeholders (keep as macros in `config.tex`): \GuideName, \HODName,
  \PrincipalName/\DirectorName, \AcademicYear (default "2026--2027"), \Degree
  (default "Bachelor of Technology in Computer Engineering").

## 1. What the model actually is (from `AnkiFirstRun/dynamic_retention_dt.py`)

- One latent scalar state ψ_{n,t} (logit scale) per card sequence n, review t. d = 1.
- Dynamics: Ornstein-Uhlenbeck in continuous time, dψ = λ_{n,t}(μ_{n,t} − ψ)dt + σ dW.
  Exact discretisation over gap Δt (CLOSED FORM, scalar — no matrix exponential needed):
  - φ = exp(−λ_{n,t} Δt)
  - q = σ² (1 − exp(−2 λ_{n,t} Δt)) / (2 λ_{n,t})   (computed with expm1 for stability)
  - ψ_t = φ ψ_{t−1} + (1−φ) μ_{n,t} + w_t,  w_t ~ N(0, q)
  - First event of a sequence: φ = 0, q = init_state_var = 1.0 (prior N(μ, 1)).
  - Δt clipped to [0.01, 365] days.
- Rate with optional κ: λ_{n,t} = λ · exp(−κ C_{n,t}), C_{n,t} = log(1 + number of
  successful recalls BEFORE review t). κ = 0 in the "learned λ" variant.
  κ > 0 would mean decay slows with practice. The FITTED κ is NEGATIVE (−0.160 benchmark,
  −0.033 Exp 1), and its chain did not converge — so it is NOT interpretable. Never claim
  "practice slows decay was validated".
- Equilibrium mean: μ_{n,t} = b0 + α_u + β_i + γ_u · X_{n,t}, where X_{n,t} is the LAGGED
  OUTCOME (y of the previous review of the same card; 0 at first review). It is NOT a
  "practice covariate".
- Priors (code defaults): b0 ~ N(0, 100); α_u ~ N(0, τ²_α); β_i ~ N(0, τ²_β);
  γ_u ~ N(g0, τ²_γ); g0 ~ N(0, 100); τ² ~ Inverse-Gamma(2, 1) each;
  σ² ~ Inverse-Gamma(2, 0.5); log λ ~ N(log 0.05, 1.5²), λ ∈ (1e−4, 20);
  κ ~ N(0, 1), |κ| < 3.
- Observation: y ~ Bernoulli(sigmoid(ψ)). No extra observation-noise parameter R.
- Pólya-Gamma: ω ~ PG(1, ψ), drawn by a TRUNCATED infinite-sum series with 200 terms
  (`pg_sampler.py: sample_pg1`) — an approximation, NOT Devroye's exact sampler.
  Pseudo-observation z = (y − ½)/ω with variance 1/ω.
- One Gibbs sweep, in this order (`run()`):
  1. ω | ψ  (PG draws)
  2. ψ | ω, θ  via FFBS — Numba `@njit(fastmath=True)` kernel `_ffbs_step_numba`, scalar
     Kalman filter forward, backward sampling, floor 1e−12 on variances.
  3. b0, α, β, γ, g0 | ψ  — conjugate Gaussian draws (closed form), regressing the
     transition residual ψ_t − φψ_{t−1} on (1−φ)·design with variance q.
  4. τ²_α, τ²_β, τ²_γ — Inverse-Gamma conjugate draws.
  5. λ — RANDOM-WALK METROPOLIS-HASTINGS on log λ, 5 proposals per sweep, step size
     adapted during burn-in toward 30% acceptance; σ² integrated out in this MH target.
  6. κ (only +κ variant) — random-walk MH, 5 proposals per sweep.
  7. σ² — Inverse-Gamma conjugate draw.
  So the sampler is "Metropolis-within-Gibbs", NOT pure exact Gibbs.
- Default run: 2000 iterations, 1000 burn-in, thin 4 → 250 kept draws; seed 0; ONE chain.
- Prediction (`predict()`, one-step-ahead, parameters frozen): for each of up to 100
  posterior draws run a scalar Kalman filter on the test sequence; p_t =
  sigmoid(a / sqrt(1 + π R / 8)) (probit-style approximation of the logistic-normal
  integral); then update with the observed y using the PG mean weight
  E[ω] = tanh(a/2)/(2a) (an approximate, assumed-density update). Average p over draws.
  Cold-start cards/users use padding indices (zero effects) and the prior.
- Complexity per sweep: O(N_events) time and memory (d = 1).

### Things the draft claimed that are FALSE — must NOT appear as facts about our system
- Van Loan matrix-exponential method used (no; scalar closed form. May be mentioned ONLY
  as the general method for d > 1, explicitly "not needed for d = 1").
- Matrix drift A, dispersion L, Q_c, block matrix C, multidimensional ψ (we have d = 1).
- Inverse-Wishart (no; Inverse-Gamma).
- Joseph-form covariance update, SVD floor guard ε=1e−8 (no; scalar, floor 1e−12).
- "Exact" Gibbs, "eliminates Metropolis-Hastings", "no tuning" (λ, κ use adaptive MH).
- Devroye PG sampler (no; truncated 200-term series).
- Kalman SMOOTHING, log-marginal-likelihood comparisons, "synthetic orthonormal SDE
  benchmarks", "high missing-data ratio robustness" experiments (none were run).
- Observation noise variance R estimated (no such parameter).
- "Production-grade", "C-speed", "guarantees exact asymptotic sampling", "undeniable
  consensus", "revolutionized", "state-of-the-art advance" — remove hype.
- HOUM "relies on variational inference" — unverified, do not state their inference method.
- Typos: "Mumba" → Numba; "Bursett Settles" → Burr Settles & Brendan Meeder;
  "Mongoose MH" → delete; "passive passive".
- "260 unit tests" → see §6. "r = 0.9923 between independent runs" → it is between the
  two VARIANTS (ours vs ours+κ), not independent runs.
- Table 5.4 values for τ²_α (0.842), τ²_β (0.415), g0 (0.112) are WRONG — use §4.6.
- Table 5.5 ("Coefficient/Path Interweaving, 3/4 PASS") has NO supporting run — delete;
  use §5 instead. `TASK3_COEFFICIENT_REPORT.md` and `TASK3_FINAL_REPORT.md` do not exist.
- "Cuts ECE in half (0.050 vs 0.105)" and "67% bias reduction on 14–60d" come from
  EXPERIMENT 1 (§3), versus the LagLogit+Δt baseline — NOT from the FSRS benchmark.
- "Our model resolves long-gap miscalibration": in the benchmark it over-predicts at 61d+
  (bias +0.090); in Exp 1, HLR beats it at 14–60d. Say it honestly.
- Chapter numbering skipped Ch 4; §6.2 had sub-sections 6.1/6.2/6.3. Fix.

## 2. Datasets

### 2.1 Benchmark (Experiment 2): `open-spaced-repetition/anki-revlogs-10k` (Hugging Face, gated)
- 100 users sampled with seed 0; ≤ 1000 cards per user (seed 0).
- Event rules: drop rating 0 (manual reschedules); keep state 4 (filtered-deck reviews,
  real recall); drop cards whose first kept review is not "new"; y = 1 if rating > 1.
- Split: per-user cutoff = 80th percentile of that user's day_offset; train < cutoff.
- Scored events: test, not first review, elapsed_days ≥ 1. Others are history only.
- One-step-ahead: may use all history before event k (incl. earlier test outcomes), never k.
- Counts: users 100; cards 99,074; events 768,658; train 606,364; test 162,294;
  scored 95,400; recall on scored 0.831.
- Leakage test: flipping test labels does not change predictions for those events (tested).

### 2.2 Experiment 1 (preliminary, "Anki first run"): `AnkiFirstRun/train_data.parquet`, `test_data.parquet`
- Pre-processed Anki extract committed 2026-10-12 (commit 7281f7f); provenance not fully
  authenticated (see TASK3_DYNAMICS_REPORT.md). 20,000 sequences; 52,937 test events;
  overall test recall 0.858; median gap 5 d; 90th pct gap 38 d; max 2149 d.
- Only 200 MCMC iterations, single chain. Gap bins: 0–1d, 1–3d, 3–14d, 14–60d, 60d+.
- Source: `AnkiFirstRun/anki_second_run.txt` and `AnkiFirstRun/FYPUpdate3.pdf`.

## 3. Experiment 1 results (from anki_second_run.txt; LL = log loss, b = mean bias, A = AUC)

| Bin | n | recall | LagLogit+Δt | HLR | Dyn learned-λ | Dyn λ≈0 (no decay) | Dyn λ=5 (no memory) | Dyn +κ |
|---|---|---|---|---|---|---|---|---|
| 0–1d | 11364 | 0.757 | LL .371 b −.027 A .866 | LL 2.241 b +.243 A .500 | LL .405 b −.040 A .846 | LL .441 b −.080 A .830 | LL .398 b −.016 A .857 | LL .402 b −.038 A .849 |
| 1–3d | 8531 | 0.886 | .345 / −.110 / .780 | .492 / +.104 / .769 | .329 / −.089 / .780 | .397 / −.149 / .741 | .325 / −.082 / .776 | .328 / −.087 / .779 |
| 3–14d | 19130 | 0.902 | .350 / −.108 / .707 | .368 / +.068 / .596 | .337 / −.058 / .611 | .338 / −.072 / .655 | .332 / −.065 / .611 | .335 / −.057 / .615 |
| 14–60d | 9987 | 0.911 | .346 / −.155 / .801 | .266 / −.001 / .749 | .273 / −.051 / .762 | .283 / −.064 / .754 | .285 / −.067 / .748 | .272 / −.049 / .761 |
| 60d+ | 3925 | 0.745 | .472 / −.174 / .883 | .696 / −.232 / .728 | .420 / +.075 / .855 | .401 / +.008 / .864 | .440 / +.055 / .852 | .421 / +.075 / .854 |

Paired Δ log loss, Dyn learned-λ minus LagLogit+Δt (95% CI, * = excludes 0):
0–1d +0.0333 [+0.0107,+0.1115]*; 1–3d −0.0162 [−0.0332,+0.0123]; 3–14d −0.0129
[−0.0654,+0.0132]; 14–60d −0.0735 [−0.1032,−0.0573]*; 60d+ −0.0525 [−0.1390,+0.0270].
Δ AUC same comparison: 0–1d −0.020*; 3–14d −0.096*; 14–60d −0.039* (AUC is WORSE for Dyn).
λ ablation (overall, vs learned λ): λ≈0 ΔLL +0.0199 [+0.0031,+0.0343] (no decay is worse);
λ=5 ΔLL +0.0000 [−0.0181,+0.0071] (no-memory variant is NOT distinguishable).
κ vs learned λ overall: ΔLL −0.0014 [−0.0041,+0.0003] (not significant).
Overall ECE reported in FYPUpdate3 (from its reliability plot, not in the log):
Dyn learned-λ 0.050, LagLogit+Δt 0.105, HLR 0.108, Dyn λ≈0 0.082. Present as "reported in
the interim update"; the 14–60d bias falls from −0.155 to −0.051 (≈67% smaller in magnitude).
Exp 1 posterior (200 iters): λ 0.393 [0.339,0.471] ESS 3 R̂ 2.09 (time-scale 1/λ ≈ 2.5 d);
σ² 0.534 R̂ 2.10; b0 2.738 R̂ 2.67. NOT converged.
Honest reading: Dyn helps at 14–60d vs LagLogit (log loss, calibration), loses at 0–1d,
has worse AUC in several bins, HLR is best at 14–60d log loss, and the no-memory ablation
matches it. Preliminary only.

## 4. Experiment 2 results — FSRS benchmark (`results/full_u100_c1000/`)

### 4.1 Models
1. FSRS-6 default — py-fsrs 6.3.2, default 21 parameters.
2. FSRS-6 optimised — py-fsrs Optimizer per user on TRAIN; fallback to defaults if < 512
   informative train reviews (1 of 100 users: user 7171 with 292).
3. HLR — ported from Duolingo's official code; features sqrt(1+n_right), sqrt(1+n_wrong),
   bias; p = 2^(−Δt/h), h = 2^(θᵀx); no lexeme features. Settles & Meeder 2016 report
   HLR AUC 0.538 (HLR −lex 0.537) on Duolingo data (verified, Table 2 of settles.acl16.pdf).
4. Ours (learned λ, κ = 0). 5. Ours (+κ).

### 4.2 Overall (95,400 scored events) — `metrics.csv`
| Model | Log loss | Brier | AUC | ECE | RMSE(bins) | Mean bias |
|---|---|---|---|---|---|---|
| FSRS-6 default | 0.396 | 0.121 | 0.745 | 0.012 | 0.017 | +0.011 |
| FSRS-6 optimised | **0.379** | **0.117** | **0.777** | **0.009** | **0.014** | **−0.002** |
| HLR | 0.680 | 0.170 | 0.555 | 0.146 | 0.176 | +0.060 |
| Ours (learned λ) | 0.422 | 0.131 | 0.692 | 0.025 | 0.032 | +0.011 |
| Ours (+κ) | 0.422 | 0.131 | 0.693 | 0.026 | 0.032 | +0.011 |
(4-decimal values: FSRS opt LL 0.3794 AUC 0.7766 ECE 0.0091; FSRS def LL 0.3960 AUC 0.7449;
ours LL 0.4221 AUC 0.6921 ECE 0.0252; ours+κ LL 0.4219 AUC 0.6931; HLR LL 0.6805 AUC 0.5554 ECE 0.1464.)

### 4.3 By gap — log loss / AUC (n per bin: 1d 16,983; 2–3d 16,080; 4–14d 29,204; 15–60d 15,626; 61d+ 17,507)
| Gap | FSRS def | FSRS opt | HLR | Ours | Ours+κ |
|---|---|---|---|---|---|
| 1d | .409/.748 | .396/.769 | .942/.658 | .423/.708 | .423/.708 |
| 2–3d | .402/.730 | .389/.755 | .734/.637 | .426/.676 | .426/.677 |
| 4–14d | .369/.737 | .361/.760 | .555/.616 | .398/.680 | .398/.681 |
| 15–60d | .401/.725 | .374/.781 | .473/.599 | .419/.703 | .419/.705 |
| 61d+ | .418/.771 | .389/.817 | .771/.628 | .460/.763 | .460/.764 |
Model order is the same in every bin: FSRS opt > FSRS def > ours > HLR.
Per-gap mean bias: HLR +0.170 at 1d, −0.249 at 61d+; ours −0.006 at 1d, +0.090 at 61d+.
Full per-bin numbers: `metrics.csv` rows with scope = gap.

### 4.4 Calibration
Ours sits ABOVE the diagonal in middle bins (under-predicts recall): 0.5–0.6 bin predicts
0.555, observed 0.629. FSRS close to diagonal. Reliability data: compute from
`predictions.parquet` (columns event_id,user_id,card_id,y,elapsed_days,day_offset,
fsrs_default,fsrs_opt,hlr,ours,ours_kappa) with 10 equal-width bins.

### 4.5 Paired bootstrap (user-clustered, 1000 resamples, seed 0) — `paired.csv`
- Ours − FSRS opt: LL +0.043 [0.033,0.055]*, Brier +0.014 [0.011,0.019]*,
  AUC −0.084 [−0.110,−0.064]*, ECE +0.016 [0.001,0.027]*.
- Ours − FSRS default: LL +0.026 [0.013,0.042]*, AUC −0.053 [−0.087,−0.023]*.
- Ours − HLR: LL −0.258 [−0.314,−0.204]*, AUC +0.137 [0.075,0.203]*, ECE −0.121 [−0.142,−0.098]*.
- FSRS def − FSRS opt: LL +0.017 [0.008,0.025]*; ECE +0.003 [−0.010,0.019] (n.s.).
- Ours+κ − Ours: LL −0.0002 [−0.0008,+0.0004] (n.s.).
User wins (lower log loss, of 100): FSRS opt beats ours on 78; FSRS def beats ours on 68;
ours beats HLR on 86; ours+κ beats ours on 52.
ours vs ours+κ predictions: Pearson r 0.9923, max |diff| 0.0935 (95,400 events).

### 4.6 MCMC diagnostics (single chain, 250 kept draws; split R̂) — `diagnostics_ours*.json`
Ours: λ 1.871 [1.312,2.646] ESS 3.0 R̂ 2.44; σ² 0.204 [0.189,0.231] ESS 3.3 R̂ 2.07;
b0 2.332 ESS 3.9 R̂ 1.85; τ²_β 0.499 ESS 4.8 R̂ 1.88; g0 0.066 [−0.133,0.270] ESS 80.6 R̂ 1.00;
τ²_α 2.234 [1.673,2.879] ESS 250 R̂ 1.00; τ²_γ 0.993 [0.745,1.332] ESS 143 R̂ 1.06.
λ MH acceptance 0.240 post-burn-in.
Ours+κ: λ 1.455 [0.898,2.228] ESS 3.0 R̂ 2.38; κ −0.160 [−0.211,−0.076] ESS 3.5 R̂ 1.94;
σ² 0.257 ESS 9.3 R̂ 1.16; b0 2.317 ESS 4.4 R̂ 1.28; τ²_β 0.480 ESS 9.0 R̂ 1.26; g0 0.078 ESS 234;
τ²_α 2.25 ESS 250; τ²_γ 1.071 ESS 202. λ acceptance 0.271.
Gate: R̂ < 1.01 and ESS ≥ 400. NOT converged → ours' scores are provisional.
8000-iteration rerun (results/full_u100_c1000_long) was started 2026-10-22 and stopped at
sweep 1400/8000 (machine shut down); λ was still drifting upward (0.34 → 1.70). No result.

### 4.7 Timings (wall clock, one laptop core for ours; 8 workers for FSRS/HLR)
FSRS def fit 0 s / predict 99 s; FSRS opt fit 653 s / predict 99 s; HLR fit 45 s / 0.3 s;
Ours fit 27,530 s (≈7.6 h) / predict 1,266 s; Ours+κ fit 26,130 s (≈7.3 h) / 1,340 s.
About 14–15 s per sweep: 27,530 s / 2,000 sweeps ≈ 13.8 s in the benchmark fit; ≈ 15 s per sweep in the aborted long run (1,519 s for 100 sweeps).

## 5. Task 3 — sampler diagnostics study (`experiments/TASK3_*.md`, `model_diagnostics/`)
- Synthetic study (27 Oct 2026): 5 generating conditions × 2 datasets × 4 variants
  (full, no_practice, no_hierarchy, no_dynamics) × 4 chains = 160 chains, 2400 iters
  (1200 warmup). 640 outcomes/dataset. Gate: rank-normalised split R̂ < 1.01, bulk and
  tail ESS ≥ 400 for EVERY scalar. Result: **0/40 fits pass**.
  Mean held-out log loss: full 0.5910, no_practice 0.5915, no_hierarchy 0.6031,
  no_dynamics 0.5996 (all include failed fits; descriptive only).
- Longer chains (8000/4000): full max R̂ 1.040, min bulk ESS 155 (5 failing scalars);
  no_dynamics R̂ 1.005, min bulk ESS 386 (1 failing). Longer helps, does not fix.
- Sampler remedies (TASK3_SAMPLER_REPORT): blocked / joint / joint_blocked kernels.
  No full-model fit passes (0/12 across four kernels × three datasets); static
  (no_dynamics) fits pass with coefficient blocking; 6/20 passing fits overall, all static.
- Real Anki cohorts (TASK3_ANKI_REPORT): coefficient blocking lets both static cohorts pass
  (min bulk ESS 2,285 and 1,452 vs 49 and 271 for reference). Full model improves
  (cohort 1 R̂ 1.560/ESS 7.1 → 1.054/75.8; cohort 2 1.093/54.0 → 1.046/84.7) but does not pass.
  κ interval cohort 1 [−2.115,−0.050], cohort 2 [−2.049,1.319]; both chains fail.
- Identifiability: mean design matrices have 37 columns but rank 33 → four exact
  likelihood-null directions (nested additive shifts b0 + α_u + β_i). Population level
  (combined) mixes better than raw b0.
- Root-cause intuition (valid maths): for large λΔt, φ→0 and q→σ²/(2λ): only the ratio
  σ²/λ is informed → ridge between λ and σ². For small λΔt, φ≈1−λΔt, q≈σ²Δt, (1−φ)μ ≈ 0 →
  little information about λ. Binary outcomes are coarse.
- Innovation interweaving kernel (TASK3_DYNAMICS_REPORT): designed and implemented as an
  experimental pilot; NO results are available. Describe as future/in-progress only.
- Intra-day order audit: 2,348,660 adjacent card intervals, 945,560 same-day ties;
  177,986 intervals disagree by > 1 day between calendar gap and elapsed seconds.
  Exp-1 data provenance is not authenticated.

## 6. Software and testing
- Python 3.12, uv venv `.venv`; numpy, pandas, pyarrow, numba, scipy, matplotlib, pytest,
  huggingface_hub, fsrs[optimizer] (py-fsrs 6.x, torch).
- Packages: `fsrs_benchmark/` (data.py, split.py, metrics.py, run.py, report.py,
  supplementary.py, models/{fsrs_model.py, hlr.py, ours.py}, tests/), model in
  `AnkiFirstRun/dynamic_retention_dt.py`, `pg_sampler.py`, diagnostics in `model_diagnostics/`.
- Tests (recounted 2026-11-03, later in the day): `fsrs_benchmark/tests` collects 369 tests as of 2026-11-04 (367 on 11-03), of which 20 (18 earlier) belong to an experimental OursV2 model that is NOT part of this report (the non-OursV2 count stays 349) → the book states **349 tests for the reported pipeline**. Use the LaTeX macro \NumBenchTests (defined in config.tex) everywhere, never a literal number.
- UPDATE 2026-11-09 (orchestrator recount): `fsrs_benchmark/tests` collects 423 tests, including v2, v3 and GBDT, which ARE now reported (Exp 4). \NumBenchTests = 423 supersedes the 349 above.
  `model_diagnostics` — 32 test functions (four files need optional deps arviz/polyagamma not installed in .venv).
  (Older value 276 is superseded.)
- Metrics written from scratch: log loss (clip 1e−6), Brier, rank AUC (average ties),
  ECE (10 equal-width bins), RMSE(bins) (srs-benchmark style), mean bias, reliability data,
  user-clustered paired bootstrap.
- Commands:
  `.venv/bin/python -m fsrs_benchmark.run --n_users 100 --max_cards 1000 --seed 0 --iters 2000 --burn 1000 --workers 8 --run_name full_u100_c1000`
  `.venv/bin/python -m fsrs_benchmark.report --run_dir results/full_u100_c1000`
  `.venv/bin/python -m pytest fsrs_benchmark/tests -q`
- Hardware: laptop, 8 cores, 19 GB RAM; turbo disabled for long runs.

## 7. References — verified local PDFs (use these exact details)
- Settles, B., & Meeder, B. (2016). A trainable spaced repetition model for language learning. ACL 2016. (settles.acl16.pdf)
- Fordyce, A. L., Redick, T. S., Bedwell, J. P., & Karpicke, J. D. (2025). Individual differences in working memory and the benefit of retrieval practice. Journal of Memory and Language, 144, 104664.
- de Lima, M. F. R., & Buratto, L. G. (2024). Retrieval practice effect and individual differences: current status and future directions. Journal of Cognitive Psychology. doi:10.1080/20445911.2024.2354963
- Evans, P., Vansteenkiste, M., Parker, P., Kingsford-Smith, A., & Zhou, S. (2024). Cognitive load theory and its relationships with motivation: a self-determination theory perspective. Educational Psychology Review, 36, 7. doi:10.1007/s10648-023-09841-2
- Endres, T., Bender, L., Sepp, S., Zhang, S., David, L., Trypke, M., et al. (2025). Developing the Mental Effort and Load–Translingual Scale (MEL-TS) as a foundation for translingual research in self-regulated learning. Educational Psychology Review, 37, 5. doi:10.1007/s10648-024-09978-8
- Kukushkin, N. V., Carney, R. E., Tabassum, T., & Carew, T. J. (2024). The massed-spaced learning effect in non-neural human cells. Nature Communications. doi:10.1038/s41467-024-53922-x
- Guttesen, A. á V., Harrington, M. O., Fleming, M. K., Gaskell, M. G., & Cairney, S. A. (2026). Memory consolidation during sleep: a facilitator of new learning? Neuropsychologia, 221, 109320.
- Serra, M. J., Kaminske, A. N., Nebel, C., et al. (2025). The use of retrieval practice in the health professions: a state-of-the-art review. (Behavioral Sciences, per draft)
- Lee, J. W., & Jung, M. W. (2025). Memory consolidation from a reinforcement learning perspective. Frontiers in Computational Neuroscience, 18, 1538741. doi:10.3389/fncom.2024.1538741
Standard references (well known; safe to cite): Polson, Scott & Windle 2013 JASA 108(504):1339–1349;
Carter & Kohn 1994 Biometrika 81(3):541–553; Frühwirth-Schnatter 1994 J. Time Series Analysis
15(2):183–202; West & Harrison 1997 Bayesian Forecasting and Dynamic Models (2nd ed., Springer);
Särkkä & Solin 2019 Applied Stochastic Differential Equations (CUP); Ebbinghaus 1885;
Leitner 1972 So lernt man lernen; Wozniak SM-2 (1990, SuperMemo); Pimsleur 1967;
Gelman & Rubin 1992 Stat. Sci.; Vehtari et al. 2021 Bayesian Analysis (rank-normalised R̂);
Lam, Pitrou & Seibert 2015 (Numba, LLVM-HPC); Van Loan 1978 IEEE TAC 23(3):395–404;
Yu & Meng 2011 JCGS (ASIS interweaving); Ye, Su & Cao 2022 KDD "A stochastic shortest path
algorithm for optimizing spaced repetition scheduling" (FSRS origin);
open-spaced-repetition py-fsrs and anki-revlogs-10k (software/dataset, 2024–2026);
Walsh et al. 2018 Cognitive Science (PPE).
Unverified (from draft, no PDF): Zhou, Tejero-Cantero & Wu (2023) CCN, HOUM;
Zou et al. (2025) Cell Reports; Yang et al. (2025) Communications Biology; Guttesen et al.
(2025) Cognition. Cite with title/venue/year only (no DOI, no page numbers) and list them
in FINAL.md as "user must verify".

### 7.1 Titles for the standard references (verified by orchestrator)
- Polson, N. G., Scott, J. G., & Windle, J. (2013). Bayesian inference for logistic models using Pólya–Gamma latent variables. JASA 108(504), 1339–1349.
- Carter, C. K., & Kohn, R. (1994). On Gibbs sampling for state space models. Biometrika 81(3), 541–553.
- Frühwirth-Schnatter, S. (1994). Data augmentation and dynamic linear models. Journal of Time Series Analysis 15(2), 183–202.
- West, M., & Harrison, J. (1997). Bayesian Forecasting and Dynamic Models (2nd ed.). Springer.
- Särkkä, S., & Solin, A. (2019). Applied Stochastic Differential Equations. Cambridge University Press.
- Ebbinghaus, H. (1885). Über das Gedächtnis: Untersuchungen zur experimentellen Psychologie. Duncker & Humblot.
- Leitner, S. (1972). So lernt man lernen. Herder.
- Wozniak, P. A. (1990). Optimization of learning (SuperMemo SM-2 algorithm). Master's thesis, University of Technology in Poznań.
- Pimsleur, P. (1967). A memory schedule. The Modern Language Journal 51(2), 73–75.
- Gelman, A., & Rubin, D. B. (1992). Inference from iterative simulation using multiple sequences. Statistical Science 7(4), 457–472.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C. (2021). Rank-normalization, folding, and localization: an improved R-hat for assessing convergence of MCMC. Bayesian Analysis 16(2), 667–718.
- Lam, S. K., Pitrou, A., & Seibert, S. (2015). Numba: a LLVM-based Python JIT compiler. Proc. 2nd Workshop on the LLVM Compiler Infrastructure in HPC.
- Van Loan, C. F. (1978). Computing integrals involving the matrix exponential. IEEE Transactions on Automatic Control 23(3), 395–404.
- Yu, Y., & Meng, X.-L. (2011). To center or not to center: that is not the question—an ancillarity–sufficiency interweaving strategy (ASIS) for boosting MCMC efficiency. Journal of Computational and Graphical Statistics 20(3), 531–570.
- Ye, J., Su, J., & Cao, Y. (2022). A stochastic shortest path algorithm for optimizing spaced repetition scheduling. Proc. KDD 2022, 4381–4390.
- Walsh, M. M., Gluck, K. A., Gunzelmann, G., Jastrzembski, T., & Krusmark, M. (2018). Evaluating the theoretic adequacy and applied potential of computational models of the spacing effect. Cognitive Science 42(S3), 644–691. (This is the PPE paper; use this one.)
- Open Spaced Repetition (2024–2026). py-fsrs (software, https://github.com/open-spaced-repetition/py-fsrs) and anki-revlogs-10k (dataset, https://huggingface.co/datasets/open-spaced-repetition/anki-revlogs-10k).
- Zhou, H., Tejero-Cantero, Á., & Wu, C. M. (2023). The dynamic and structured nature of learning and memory (HOUM). CCN 2023 — unverified. HOUM = Hierarchical Ornstein–Uhlenbeck Model.
- Titles from the draft for the unverified ones: Zou et al. (2025) "Benefits of spaced learning are predicted by re-encoding of past experience in ventromedial prefrontal cortex", Cell Reports; Yang et al. (2025) "Time-dependent consolidation mechanisms of durable memory in spaced learning", Communications Biology; Guttesen et al. (2025) "Does overnight memory consolidation support next-day learning?", Cognition.
- BIB POLICY: no `note` fields that print "verify"/"unverified" in the PDF. Track unverified entries only in docs/reports (FINAL.md lists them for the user). Evans/Endres: use `number` = article number, no `pages`.
- Pel\'anek, R. (2016). Applications of the Elo rating system in adaptive educational systems. Computers \& Education, 98, pp. 169-179. NOT verified against a local PDF (added by the teammate's change of 2026-11-19; the details are as in references.bib).
- Peng, B., Alcaide, E., Anthony, Q., et al. (2023). RWKV: Reinventing RNNs for the Transformer Era. Findings of EMNLP 2023, pp. 14048-14077. NOT verified against a local PDF (teammate's change of 2026-11-19; the details are as in references.bib).

## 8. Code map (real names, for UML/class/sequence diagrams and Chapter 5)
- fsrs_benchmark/data.py: download_users(n_users, seed, out_dir), load_user(path)
- fsrs_benchmark/split.py: make_split(df, max_cards, seed), save_events, load_events
- fsrs_benchmark/metrics.py: log_loss, brier, auc, reliability_curve, ece, rmse_bins, mean_bias, summarize, paired_bootstrap
- fsrs_benchmark/models/fsrs_model.py: class FSRSModel(optimize, n_workers) with fit(events), predict(events); fallback when < 512 informative rows
- fsrs_benchmark/models/hlr.py: class HLRModel with fit/predict; features(), sgd_update()
- fsrs_benchmark/models/ours.py: class OursModel(use_kappa, iters, burn, thin, seed, max_draws) with fit/predict; wraps DynamicRetentionModelDT; _sequences() builds per-card sequences (r, x = lagged outcome, dt, user, item)
- fsrs_benchmark/models/laglogit.py: class LagLogitModel(use_dt) — the LagLogit+Δt baseline (static logistic on lagged outcome + gap); used in Exp 1 style comparisons
- fsrs_benchmark/models/dynamic_retention_gpu.py: DynamicRetentionModelGPU — optional PyTorch port of the same sampler (not used for the reported CPU run)
- fsrs_benchmark/run.py: run(args): load/split events → for each model key (fsrs_default, fsrs_opt, hlr, ours, ours_kappa) make_model → fit on train → predict scored events → write pred_<key>.parquet + .json; `--resume` reuses finished predictions; writes run_info.json
- fsrs_benchmark/report.py: build_report(run_dir) → metrics.csv, paired.csv, user_wins.csv, reliability.png, gapbins_logloss.png, report.md
- fsrs_benchmark/supplementary.py → supplementary.json
- AnkiFirstRun/dynamic_retention_dt.py: class DynamicRetentionModelDT: __init__(sequences, ...), _dyn(), _mu(), _ffbs(), _update_effects(), _update_lam_sigma2(), run(n_iter, burn_in, thin), fit(), summary(), predict(test_seqs, max_draws); kernel _ffbs_step_numba; helpers split_rhat, ess
- pg_sampler.py: sample_pg1(c, rng, n_terms=200)
- model_diagnostics/: data.py, model.py, run.py, analysis.py, anki.py, compare.py, innovation.py, investigate.py, provenance_audit.py (Task 3 study)

## 9. Additional background facts (orchestrator-approved)
- FSRS-6 uses all four Anki grades (1 Again, 2 Hard, 3 Good, 4 Easy); our model binarises them (y = 1 if rating > 1).
- Leitner diagram intervals (1, 2, 4, 8, 16 days) are an ILLUSTRATIVE doubling schedule, not taken from a source; say "illustrative" in the caption.
- Chapter 2 length of ~13 pages is accepted.
- predict(): a warm card (seen in training) starts from that card's last training state draw psi_last with variance P = 0 (per posterior draw); a cold card starts from the prior (φ=0, q=1).
- Notation decision: write the logistic function as \operatorname{logistic}(ψ) (σ is the diffusion scale). Use k_{n,t} = y_{n,t} − 1/2 for the PG term.

## 10. Cold-card prediction path (orchestrator-verified from code + results, 2026-11-03)
- In `predict()` a card with no TRAIN reviews ("cold") gets φ = 0 and q = init_var = 1 at EVERY test
  review (the `cold` mask is per sequence, not per step). So for cold cards the latent state carries
  no memory between test reviews; earlier test outcomes still enter through the lagged outcome X and
  the practice count C in μ and λ_{n,t}. Warm cards are filtered normally, starting from psi_last with P = 0.
  Warm cards' first test review uses X = last training outcome and C counts training successes.
- Share: 41,469 of 95,400 scored events (43.5%) are on cold cards; 53,931 on warm cards.
- Log loss / AUC by group (computed from predictions.parquet):
  warm: FSRS-opt 0.385/0.774, FSRS-def 0.402/0.739, Ours 0.426/0.699, HLR 0.663/0.561
  cold: FSRS-opt 0.372/0.781, FSRS-def 0.388/0.754, Ours 0.417/0.684, HLR 0.703/0.553
- Report it honestly as an implementation limitation (Ch4 §4.9 description, Ch6 note, Ch7 limitation
  and future work). It is NOT changed in code (that would invalidate the reported run). This does not
  break the leakage rules: it uses less history, not more.
- N notation: N = total review events; N_tr = transition terms (t ≥ 2) used in the λ/σ² updates.
  The effects regression includes first reviews with q = 1 (φ = 0, design c = 1).
- Symbol rule: K_{n,t} = Kalman gain; the PG truncation length is L = 200.

## 11. Experiment 3 — full Duolingo benchmark (`/home/amal/fyp/Axiom/results/duolingo_full/`, report.md; run by another session on Kaggle, merged 2026-11-04)
- Data: Duolingo half-life-regression traces (Settles & Meeder 2016), loaded by fsrs_benchmark/duolingo.py.
  Card = (user, lexeme). y = 1 if p_recall ≥ 0.5. FSRS sees only Again (y=0) / Good (y=1) — no 4 grades here.
  Same split/scoring protocol as Exp 2 (per-user 80th-pct day cutoff, scored = test, non-first, elapsed_days ≥ 1).
- Counts: users 115,222; cards 5,861,629; events 12,854,226 (train 6,468,512; test 6,385,714);
  scored 1,189,355; recall 0.920. Users with zero train rows: 64,254. Scored gaps only reach the 4–14d bin
  (no scored events at 15–60d or 61d+).
- Ours here is the PyTorch GPU port (`dynamic_retention_gpu.py`, DynamicRetentionModelGPU) of the same model:
  2000 iters, 1000 burn-in, thin 10 → 100 kept draws; Kaggle T4 GPU. (Update to §8: the GPU port IS used for Exp 3.)
- FSRS-6 optimised fell back to default weights for 115,110 of 115,222 users (< 512 informative train rows),
  so on this data "optimised" ≈ default.
- Overall (LL / Brier / AUC / ECE / RMSE(bins) / mean bias):
  FSRS-6 default 0.302 / 0.078 / 0.566 / 0.051 / 0.070 / −0.025
  FSRS-6 opt     0.300 / 0.078 / 0.570 / 0.050 / 0.070 / −0.026
  HLR            0.418 / 0.079 / 0.521 / 0.072 / 0.072 / +0.072
  Ours (GPU)     0.268 / 0.071 / 0.656 / 0.014 / 0.017 / +0.004   ← best LL, Brier, AUC, ECE, RMSE
  LagLogit+Δt    0.291 / 0.076 / 0.653 / 0.020 / 0.068 / −0.001
- By gap (LL / AUC): 1d (n 444,662): FSRS-def .290/.580, FSRS-opt .288/.584, HLR .481/.543, Ours .261/.660, LagLogit .290/.652.
  2–3d (n 376,692): FSRS-def .293/.564, FSRS-opt .292/.567, HLR .407/.530, Ours .270/.652, LagLogit .291/.650.
  4–14d (n 368,001): FSRS-def .325/.554, FSRS-opt .324/.556, HLR .353/.522, Ours .275/.655, LagLogit .292/.658.
- Paired bootstrap (user-cluster, 1000, seed 0), model − FSRS-6 opt: Ours LL −0.032 [−0.033, −0.031]*, Brier −0.006*,
  AUC +0.087 [0.083, 0.091]*, ECE −0.036 [−0.037, −0.035]*. LagLogit LL −0.009 [−0.012, −0.007]*, AUC +0.084*.
  HLR LL +0.118 [0.112, 0.124]*.
- Orchestrator-computed (same bootstrap function): Ours − LagLogit LL −0.023 [−0.025, −0.021]*, AUC +0.003 [+0.001, +0.004]*.
- User wins (lower LL; 41,223 users with a finite LL for both): Ours beats FSRS-opt on 30,511 (74.0%);
  LagLogit beats FSRS-opt on 29,525 (71.6%); HLR beats FSRS-opt on 23,766 (57.7%);
  Ours beats LagLogit on only 17,721 (43.0%).
- CORRECTED 2026-11-04 (orchestrator recomputed; the earlier "concentrated in heavy users" was WRONG):
  per-user quartiles by number of scored events (each ~10,306 users), gain = LagLogit LL − Ours LL:
  Q1 (lightest): 39,220 events (3.3%), gain/event 0.136, users won 34.2%, share of total gain 19.7%
  Q2: 113,461 (9.5%), 0.086, 37.3%, 36.1%
  Q3: 254,756 (21.4%), 0.029, 49.1%, 27.4%
  Q4 (heaviest): 781,918 (65.7%), 0.006, 51.3%, 16.8%
  Median per-user gain −0.0028 (the median user is slightly WORSE with ours). Reading: the aggregate gain
  comes mostly from the lighter half of users (Q1+Q2 = 55.8% of the gain from 12.8% of events), within which only a minority of users (34–37%) beat LagLogit; heavy users carry most events but gain little;
  win share rises with volume but stays near half.
- MCMC (single chain, 100 draws): λ 1.034 [0.956, 1.136] ESS 3 R̂ 2.48; σ² 0.603 R̂ 2.45; b0 3.673 R̂ 1.77;
  g0 −0.184 ESS 10; τ²_α 1.341 ESS 20 R̂ 1.01; τ²_β 0.205 R̂ 2.15; τ²_γ 0.340 R̂ 2.64. λ MH acceptance 0.152 post-burn-in.
  NOT converged → provisional, as in Exp 2.
- Timings (s, fit / predict): FSRS-def 2.8 / 2,529; FSRS-opt 688 / 2,521; HLR 235 / 9; Ours GPU 2,598 / 1,944; LagLogit 894 / 149.
- Honest reading: on Duolingo (binary outcomes, short gaps, almost no per-user FSRS optimisation) the proposed model
  is the best of the five on every overall metric except mean bias, beating FSRS-6 by 0.032 log loss and the
  static LagLogit by 0.023. Reasons FSRS does worse here: no grade information, defaults kept for ~all users.
  The gain over LagLogit is significant overall but won on a minority of users. Chains unconverged.
  The contrast with Exp 2 (Anki, where FSRS-6 wins) is a key finding: the ranking depends on dataset.
- (Superseded 2026-11-06: v2, v3 and GBDT ARE now part of the report — see §12.)

## 12. Experiment 4 — improved models v2, v3 and GBDT (added 2026-11-06; orchestrator-verified)
Sources (allowed to read for exact numbers, incl. gap bins): `/home/amal/fyp/Axiom/results/full_u100_c1000_final/report.md`
(Anki), `/home/amal/fyp/Axiom/results/duolingo_final/report.md` (Duolingo), `/home/amal/fyp/Axiom/docs/EVALUATION.md` §11–12,
`/home/amal/fyp/Axiom/docs/reports/phase-6-experiments.md`, `phase-7-experiments.md`. Code: `fsrs_benchmark/models/ours_v2.py`,
`ours_v3.py`, `gbdt.py`. Same split, scoring, metrics and runner as Exp 2 (Anki, 100 users) and Exp 3 (all Duolingo).
- v2 (`ours_v2`): FSRS-6 functional forms; 21 global weights learned jointly; 6 hierarchical user random effects (s0 initial stability, growth, decay, fail = lapse stability, bias = logit bias, d0 initial difficulty; verified in final-run hyperparams), partially
  pooled; fitted by MAP in torch (point estimates, NOT MCMC). Frozen: epochs=20.
- v3 (`ours_v3`): v2 + L2 penalty on user-effect scales (tau_pen=300; the component that mattered), lagged outcome term,
  fixed-scale per-card logit effect (card_tau=0.2; not separately supported, within 0.0001). Still MAP.
- GBDT (`gbdt`, LightGBM 4.6.0): gradient-boosted trees, NO memory equation. Past-only features per review: gap since the
  card's previous review; card history (review count, lapses, last 3 grades/outcomes/gaps); FSRS-6 DEFAULT state (S, D, R)
  replayed over the card's history; running user statistics (recall and counts so far); smoothed lexeme recall rate
  (Duolingo only, m=3, from fit rows; out-of-fold for train rows). Frozen config `nf_l15_lr02_sm3_nup`: trained on all
  non-first rows, num_leaves 15, learning rate 0.02, m=3, no user prior group. Early stopping on a fit-data holdout
  (Anki best iteration 975). FINAL PICK of the project.
- Selection: on validation only (last 20% of each user's TRAIN days; Anki all 100 users, 74,092 scored; Duolingo 5,000-user
  dev sample, 26,084 scored). Rule fixed before runs: lowest mean validation LL over both datasets among variants not
  significantly worse than FSRS-opt on either. Six stackers tried; none beat GBDT alone → GBDT alone is final.
- Overall test results (LL / Brier / AUC / ECE / RMSE(bins) / mean bias):
  Anki:     v2 0.379/0.117/0.778/0.013/0.020/−0.009;  v3 0.378/0.117/0.779/0.010/0.018/−0.007;
            GBDT 0.358/0.111/0.805/0.005/0.010/+0.002  ← best on every metric
  Duolingo: v2 0.289/0.075/0.609/0.035/0.048/−0.007;  v3 0.283/0.074/0.613/0.032/0.044/−0.010;
            GBDT 0.259/0.070/0.697/0.001/0.003/0.000   ← best on every metric
  (Other models' rows unchanged from §4 and §11; HLR/FSRS/v1 identical in the final runs.)
- Paired bootstrap (user-clustered, 1000, seed 0), model − FSRS-6 opt, log loss:
  Anki: v2 −0.000 [−0.003, +0.003]; v3 −0.001 [−0.004, +0.002]; GBDT −0.021 [−0.028, −0.014]*.
  Duolingo: v2 −0.011 [−0.012, −0.010]*; v3 −0.017 [−0.018, −0.016]*; GBDT −0.041 [−0.042, −0.041]*.
  Anki GBDT − v1 (Ours, learned λ): −0.064 [−0.078, −0.052]*.
- User wins vs FSRS-opt (lower LL): Anki (of 100): v2 56, v3 58, GBDT 82. Duolingo (of 41,223): v2 70.4%, v3 71.5%,
  GBDT 78.0%. Anki GBDT beats v1 on 94/100 users.
- Timings (s, fit/predict): Anki v2 25.7/3.1, v3 23.7/3.2, GBDT 26.8/2.1. Duolingo v2 489/26, v3 756/28, GBDT 265/90.
- Overfitting checks (all on unseen data): validation→test Anki 0.3614→0.3584, Duolingo 0.2578 (dev)→0.2588 (all);
  Anki train vs test LL 0.3467 (341,739 rows) vs 0.3584; Duolingo users with NO train rows (2,004 users, 15,918 scored):
  GBDT 0.2329, v3 0.2604, v1 0.2647, FSRS-opt 0.2748 — GBDT's lead is largest on never-seen users.
- Where the gain comes from: mostly running user performance (dropping the user group: Anki validation 0.363→0.377) and
  training on all non-first reviews — NOT from a memory model.
- Disclosures (must appear in the book): (a) test set looked at twice (v2 in Phase 6; v3+GBDT in Phase 7, GBDT frozen
  before); (b) v2 selection rule revised after seeing VALIDATION CIs; (c) variants tried: v2 9, v3 23, GBDT 38 (leaky sweep)
  + 16 per dataset after fix, stacking 6; (d) a same-session leak in the first GBDT (Duolingo logs a session at one
  timestamp) was found and fixed by grouping same-timestamp rows (dev 0.2473 invalid → 0.2578 valid); (e) lexeme rate
  pools other users' calendar-later train rows (≈0.001 LL); (f) v2/v3 are MAP; (g) v1's λ unconverged on Duolingo;
  (h) FSRS-opt ≈ default on Duolingo; (i) GBDT does not use history_seen/history_correct or the Anki state column.
- Limits: GBDT is a pure predictor (no stability/difficulty state for a scheduler); one seed, one split; no scheduling
  simulation; GRU and v1+v2 ensemble not completed; not yet run inside the 10k-user srs-benchmark.
- Related work (verified 2026-11-06): srs-benchmark (~10k Anki users) has NO tree model; its best, RWKV-Instant, uses
  cross-card history (LL 0.277 vs FSRS-6 0.346). DASH (Lindsey et al. 2014), DAS3H (Choffin et al. 2019), KAR3L (Shu et
  al. 2024), SLAM 2018 (winner: LightGBM+RNN ensemble, Osika et al.). Cross-card ability signal is NOT new; new here:
  trees with FSRS-state features, two-dataset leakage-audited protocol, the same-session pitfall, Bayesian-vs-ML study.
- Honest reading: the Bayesian MCMC model (v1) wins on Duolingo over FSRS but loses on Anki; MAP variants v2/v3 tie FSRS
  on Anki and beat it on Duolingo; the GBDT is best everywhere. The thesis title/model stays the Bayesian model; Exp 4
  extends the study and its conclusion must say a non-Bayesian GBDT is the best predictor while the Bayesian models
  remain interpretable.
- Bib entries allowed for §12 (add to references.bib exactly; no others):
  Ke, Meng, Finley, Wang, Chen, Ma, Ye, Liu, "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", NeurIPS 30, 2017.
  Friedman, "Greedy Function Approximation: A Gradient Boosting Machine", Annals of Statistics 29(5):1189–1232, 2001.
  Lindsey, Shroyer, Pashler, Mozer, "Improving Students' Long-Term Knowledge Retention Through Personalized Review",
    Psychological Science 25(3):639–647, 2014.
  Choffin, Popineau, Bourda, Vie, "DAS3H: Modeling Student Learning and Forgetting for Optimally Scheduling Distributed
    Practice of Skills", Proc. EDM 2019.
  Settles, Brust, Gustafson, Hagiwara, Madnani, "Second Language Acquisition Modeling", Proc. 13th BEA Workshop, NAACL 2018.
  Osika, Nilsson, Sydorchuk, Sahin, Huss, "Second Language Acquisition Modeling: An Ensemble Approach", Proc. 13th BEA
    Workshop, 2018.
  Shu, Balepur, Feng, Boyd-Graber, "KARL: Knowledge-Aware Retrieval and Representations aid Retention and Learning in
    Students", Proc. EMNLP 2024.
  open-spaced-repetition, "srs-benchmark", GitHub, https://github.com/open-spaced-repetition/srs-benchmark (accessed 2026-11-06).
- Runtime/resource notes (from /home/amal/fyp/Axiom/docs/reports/FINAL.md "How to run", orchestrator-verified): v1 on Anki
  ≈ 7.5 h on one core; v1 on full Duolingo needs a GPU (≈ 40 min on a Kaggle T4); FSRS predict on full Duolingo ≈ 40 min
  per variant on 4 CPUs; full Duolingo needs ≈ 6–9 GB RAM. v3 fit ≈ 13 min, GBDT fit ≈ 5 min on full Duolingo (see timings above).
- Author initials for the §12 bib entries (orchestrator, 2026-11-09; standard published author lists):
  Ke, G.; Meng, Q.; Finley, T.; Wang, T.; Chen, W.; Ma, W.; Ye, Q.; Liu, T.-Y. — Friedman, J. H. —
  Lindsey, R. V.; Shroyer, J. D.; Pashler, H.; Mozer, M. C. — Choffin, B.; Popineau, F.; Bourda, Y.; Vie, J.-J. —
  Settles, B.; Brust, C.; Gustafson, E.; Hagiwara, M.; Madnani, N. — Osika, A.; Nilsson, S.; Sydorchuk, A.; Sahin, F.;
  Huss, A. — Shu, M.; Balepur, N.; Feng, S.; Boyd-Graber, J. Settles & Meeder 2016: Settles, B.; Meeder, B.
  (Zou 2025, Yang 2025, Guttesen 2025 stay "et al." — full author lists not verified.)

## 13. Experiment 5 — constant floors, Anki robustness seeds, srs-benchmark (added 2026-11-17; orchestrator-verified)
Source of every Exp 5 number: `/home/amal/fyp/Axiom/paper/FACTS.md` (generated from result files; each line names its
source). Allowed sections: "Anki", "Duolingo", "Anki robustness: seeds 0, 1, 2", "Protocol, data and disclosures",
"srs-benchmark comparison". Copy numbers exactly (4 decimals as there). The Anki/Duolingo rows there equal §4/§11/§12 here
(checked: GBDT 0.3584 / 0.2588, FSRS-opt 0.3794 / 0.3003).
- Constant floors (no memory model at all): global constant (training recall rate), per-user constant, per-user constant
  smoothed toward the global rate with pseudo-count m = 10. Anki floors: 0.4544 / 0.4308 / 0.4307; Duolingo: 0.2792 /
  0.3725 / 0.2723 (log loss).
- Key reading: on Duolingo the smoothed per-user constant (0.2723) beats FSRS-6 opt (0.3003), FSRS-6 default, v2, v3,
  LagLogit and HLR; only GBDT (0.2588) and v1 (0.2682) beat it. HLR is worse than the global constant on BOTH datasets.
  On Anki every model except HLR beats all three floors (v1 0.4221 < 0.4307 smoothed per-user floor; HLR 0.6805 does not).
- Robustness: two more independent 100-user Anki samples (seeds 1, 2), frozen settings, no tuning; GBDT − FSRS-opt
  −0.0210 / −0.0226 / −0.0210, all CIs exclude 0. v1 was not re-run on seeds 1–2.
- srs-benchmark (open-spaced-repetition, anki-revlogs-10k, 9,999 users): pooled GBDT trained on users 9001–9500, evaluated
  on users 1–1000 with the benchmark's own test folds (all 1000 match the published test-row counts). GBDT 0.3211
  (unweighted mean LL) vs FSRS-6 0.3580, GRU 0.3441, RWKV-Instant 0.2860; ties RWKV-Curve, trails RWKV-Instant; boosting
  hit the 2000-round cap, so the GBDT number is a lower bound on what it can do. Take the other models' numbers and the
  weighted difference/CI from paper/FACTS.md exactly.
- Leakage pitfall (already §12(d)): Duolingo same-session rows share a timestamp; leaky validation 0.2473 vs fixed 0.2578.
- A paper based on this work was drafted for EDM 2027 ("Beating the Floor: A Leakage-Audited Benchmark of Recall
  Prediction for Spaced Repetition"); it is NOT submitted or accepted — say "prepared for submission" at most.

- Eval users: 1000 (ids 1-1000) (source: results/srsb_1000/run_info.json)
- srs-benchmark comparison evaluation users: 1,000 of the 9,999 users (ids 1-1000) (source: results/srsb_1000/run_info.json; anki-revlogs-10k user count from docs/SRS_BENCHMARK.md)

Duolingo overall rows used in the Experiment 5 reading (verbatim):

- FSRS-6 (default): log loss 0.3018, Brier 0.0781, AUC 0.5663, ECE 0.0509 (source: results/paper_duolingo/metrics.csv)
- HLR (Settles & Meeder): log loss 0.4181, Brier 0.0788, AUC 0.5206, ECE 0.0716 (source: results/paper_duolingo/metrics.csv)
- LagLogit + dt (baseline): log loss 0.2910, Brier 0.0762, AUC 0.6534, ECE 0.0202 (source: results/paper_duolingo/metrics.csv)
- Ours v2 (hierarchical Bayesian FSRS-style): log loss 0.2892, Brier 0.0747, AUC 0.6088, ECE 0.0355 (source: results/paper_duolingo/metrics.csv)
- Ours v3 (v2 + user-scale penalty, lag, card effect): log loss 0.2830, Brier 0.0741, AUC 0.6132, ECE 0.0318 (source: results/paper_duolingo/metrics.csv)

### Experiment 5 values used in Chapter 6 (copied verbatim from paper/FACTS.md, 2026-11-17)

Copied by line from the generated paper/FACTS.md. Do not edit; re-copy if paper/FACTS.md changes.

Constant floors, paired (Anki and Duolingo):

- Ours (dynamic, learned λ) minus Constant (per user, smoothed), log loss: diff -0.0086, 95% CI [-0.0140, -0.0040], CI excludes 0 (source: results/paper_anki/paired.csv)
- GBDT (LightGBM on history features) minus Constant (per user, smoothed), log loss: diff -0.0723, 95% CI [-0.0891, -0.0576], CI excludes 0 (source: results/paper_anki/paired.csv)
- FSRS-6 (optimised) minus Constant (per user, smoothed), log loss: diff -0.0513, 95% CI [-0.0669, -0.0391], CI excludes 0 (source: results/paper_anki/paired.csv)
- Ours v2 (hierarchical Bayesian FSRS-style) minus Constant (per user, smoothed), log loss: diff -0.0516, 95% CI [-0.0655, -0.0401], CI excludes 0 (source: results/paper_anki/paired.csv)
- Ours v3 (v2 + user-scale penalty, lag, card effect) minus Constant (per user, smoothed), log loss: diff -0.0527, 95% CI [-0.0671, -0.0410], CI excludes 0 (source: results/paper_anki/paired.csv)
- Ours (GPU port) minus Constant (per user, smoothed), log loss: diff -0.0040, 95% CI [-0.0045, -0.0035], CI excludes 0 (source: results/paper_duolingo/paired.csv)
- GBDT (LightGBM on history features) minus Constant (per user, smoothed), log loss: diff -0.0135, 95% CI [-0.0140, -0.0129], CI excludes 0 (source: results/paper_duolingo/paired.csv)
- FSRS-6 (optimised) minus Constant (per user, smoothed), log loss: diff 0.0280, 95% CI [0.0271, 0.0289], CI excludes 0 (source: results/paper_duolingo/paired.csv)
- Ours v2 (hierarchical Bayesian FSRS-style) minus Constant (per user, smoothed), log loss: diff 0.0169, 95% CI [0.0161, 0.0177], CI excludes 0 (source: results/paper_duolingo/paired.csv)
- Ours v3 (v2 + user-scale penalty, lag, card effect) minus Constant (per user, smoothed), log loss: diff 0.0108, 95% CI [0.0102, 0.0113], CI excludes 0 (source: results/paper_duolingo/paired.csv)

Anki robustness seeds:

<!-- facts:anki_seeds:start -->
## Anki robustness: seeds 0, 1, 2 (100 users each)
Frozen settings, no tuning. Seed 0 is the final run; v1 exists only there and is left out.
Log loss per seed, with mean and min-max range over seeds:
- Constant (global): seed 0 0.4544, seed 1 0.3930, seed 2 0.4329; mean 0.4268, range 0.0613 (source: results/full_u100_c1000_final/metrics.csv, results/anki_u100_c1000_seed1/metrics.csv, results/anki_u100_c1000_seed2/metrics.csv)
- Constant (per user): seed 0 0.4308, seed 1 0.3613, seed 2 0.4063; mean 0.3995, range 0.0695 (source: results/full_u100_c1000_final/metrics.csv, results/anki_u100_c1000_seed1/metrics.csv, results/anki_u100_c1000_seed2/metrics.csv)
- FSRS-6 (default): seed 0 0.3960, seed 1 0.3246, seed 2 0.3641; mean 0.3616, range 0.0714 (source: results/full_u100_c1000_final/metrics.csv, results/anki_u100_c1000_seed1/metrics.csv, results/anki_u100_c1000_seed2/metrics.csv)
- FSRS-6 (optimised): seed 0 0.3794, seed 1 0.3142, seed 2 0.3521; mean 0.3486, range 0.0651 (source: results/full_u100_c1000_final/metrics.csv, results/anki_u100_c1000_seed1/metrics.csv, results/anki_u100_c1000_seed2/metrics.csv)
- HLR (Settles & Meeder): seed 0 0.6805, seed 1 0.5553, seed 2 0.5953; mean 0.6104, range 0.1252 (source: results/full_u100_c1000_final/metrics.csv, results/anki_u100_c1000_seed1/metrics.csv, results/anki_u100_c1000_seed2/metrics.csv)
- Ours v3 (v2 + user-scale penalty, lag, card effect): seed 0 0.3780, seed 1 0.3081, seed 2 0.3510; mean 0.3457, range 0.0699 (source: results/full_u100_c1000_final/metrics.csv, results/anki_u100_c1000_seed1/metrics.csv, results/anki_u100_c1000_seed2/metrics.csv)
- GBDT (LightGBM on history features): seed 0 0.3584, seed 1 0.2916, seed 2 0.3311; mean 0.3271, range 0.0668 (source: results/full_u100_c1000_final/metrics.csv, results/anki_u100_c1000_seed1/metrics.csv, results/anki_u100_c1000_seed2/metrics.csv)
GBDT minus FSRS-6 (optimised), log loss, with 95% user-cluster bootstrap CIs:
- seed 0: diff -0.0210, 95% CI [-0.0284, -0.0144], CI excludes 0 (source: results/full_u100_c1000_final/paired.csv)
- seed 1: diff -0.0226, 95% CI [-0.0371, -0.0137], CI excludes 0 (source: results/anki_u100_c1000_seed1/paired.csv)
- seed 2: diff -0.0210, 95% CI [-0.0325, -0.0119], CI excludes 0 (source: results/anki_u100_c1000_seed2/paired.csv)
- Mean over seeds of the three per-seed differences above: diff -0.0215, no interval (source: results/full_u100_c1000_final/paired.csv, results/anki_u100_c1000_seed1/paired.csv, results/anki_u100_c1000_seed2/paired.csv)

srs-benchmark:

<!-- facts:srsb:start -->
## srs-benchmark comparison (results/srsb_1000)
Pooled GBDT (one LightGBM on other users' rows, past-only features) against the published srs-benchmark
results, on the public Anki set. Protocol: --algo FSRS-6 --short test folds (TimeSeriesSplit 5).
- Eval users: 1000 (ids 1-1000) (source: results/srsb_1000/run_info.json)
- Train users: 450 fit + 50 holdout, requested ids 9001-9500 (source: results/srsb_1000/run_info.json)
- Fit rows: 17,060,060 (source: results/srsb_1000/run_info.json)
- best_iter: 2000, equal to the 2000-round cap, so early stopping did not trigger (source: results/srsb_1000/run_info.json)
- Size match vs FSRS-6-short: 1000 of 1000 users have the published test-row count (source: results/srsb_1000/compare.txt)
- Main table users, common to GBDT and all 11 listed models, same size: 1000 (source: results/srsb_1000/compare.txt)
- GBDT (ours): LogLoss unweighted 0.3211, weighted 0.3148; AUC unweighted 0.7780, weighted 0.7666 (n=1000; source: results/srsb_1000/compare.txt)
- RWKV-Instant: LogLoss unweighted 0.2860, weighted 0.2828; AUC unweighted 0.8319, weighted 0.8265 (n=1000; source: results/srsb_1000/compare.txt)
- RWKV-Curve: LogLoss unweighted 0.3302, weighted 0.3143; AUC unweighted 0.7665, weighted 0.7712 (n=1000; source: results/srsb_1000/compare.txt)
- GRU: LogLoss unweighted 0.3441, weighted 0.3271; AUC unweighted 0.7298, weighted 0.7337 (n=1000; source: results/srsb_1000/compare.txt)
- LSTM: LogLoss unweighted 0.3445, weighted 0.3271; AUC unweighted 0.7311, weighted 0.7358 (n=1000; source: results/srsb_1000/compare.txt)
- MOVING-AVG: LogLoss unweighted 0.3462, weighted 0.3372; AUC unweighted 0.7007, weighted 0.6968 (n=1000; source: results/srsb_1000/compare.txt)
- FSRS-7 recency: LogLoss unweighted 0.3485, weighted 0.3308; AUC unweighted 0.7208, weighted 0.7243 (n=1000; source: results/srsb_1000/compare.txt)
- Logistic Regression: LogLoss unweighted 0.3502, weighted 0.3341; AUC unweighted 0.7090, weighted 0.7104 (n=1000; source: results/srsb_1000/compare.txt)
- FSRS-6: LogLoss unweighted 0.3580, weighted 0.3383; AUC unweighted 0.6994, weighted 0.7061 (n=1000; source: results/srsb_1000/compare.txt)
- DASH: LogLoss unweighted 0.3792, weighted 0.3571; AUC unweighted 0.6316, weighted 0.6407 (n=1000; source: results/srsb_1000/compare.txt)
- AVG: LogLoss unweighted 0.4055, weighted 0.3802; AUC unweighted 0.5007, weighted 0.5053 (n=1000; source: results/srsb_1000/compare.txt)
- HLR: LogLoss unweighted 0.4877, weighted 0.4479; AUC unweighted 0.6352, weighted 0.6299 (n=1000; source: results/srsb_1000/compare.txt)
GBDT minus each baseline, log loss, size-weighted, 99% user-cluster bootstrap CIs (1000 resamples, same users):
- GBDT - FSRS-6: diff -0.0235, 99% CI [-0.0286, -0.0183], CI excludes 0 (source: results/srsb_1000/compare.txt)
- GBDT - RWKV-Instant: diff +0.0320, 99% CI [+0.0287, +0.0358], CI excludes 0 (source: results/srsb_1000/compare.txt)
- GBDT - RWKV-Curve: diff +0.0006, 99% CI [-0.0044, +0.0055], CI includes 0 (source: results/srsb_1000/compare.txt)
- GBDT - GRU: diff -0.0123, 99% CI [-0.0174, -0.0067], CI excludes 0 (source: results/srsb_1000/compare.txt)
- GBDT - AVG: diff -0.0654, 99% CI [-0.0730, -0.0587], CI excludes 0 (source: results/srsb_1000/compare.txt)
- GBDT - MOVING-AVG: diff -0.0224, 99% CI [-0.0255, -0.0196], CI excludes 0 (source: results/srsb_1000/compare.txt)

## 14. The Axiom application (client/, read from code; added 2026-11-17 for Chapter 7, Task 8.3)
Source of every constant: the file named in brackets, read on 2026-11-17. The app is described as it is in code; no usage,
adoption or accuracy claims are made about it. Where the older brief (AXIOM_FINAL_BRIEF.md) differs from the code, the code wins.
- Stack (client/package.json): Next.js 16.2.2 (App Router); React 19.2.4; TypeScript ^5; Tailwind CSS ^4; Biome 2.2.0;
  @google/genai ^1.49.0; @vercel/postgres ^0.10.0; bcrypt ^6.0.0; jsonwebtoken ^9.0.3; zod ^4.3.6; three ^0.183.2;
  @react-three/fiber ^9.5.0; @react-three/drei ^10.7.7; katex, mermaid, react-markdown.
- Gemini: one model only, gemma-4-31b-it, called through @google/genai [client/src/lib/gemini.ts]. Client-side limit of
  30 calls per minute (MAX_CALLS_PER_MINUTE = 30) [gemini.ts]. Each agent returns JSON that is extracted from a fenced block.
- Persistence: Vercel Postgres; tables created on first use with CREATE TABLE IF NOT EXISTS in the action files:
  users, tasks, section_weights (auth.ts, tasks), user_interests, user_mastery, roadmaps, courses, report_baselines,
  daily_observations [client/src/app/actions/*.ts].
- Auth: bcrypt password hashing with 10 rounds [auth.ts]; JWT in an httpOnly cookie [auth.ts]; the proxy redirects
  /dashboard routes to /login unless the token verifies [client/src/proxy.ts].
- Energy model [client/src/lib/energyModel.ts]: BASE_AXIOMS = 50 per day; default section weights 0.40 morning (06–12),
  0.35 afternoon (12–18), 0.25 evening (18–24). E_task = 0.6 × difficulty² + 0.8 × priority_num, with priority_num
  9 (high), 5 (normal), 2 (low). E_gain = 0.25 × minutes (restorative tasks). Feedback: new_weight = old × (1 + 0.2 × (R − 1)),
  each weight clamped to [0.05, 0.90], then renormalised (FEEDBACK_ALPHA = 0.2).
- Task score [client/src/lib/scoring.ts]: U = priority_num / (D + 1), D = days remaining; Score = (2 × priority_num + difficulty
  + 3 × U) / E_task. Higher scores are scheduled earlier.
- Ultradian curve [client/src/lib/engine.ts, generateDefaultBandwidthCurve]: 96 quarter-hour slots per day; the default curve
  Before 06:00 and from 22:00 the curve is at its floor value of 1.0 (engine.ts, generateDefaultBandwidthCurve).
  is highest near 10:00–11:00 and 16:00–17:00 and lowest from 13:00 to 14:00 and after 20:00. Energy multipliers scale the
  curve: 0.5, 0.7, 1.0, 1.2 and 1.4 for energy levels −2 to +2 [engine.ts, applyEnergyMultiplier].
- Slot fitness [engine.ts, computeSlotFitness]: bandwidth − task cost + 1.2 (productive hour) − 0.8 (two context switches) or
  − 2.0 (three or more) + 2.0 (deadline within 6 h) or + 1.0 (within 24 h). The highest fitness wins.
- Placement window [client/src/lib/schedule.ts]: MAX_DAYS = 30; placement tie-break favours earlier slots (score − (slot − start) / 96).
- Anti-starvation [client/src/lib/constraints.ts]: high priority means numeric priority ≥ 7; after 3 consecutive high-priority
  tasks one lower-priority task is inserted (ANTI_STARVATION_STREAK = 3).
- Diversity [constraints.ts]: Shannon entropy H of task types must exceed 0.5 for a healthy day.
- Burnout risk [engine.ts, calculateBurnoutRisk]: over the next three scheduled days, critical if max > 45 or mean > 40 axioms,
  warning if max > 35 or mean > 30, watch if max > 25, otherwise safe.
- Per-type effort multipliers [engine.ts, computeCalibratedMultipliers]: defaults learning 1.4, problem_solving 1.3, writing 1.1, revision 0.9, reading 0.8, administrative 0.6. A type with at least 3 scheduled tasks is multiplied by 0.9 when its completion rate is at least 0.8, and by 1.2 when it is below 0.5; otherwise the default stands. Result clamped to [0.5, 1.5].
- Conflict options [client/src/lib/types.ts, ConflictResolution; components/ConflictPanel.tsx]: defer, sacrifice (reduced load), extend_deadline (offered only for normal and low priority tasks), manual_escalate.
- Trend engine [client/src/lib/trend-engine/scoring.ts]: trend_score = 0.4 × frequency + 0.4 × engagement + 0.2 × recency,
  each min–max normalised to [0, 1], scaled to 0–100. Recency = exp(−age / 24 h). Direction (inferDirection): signals are sorted by time and split into an older and a newer half; rising if the newer mean engagement is above 1.2 times the older, declining if below 0.8 times, otherwise stable; fewer than 4 signals gives stable. Momentum (inferMomentum): time-ordered thirds; accelerating if the late third's mean engagement exceeds the middle third's by more than 5, slowing if it is more than 5 below, otherwise steady; fewer than 6 signals gives steady.
- Trend sources: Hacker News: top 50 IDs from topstories (public Firebase API, no key; revalidate 3600 s) [fetchHackerNews.ts];
  Reddit: public JSON listing by default; an OAuth token is requested only when REDDIT_CLIENT_ID and REDDIT_SECRET are both set [fetchReddit.ts]; NewsAPI (needs NEWS_API_KEY; the free tier has no engagement data)
  [fetchNews.ts]. Titles are mapped to canonical topics by keyword rules [topicMapper.ts].
- Research bridge [client/src/lib/bayesian/run-server.ts]: runs `python -m model_diagnostics.run` as a local child process;
  synthetic configuration: 2–8 users, 2–10 items, 8–60 events per pair (run-server.ts). Uploads: at most 200 KB; at most 120 pairs, each with 8 to 100 events (run-server.ts); four chains are mandatory.
- Recall prototype [BAYESIAN_DEMO.md; client/src/app/api/bayesian-demo/route.ts]: six synthetic topic histories of 4–40
  binary reviews; request body at most 4096 bytes; Python timeout 30 s; seed 42; 480 iterations, 160 burn-in, thinning 2
  (160 retained draws); 30 process-noise replicates per posterior draw. The prototype uses the AR(1) logit model in
  dynamic_retention_model.py, which does not use dt; it is not the continuous-time model of Chapter 5.
- The cognitive-load scheduler does not import the Python models or the lib/bayesian code (checked by grep).

## 15. Experiment 6 gap analysis (validation only; added 2026-11-22)
Copied verbatim from the paper FACTS file `/home/amal/fyp/Axiom/paper/FACTS.md`, section `srsb_gap` (lines between its
`facts:srsb_gap` markers; the markers are not copied). The `(source: ...)` paths are relative to the Axiom repository
`/home/amal/fyp/Axiom/`. Validation users 8001-8100 only; nothing here was run on the test users. The 55% figure is keyed
statistics and the online layer together (keyed statistics alone 0.0169 -> 0.0086).
The pre-registered srs-benchmark test (results/srsb_beat/final) is copied in the same way, from the paper's `srsb_test` block.

## srs-benchmark pre-registered test (results/srsb_beat/final)

Benchmark-tuned GBDT plus a per-user online logistic layer, settings frozen and the test users scored once.

- GBDT: LightGBM, 63 leaves, learning rate 0.0500, 78 past-only features (source: results/srsb_beat/final/gbdt_test1000.jsonl.run_info.json)
- Online layer: per-user logistic layer, variant B, learning rate 0.0030, chosen on validation users 8001-8050 (source: results/srsb_beat/final/online_test1000.jsonl.comparison.json; selection in results/srsb_beat/online_adapt_side.jsonl.report.json)
- Train users: 300 ids (2001-2300), of which 270 fit and 30 holdout (source: results/srsb_beat/final/train_ids.txt; results/srsb_beat/final/gbdt_test1000.jsonl.run_info.json)
- Fit rows: 10,387,133 (source: results/srsb_beat/final/gbdt_test1000.jsonl.run_info.json, key info.fit_rows)
- Trees: 1047 (count of Tree= lines; best_iter 1047) (source: results/srsb_beat/final/gbdt_test1000.jsonl.model.txt)
- Test users: 1000 ids (1-1000) (source: results/srsb_beat/final/test_ids.txt; results/srsb_beat/final/online_test1000.jsonl.comparison.json)
- Test reviews: 32,668,830 (source: results/srsb_beat/final/online_test1000.jsonl.comparison.json, key n_rows)

Test table over 1000 test users, weighted and unweighted log loss and AUC (lower log loss is better):

- Benchmark-tuned GBDT + online layer (ours): LogLoss weighted 0.2999, unweighted 0.3049; AUC weighted 0.7946, unweighted 0.8013 (source: results/srsb_beat/final/online_test1000.jsonl.comparison.json)
- Benchmark-tuned GBDT alone (ours): LogLoss weighted 0.3051, unweighted 0.3088; AUC weighted 0.7900, unweighted 0.7996 (source: results/srsb_beat/final/online_test1000.jsonl.comparison.json)
- RWKV-Instant: LogLoss weighted 0.2828, unweighted 0.2860; AUC weighted 0.8265, unweighted 0.8319 (source: results/srsb_beat/final/online_test1000.jsonl.comparison.json)
- RWKV-Curve: LogLoss weighted 0.3143, unweighted 0.3302; AUC weighted 0.7712, unweighted 0.7665 (source: results/srsb_beat/final/online_test1000.jsonl.comparison.json)
- FSRS-6: LogLoss weighted 0.3383, unweighted 0.3580; AUC not reported (source: results/srsb_beat/final/online_test1000.jsonl.comparison.json)

Paired differences, weighted log loss, final model minus the other model, 99% CI user-cluster bootstrap:

- Benchmark-tuned GBDT + online layer minus Benchmark-tuned GBDT alone (ours): diff -0.0052, 99% CI [-0.0067, -0.0042], CI excludes 0 (source: results/srsb_beat/final/online_test1000.jsonl.comparison.json)
- Benchmark-tuned GBDT + online layer minus RWKV-Instant: diff +0.0171, 99% CI [+0.0154, +0.0191], CI excludes 0 (source: results/srsb_beat/final/online_test1000.jsonl.comparison.json)
- Benchmark-tuned GBDT + online layer minus RWKV-Curve: diff -0.0143, 99% CI [-0.0195, -0.0101], CI excludes 0 (source: results/srsb_beat/final/online_test1000.jsonl.comparison.json)
- Benchmark-tuned GBDT + online layer minus FSRS-6: diff -0.0384, 99% CI [-0.0442, -0.0333], CI excludes 0 (source: results/srsb_beat/final/online_test1000.jsonl.comparison.json)

## srs-benchmark validation gap (validation users 8001-8100 only, not the test users)

Validation users only: none of this was run on the test users. Keyed statistics are past-only.
- Validation users 8001-8100, 100 users (source: results/srsb_fx/kaggle_final_v18/final/final1000/base.jsonl)

RWKV-Instant input ablations, frozen published checkpoint, weighted log loss of the ablated run minus the normal run (0.2189; 34 validation users; 99% CI paired user bootstrap, see docs/SRSB_FINAL_BRIEF.md section 3.1):

- note/deck/preset ids replaced by the card id (sibling structure): diff +0.0150, 99% CI [+0.0088, +0.0248]; ablated run has lower log loss for 0 of 34 users (source: results/srsb_rwkv/ablations.json)
- elapsed-seconds encodings: diff +0.0084, 99% CI [+0.0044, +0.0133]; ablated run has lower log loss for 1 of 34 users (source: results/srsb_rwkv/ablations.json)
- review state: diff +0.0056, 99% CI [+0.0024, +0.0100]; ablated run has lower log loss for 5 of 34 users (source: results/srsb_rwkv/ablations.json)
- elapsed-days encodings: diff +0.0040, 99% CI [+0.0018, +0.0070]; ablated run has lower log loss for 3 of 34 users (source: results/srsb_rwkv/ablations.json)
- Hard/Easy shown as Good: diff +0.0038, 99% CI [+0.0013, +0.0073]; ablated run has lower log loss for 6 of 34 users (source: results/srsb_rwkv/ablations.json)
- answer duration: diff +0.0038, 99% CI [+0.0018, +0.0064]; ablated run has lower log loss for 2 of 34 users (source: results/srsb_rwkv/ablations.json)
- workload: diff +0.0008, 99% CI [+0.0004, +0.0013]; ablated run has lower log loss for 4 of 34 users (source: results/srsb_rwkv/ablations.json)
- day of week: diff +0.0000, 99% CI [+0.0000, +0.0000]; ablated run has lower log loss for 18 of 34 users (source: results/srsb_rwkv/ablations.json)

- Candidate keyed statistics from card and session attributes (singles, pairs, triples): 1,036 (source: results/srsb_fx/kaggle_mega3m_v14/mega3m/summary.json)
- Candidate keyed statistics from the ablation signals (sibling, preset, exact seconds, previous duration, sibling reviewed today, clock): 210 (source: results/srsb_fx/kaggle_final_v18/final/final1000/summary.json and results/srsb_fx/kaggle_mega3m_v14/mega3m/summary.json)

Keyed recall statistics, GBDT (63 leaves), weighted log loss; the four rows of Table srsb_gap (source: results/srsb_fx/kaggle_final_v18/final/final1000/summary.json):

- Base (the 78 features of model A): weighted log loss 0.3119 (100 users) (source: results/srsb_fx/kaggle_final_v18/final/final1000/summary.json)
- + top-200 keyed statistics: weighted log loss 0.3064, minus base -0.0056, 99% CI [-0.0083, -0.0038], better than base for 89 of 100 users (source: results/srsb_fx/kaggle_final_v18/final/final1000/summary.json)
- + sibling and clock statistics (410 columns): weighted log loss 0.3045, minus base -0.0074, 99% CI [-0.0102, -0.0054], better than base for 93 of 100 users (source: results/srsb_fx/kaggle_final_v18/final/final1000/summary.json)
- + online layer: weighted log loss 0.3035, minus base -0.0084, 99% CI [-0.0113, -0.0063], better than base for 94 of 100 users (source: results/srsb_fx/kaggle_final_v18/final/final1000/summary.json)
- Sibling and clock statistics over top-200 alone: minus top-200 -0.0019, 99% CI [-0.0028, -0.0009], better for 80 of 100 users (source: results/srsb_fx/kaggle_final_v18/final/final1000/summary.json)

The same rows on the 87 validation users with reproduced RWKV-Instant predictions, weighted log loss (source: results/srsb_fx/kaggle_final_v18/final/vs_rwkv87.json):

- RWKV-Instant, 87 users: weighted log loss 0.2334 (source: results/srsb_fx/kaggle_final_v18/final/vs_rwkv87.json)
- Validation users outside the RWKV-Instant comparison: 13 of 100 (source: results/srsb_fx/kaggle_final_v18/final/final1000/base.jsonl and results/srsb_fx/kaggle_final_v18/final/vs_rwkv87.json)
- Base (the 78 features of model A), 87 users: weighted log loss 0.2504; RWKV-Instant minus ours -0.0169, 99% CI [-0.0219, -0.0125], RWKV-Instant better for 86 of 87 users (source: results/srsb_fx/kaggle_final_v18/final/vs_rwkv87.json)
- + top-200 keyed statistics, 87 users: weighted log loss 0.2437; RWKV-Instant minus ours -0.0102, 99% CI [-0.0129, -0.0081], RWKV-Instant better for 87 of 87 users (source: results/srsb_fx/kaggle_final_v18/final/vs_rwkv87.json)
- + sibling and clock statistics (410 columns), 87 users: weighted log loss 0.2420; RWKV-Instant minus ours -0.0086, 99% CI [-0.0108, -0.0067], RWKV-Instant better for 87 of 87 users (source: results/srsb_fx/kaggle_final_v18/final/vs_rwkv87.json)
- + online layer, 87 users: weighted log loss 0.2410; RWKV-Instant minus ours -0.0075, 99% CI [-0.0091, -0.0061], RWKV-Instant better for 86 of 87 users (source: results/srsb_fx/kaggle_final_v18/final/vs_rwkv87.json)
- Share of the RWKV-Instant gap closed by the keyed statistics and the online layer, 87 users: 0.5549 (55%; 1 - 0.00754 / 0.01694) (source: results/srsb_fx/kaggle_final_v18/final/vs_rwkv87.json)

Smaller facts:

- All 1,238 columns at once (max train rows 3,000,000): weighted log loss 0.3074; keyed statistics add -0.0010, 99% CI [-0.0015, -0.0006], better for 81 of 100 users (source: results/srsb_fx/kaggle_mega3m_v14/mega3m/summary.json)
- Small model (15 leaves, 300 trees, top-50 columns): weighted log loss 0.3102 against its own base 0.3145, diff -0.0043, 99% CI [-0.0073, -0.0018]; with the online layer 0.3086 (source: results/srsb_fx/kaggle_final_v17/final/cheap/summary.json)

## 16. Experiment 6 (Nov 19 edits), sources (added 2026-11-22)
Numbers already in chapters 5, 6, 3 and 8 that were missing from FACTS. Each line gives its source: `D1`..`D7` are the
sections of `paper/docs/reports/GBDT-EXPERIMENT-LOG.md` (Axiom repository, /home/amal/fyp/Axiom/), and the other sources
are named in brackets. Derived values say so and show the arithmetic.

Feature and scale steps (validation users 8001-8100; gap to RWKV-Instant, weighted, 99% CI):
- New feature groups, 300 training users: gap +0.0218 [+0.018, +0.028] (source: D1 row 2)
- + learner and card memory (umem), 300 training users: gap +0.0180 [+0.015, +0.022] (source: D1 row 3)
- 63 leaves, learning rate 0.05, 300 training users: gap +0.0174 [+0.014, +0.022] (source: D1 row 4)
- Same model on 1,500 training users (Kaggle, about 6 hours), not kept: gap +0.0151 [+0.012, +0.019]; scale helps about 0.002 (source: D1 row 6)

Final model and validation (source: D5):
- Final GBDT: 1047 trees, about 196k stored numbers, 78 features, trained on 270 users and 10.4M reviews in about 47 minutes on 4 CPU cores (source: D5)
- Ours, validation, weighted log loss 0.3098, unweighted 0.2843, AUC weighted 0.766, unweighted 0.795 (source: D5 validation table)
- RWKV-Instant, validation: 2.76M parameters, trained on users 101 to 4,999 (published checkpoint RWKV_trained_on_101_4999; source: /home/amal/fyp/Axiom/results/srsb_rwkv/RESULTS.md); weighted log loss 0.2966, unweighted 0.2683, AUC weighted 0.796, unweighted 0.826 (source: D5 validation table)
- Pooled GBDT, weighted log loss 0.3148 on srs-benchmark test users (source: results/srsb_1000/compare.txt; the FACTS srsb section above)
- Derived: 0.3148 minus 0.2999 (final model, weighted test) = 0.0149 (source: arithmetic on the two lines above)

Model size (source: results/srsb_beat/final/gbdt_test1000.jsonl.model.txt, read on 2026-11-22; D5):
- Trees: 1047 (source: the model file, count of Tree= lines)
- Leaves: 65,961 in all, the sum of num_leaves over the 1047 trees (source: the model file, read 2026-11-22)
- Derived stored numbers: each split stores a feature index and a threshold (2 numbers), each leaf a value (1 number), so 3 x 65,961 - 2 x 1,047 = 195,789, which is about 196,000 (source: arithmetic on the two lines above; D5 says about 196k)
- RWKV-Instant parameters: 2.76M (source: D5). The exact count is not in any result file, so the book says 2.76 million.
- TAM attention model: 0.63M parameters (source: D3)

Other experiments (validation only):
- Online layer over the GBDT: -0.0042 [-0.0063, -0.0027] (source: D2)
- Per-user boosting, log loss 0.314 to 0.369 (source: D2, the two values 0.314 and 0.369; the second is 0.369 in the log)
- Spearman correlation of the per-user gap with retention -0.72 and with the same-day review share +0.49 (source: D4)
- FSRS ablation (retrain without FSRS features): +0.0016 [+0.0008, +0.0025] for the GBDT, +0.0009 with the online layer; FSRS is under 0.3% of compute (source: D7)
- Elo bands (5): log loss 0.549 (weakest) to 0.084 (strongest); online layer gain 0.0085 to 0.0016 (source: D7)
- FSRS-6 bias by Elo band: +9.2 points (weakest) and -5.7 points (strongest) (source: D7)
- Elo-band experts, best setting -0.00004; hard 5-band from scratch +0.0013 (source: D7)
- Speed (Kaggle, 10 users, 2000 reviews each): ours 0.09 ms per review (CPU); RWKV-Instant about 96 ms (CPU) and 106 ms (T4 GPU) (source: D7)

Alpha values of the keyed statistics (source: /home/amal/fyp/Axiom/fsrs_benchmark/srsb/mega.py, functions specs() and specs2(), read 2026-11-22):
- Smoothing rates 0.02, 0.1 and 0.3 for single attributes of the 1,036 set, and for pairs with y as target (specs())
- Smoothing rate 0.05 for pairs with Hard or Easy as target and for triples (specs())
- Sibling and clock set (specs2()): 0.02, 0.1 and 0.3 for singles; 0.05 and 0.2 for pairs of a core attribute with a sibling or clock attribute; 0.05 for other pairs and for the triples

## 17. After the freeze: second test set, final attempts, speed (added 2026-11-27)
Copied verbatim from the paper FACTS file `/home/amal/fyp/Axiom/paper/FACTS.md`, section `srsb_after` (lines between its
`facts:srsb_after` markers; the markers are not copied). The `(source: ...)` paths are relative to the Axiom repository
`/home/amal/fyp/Axiom/`. The second test set is the same frozen model scored once on users 1001-2000; the two attempts
and the speed runs use validation users only. Derived values used in Chapter 6: compiled final model / compiled FSRS-6 =
19.4 / 0.1, about 200 times; 1 s / 19.4 us is about 51,500, written "about 50,000 predictions per second"; first-set
comparisons (0.017, 0.014, 0.038) are from section 15. The compiled tree time (12.4 us) was measured on 200,000
validation reviews (source: results/srsb_beat/trunc/RESULTS.md).

## srs-benchmark after the freeze: second test set, final attempts, speed

Second test set: the same frozen final model, scored once on users 1001-2000 (no choice made on them):

- Second test set: 1000 users (ids 1001-2000); GBDT + online layer (ours, final): LogLoss weighted 0.2962, unweighted 0.2990; AUC weighted 0.7921, unweighted 0.8010 (source: results/srsb_beat/final2/test2_summary.json)
- Second test set, GBDT (stage 1): LogLoss weighted 0.3013, AUC weighted 0.7876 (source: results/srsb_beat/final2/test2_summary.json)
- Second test set, RWKV-Instant: LogLoss weighted 0.2802, AUC weighted 0.8214 (source: results/srsb_beat/final2/test2_summary.json)
- Second test set, RWKV-Curve: LogLoss weighted 0.3083, AUC weighted 0.7724 (source: results/srsb_beat/final2/test2_summary.json)
- Second test set, FSRS-6: LogLoss weighted 0.3324 (source: results/srsb_beat/final2/test2_summary.json)
- Second test set, ours minus GBDT (stage 1): diff -0.0052, 99% CI [-0.0070, -0.0036] (source: results/srsb_beat/final2/test2_summary.json)
- Second test set, ours minus RWKV-Instant: diff +0.0160, 99% CI [+0.0143, +0.0177] (source: results/srsb_beat/final2/test2_summary.json)
- Second test set, ours minus RWKV-Curve: diff -0.0121, 99% CI [-0.0175, -0.0078] (source: results/srsb_beat/final2/test2_summary.json)
- Second test set, ours minus FSRS-6: diff -0.0362, 99% CI [-0.0432, -0.0307] (source: results/srsb_beat/final2/test2_summary.json)

Final attempts on sequence information (validation users 8001-8100 only):

- Sibling windows (last 5 reviews of other cards of the same note and deck, 45 columns) over a 202-column base: weighted log loss 0.3077 against 0.3083, diff -0.0006, 99% CI [-0.0013, -0.0001], better for 63 of 100 users (source: results/srsb_fx/sibwin_kill/summary.json)
- Small Transformer (model C): 107,073 parameters, trained on users 2001-2600 (5,999,732 rows): weighted log loss 0.3136, AUC 0.7579; RWKV-Instant 0.2966 on the same 100 users (source: results/srsb_seq/c_kaggle_v17/c_main.jsonl.run_info.json)
- Blend of the sibling-window GBDT and model C (weights 0.7/0.3 chosen on users 8001-8050): weighted log loss 0.3068 (100 users); blend minus GBDT on users 8051-8100 -0.0009, 99% CI [-0.0023, +0.0004]; blend minus RWKV-Instant (100 users) +0.0102, 99% CI [+0.0086, +0.0124] (source: results/srsb_seq/blend_c/summary_gbdt_c.json)

Speed, one CPU thread, same machine, batch per user (validation users only):

- Final model with LightGBM: 169.3 us per review (6.9 features, 162.3 trees, 0.13 online layer), 478,743 reviews of 5 users (source: results/srsb_beat/trunc/speed_summary.json)
- Final model with compiled trees (lleaves): trees 12.4 us per review against 163.6 with LightGBM (13x), identical predictions (max difference 1.9e-15); total about 19.4 us per review (source: results/srsb_beat/trunc/speed_summary.json)
- FSRS-6 (default weights) on the same reviews: 0.1 us per review as a compiled kernel, 186 us with the py-fsrs library (source: results/srsb_beat/trunc/speed_summary.json)
- Keeping only the first 800 or 600 of the 1,047 trees, with the online layer: +0.00008 and +0.00017 weighted log loss (source: results/srsb_beat/trunc/speed_summary.json)
