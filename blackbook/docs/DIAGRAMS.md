# DIAGRAMS.md — exact spec for every TikZ diagram (Phase 2)

Rules for all diagrams:
- One file per diagram: `figures/tikz/<name>.tex`, containing ONLY a `tikzpicture` (no
  \begin{figure}, no caption). Chapters wrap them: `\begin{figure}[htbp]\centering\input{figures/tikz/<name>}\caption{...}\label{fig:<name>}\end{figure}`.
- Must fit \textwidth (≈ 14.6 cm) and ≤ 18 cm tall. Use `\resizebox{\textwidth}{!}{...}` only if
  needed; prefer correct sizes. Min font \footnotesize. No overlapping labels or arrows through text.
- Style: rounded rectangles, thin dark-grey borders, pale fills (e.g. fsrsopt!12, ours!12),
  arrows `-{Stealth}`. Use PLAN.md model colours when a model is shown. Same style in every diagram:
  define shared styles ONCE in `figures/tikz/styles.tex` (\tikzset{box/.style=..., arrow/.style=...,
  decision/.style=..., store/.style=..., actor/...}) and input it from preamble.tex.
- `figures/tikz/gallery.tex`: standalone document (\documentclass{report} + \input{../../preamble}
  or a copy of needed packages) that shows every diagram on its own page with its name. It must
  compile with `cd figures/tikz && latexmk -pdf gallery.tex`.
- Content must match docs/FACTS.md (names from §8, sweep order from §1). Never invent.

## Task 2.1 — Chapter 3 design diagrams
1. `tk_architecture` — four horizontal layers stacked top-to-bottom, each a wide box with 2–4
   small inner boxes: (1) Data ingestion: HF download (download_users), load_user + event rules;
   (2) Split & protocol: per-user 80th-pct cutoff, card cap, scored-event filter, one-step-ahead;
   (3) Models: FSRS-6 default, FSRS-6 optimised, HLR, Ours, Ours(+κ) [coloured]; (4) Evaluation:
   metrics, paired bootstrap, report (metrics.csv, plots). Arrows between layers. Side store
   cylinders: "anki-revlogs-10k (HF)", "events.parquet", "pred_*.parquet".
2. `tk_dfd0` — context diagram: one central process "0. Retention Benchmark System"; external
   entities (rectangles): Researcher, Hugging Face dataset, (future) Spaced-Repetition App;
   labelled flows: config/CLI args, revlogs, predictions & report, recall probabilities.
3. `tk_dfd1` — level-1 DFD (Yourdon/DeMarco: circles for processes, open-ended rectangles for stores):
   1.0 Download & clean → D1 raw revlogs; 2.0 Split → D2 events.parquet; 3.0 Fit models (train) →
   D3 fitted params/posterior draws; 4.0 Predict scored events → D4 pred_*.parquet; 5.0 Evaluate &
   report → report.md/metrics.csv → Researcher.
4. `tk_usecase` — UML use case: system boundary "Benchmark & Retention Model"; actors Researcher
   (left), Dataset Provider (right), Learner App (right, future, dashed). Use cases: Download data,
   Build event table & split, Fit model, Predict recall probability, Evaluate & compare models,
   Run MCMC diagnostics, Generate report, Resume interrupted run («extend» from Fit model).
5. `tk_class` — UML class diagram (three-compartment boxes): FSRSModel(optimize, n_workers;
   fit(events), predict(events)); HLRModel(lrate, l2wt; fit, predict); OursModel(use_kappa, iters,
   burn, thin, seed, max_draws; fit, predict); LagLogitModel(use_dt; fit, predict);
   DynamicRetentionModelDT(lam, sigma2, kappa, b0, alpha, beta, gamma, tau2; run(), _ffbs(),
   _update_effects(), _update_lam_sigma2(), predict()). An abstract «interface» Model with
   fit(events)/predict(events) realised (dashed hollow-triangle arrows) by the four model classes.
   OursModel ◇—> DynamicRetentionModelDT (composition). DynamicRetentionModelDT ··> sample_pg1
   (pg_sampler) and _ffbs_step_numba («uses», dashed).
6. `tk_sequence` — UML sequence diagram with pgf-umlsd: lifelines Researcher, run.py, data/split,
   Model (each key), metrics/report. Messages: run(args); load_events_source → events;
   make_split → event table; loop [for each model key]: make_model, fit(train), predict(scored),
   save pred_<key>.parquet (opt: skip if --resume and file exists); build_report → metrics.csv,
   paired.csv, report.md.
7. `tk_activity_sweep` — UML activity diagram of ONE Gibbs sweep, top to bottom, exactly FACTS §1
   order: start → compute φ, q (_dyn) → draw ω ~ PG(1, ψ) → FFBS draw ψ → Gaussian draws b0, α, β,
   γ, g0 → Inverse-Gamma draws τ² → MH on log λ (5 proposals) → decision [use κ?] yes: MH on κ
   (5 proposals) → merge → Inverse-Gamma draw σ² → decision [it ≥ burn-in and on thin step?] yes:
   store draw → decision [more iterations?] loop back to top / end.
8. `tk_event_pipeline` — left-to-right funnel of filtering rules: raw revlog rows → drop rating 0 →
   keep state 4 → drop cards whose first kept review is not new → recompute gaps (elapsed_days, dt_days)
   → label y = 1[rating > 1] → card cap (≤ 1000/user) → event table. Bottom: final counts
   768,658 events, 99,074 cards, 100 users.
9. `tk_split_timeline` — one user's time axis (day_offset). Shaded TRAIN region up to the cutoff
   (80th pct), TEST region after. Ticks for reviews of two example cards (two rows); in test,
   mark scored events (filled) vs history-only events (hollow: same-day or first review). An arrow
   illustrating one-step-ahead: "predict event k using all events < k". Counts box: train 606,364;
   test 162,294; scored 95,400.

## Task 2.2 — Chapters 1, 2, 5, 7 diagrams
10. `tk_forgetting_curve` (pgfplots) — schematic retention R(t) = exp(−(t − t_r)/S_r) after each
   review t_r ∈ {0, 1, 3, 8, 20} days, with S growing (1, 2.5, 6, 15, 40); jumps back to 1 at each
   review (vertical dashed lines labelled "review"); a grey curve with no reviews (S = 1). Axes:
   days 0–40, retention 0–1. Label "schematic" in caption, not in plot.
11. `tk_spaced_vs_massed` — two horizontal timelines (days 0–30): "Massed" (5 reviews on day 0–1)
   vs "Spaced" (reviews at 0, 1, 3, 8, 20), dots on lines, brace labels.
12. `tk_concept_overview` — left-to-right: Review logs (y, Δt) → Bayesian state-space model (latent
   memory ψ(t)) → P(recall at time t) with uncertainty → Scheduler (choose next review) → back to
   Review logs (loop arrow). Scheduler box dashed and labelled "future work".
13. `tk_lit_timeline` — horizontal timeline 1885–2026 with milestones: Ebbinghaus 1885; Pimsleur
   1967; Leitner 1972; SM-2 1990 (Wozniak); Carter & Kohn / Frühwirth-Schnatter FFBS 1994; Polson et al.
   Pólya-Gamma 2013; Settles & Meeder HLR 2016; Walsh et al. PPE 2018; Ye et al. (FSRS) 2022;
   Zhou et al. HOUM 2023; FSRS-6 / anki-revlogs-10k 2024–26; This work 2026. Alternate labels
   above/below to avoid overlap.
14. `tk_leitner` — five boxes (Box 1…5) with review intervals (every day, 2, 4, 8, 16 days);
   green arrow "correct → next box", red arrow "wrong → Box 1".
15. `tk_taxonomy` — tree (forest package): "Memory / recall models" → Heuristic schedulers (Pimsleur,
   Leitner, SM-2); Trainable regression (HLR, PPE, LagLogit); State-based models (FSRS-6 [deterministic
   2-D state], HOUM [continuous-time OU], Ours [Bayesian OU state-space]); Neural sequence models
   (RNN/LSTM, Transformers — mention only).
16. `tk_dir_tree` — directory tree (forest, "folder" style or simple indented tree) of the repo parts:
   AnkiFirstRun/ (dynamic_retention_dt.py, train/test parquet), pg_sampler.py, fsrs_benchmark/
   (data.py, split.py, metrics.py, run.py, report.py, supplementary.py, models/ {fsrs_model.py,
   hlr.py, ours.py, laglogit.py, dynamic_retention_gpu.py}, tests/), model_diagnostics/,
   experiments/, results/full_u100_c1000/, docs/.
17. `tk_module_deps` — module dependency graph: run.py → data.py, split.py, models/*, report.py;
   report.py → metrics.py; ours.py → dynamic_retention_dt.py → pg_sampler.py, numba kernel;
   fsrs_model.py → py-fsrs; hlr.py (standalone). External libs as grey ellipses (numpy, pandas,
   numba, py-fsrs/torch, matplotlib).
18. `tk_run_pipeline` — flow with caching: for each model key: decision "pred_<key>.parquet exists
   and --resume?" yes → load cached; no → fit → predict → save. Then all keys → report.
19. `tk_test_pyramid` — pyramid with three layers: unit tests (metrics known answers, data rules,
   split invariants), model tests (FSRS adapter, HLR port vs Duolingo code, ours fit/predict), end-to-end
   & leakage tests (label-flip invariance, run/resume, report). Side note: "276 tests (pytest)".
20. `tk_fsrs_vs_ours` — two columns side by side comparing FSRS-6 and Ours: inputs (4 grades vs
   binary y), state (2-D S, D deterministic vs 1-D ψ stochastic), parameters (21 per user vs
   pooled λ, σ² + hierarchical α_u, β_i, γ_u), uncertainty (none vs posterior), fit cost (≈11 min
   for 100 users vs ≈7.6 h). Rows aligned.
21. `tk_roadmap` — future-work roadmap: three lanes (Short term / Medium / Long term): multi-chain
   long runs & convergence; per-user λ & informative priors / reparameterisation; evaluate
   interweaving kernel; ordinal PG for 4 grades; 2-D state; scheduling by optimal control; app integration.

## Task 2.3 — Chapter 4 mathematical diagrams (pgfplots curves computed from FACTS §1 formulas)
22. `tk_graphical_model` — directed graphical model with plates: plate "users u" containing α_u,
   γ_u; plate "items i" containing β_i; plate "sequences n" containing a chain ψ_{n,1} → ψ_{n,2} →
   … → ψ_{n,T}, each ψ_{n,t} → y_{n,t} (shaded observed), ω_{n,t} (auxiliary, dashed) attached to
   ψ/y, Δt_{n,t} (observed, small square) → transition arrows, X_{n,t} (observed) → μ_{n,t} → ψ_{n,t}.
   Globals outside plates: b0, g0, λ, κ, σ², τ²_α, τ²_β, τ²_γ with arrows to what they affect.
23. `tk_ou_paths` — pgfplots: mean m(t) = μ + (m0 − μ)e^{−λt} with ±2 sd band,
   sd(t) = sqrt(σ²(1−e^{−2λt})/(2λ)), for λ ∈ {0.05, 0.4, 1.9}, μ = 2.3, m0 = 4, σ² = 0.2;
   t ∈ [0, 30] days; three colours, legend with λ values.
24. `tk_phi_q` — two side-by-side pgfplots panels (groupplots or two axes): φ(Δt) = e^{−λΔt} and
   q(Δt) = σ²(1−e^{−2λΔt})/(2λ) for λ ∈ {0.05, 0.4, 1.9}, σ² = 0.2, Δt ∈ [0, 30] (log x optional).
   Mark the asymptote σ²/(2λ) as dashed lines.
25. `tk_kappa_rate` — λ_eff = λ e^{−κ C}, C = log(1 + n) for n = 0…30 successes, λ = 1.5,
   κ ∈ {−0.2, 0, 0.2}; x-axis "previous successful recalls n".
26. `tk_pg_logistic` — two panels: (a) sigmoid(ψ) for ψ ∈ [−6, 6]; (b) E[ω] = tanh(ψ/2)/(2ψ)
   (value 0.25 at ψ = 0) for ψ ∈ [−6, 6], labelled "PG(1, ψ) mean weight = precision of pseudo-obs z".
27. `tk_ffbs` — schematic: a row of states ψ_1 … ψ_T; forward pass arrows (left→right, blue)
   labelled "Kalman filter: a_t, R_t, m_t, P_t"; backward pass arrows (right→left, green) labelled
   "sample ψ_T ~ N(m_T, P_T), then ψ_t | ψ_{t+1}"; pseudo-observations z_t (with variance 1/ω_t)
   below each state.
28. `tk_gibbs_flow` — compact cycle diagram (circle of 7 nodes) of the sweep blocks: ω → ψ (FFBS) →
   effects (b0, α, β, γ, g0) → τ² → λ (MH) → κ (MH, optional) → σ² → back to ω. Colour MH nodes
   differently from conjugate Gibbs nodes; legend "conjugate draw" vs "Metropolis–Hastings".
