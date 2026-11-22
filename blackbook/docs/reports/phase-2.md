# Phase 2 report: TikZ diagrams

## Built
28 diagrams in figures/tikz/ (DIAGRAMS.md items 1–28), shared styles in figures/tikz/styles.tex
(loaded from preamble.tex), and gallery.tex/gallery.pdf (29 pages, one diagram per page).
- Ch3: tk_architecture, tk_dfd0, tk_dfd1, tk_usecase, tk_class, tk_sequence (pgf-umlsd), tk_activity_sweep,
  tk_event_pipeline, tk_split_timeline
- Ch1/2/5/7: tk_forgetting_curve, tk_spaced_vs_massed, tk_concept_overview, tk_lit_timeline, tk_leitner,
  tk_taxonomy (forest), tk_dir_tree (forest), tk_module_deps, tk_run_pipeline, tk_test_pyramid,
  tk_fsrs_vs_ours, tk_roadmap
- Ch4: tk_graphical_model, tk_ou_paths, tk_phi_q, tk_kappa_rate, tk_pg_logistic, tk_ffbs, tk_gibbs_flow

## Tested
tests/test_diagrams.py: file shape, required labels, sweep and pipeline order, counts vs FACTS, pgfplots
formulas checked numerically, min font \footnotesize, width ≤ \textwidth, height ≤ 18 cm, gallery
build, main build. Full suite: 288 pass. Scratch chapter with tikz, forest and umlsd figures builds.

## Bugs found and fixed
Lifelines through labels and over-width in the sequence diagram; ellipses outside the use-case boundary;
arrows through boxes in module_deps (twice); a hidden day-1 review line; a clipped OU band; fonts
below \footnotesize; a missing PG label; model colours on non-model elements.

## Next phases must know
- Include: `\begin{figure}[htbp]\centering\input{figures/tikz/<name>}\caption{..}\label{fig:<name>}\end{figure}`.
  tk_sequence, tk_taxonomy, tk_dir_tree, tk_ou_paths and tk_phi_q are self-contained environments; \input works the same.
- tk_forgetting_curve is schematic: say so in its caption.
- Exp 1 / ablation colours: λ≈0 brown, λ=5 purple (data plots). The OU-path colours in Ch4 are not model colours.
