# Backlog (LOW findings)

- [P1] main.tex: remove `\nocite{*}` once chapters cite (Phase 5 polish).
- [P1] references.bib: Zou 2025, Yang 2025, Guttesen 2025 have surname-only authors; user must verify full details (list in FINAL.md).
- [P1] binhex.tex is a local stand-in for the missing TeX file (Arch: install texlive-plaingeneric to get the official one); it was tested correct.
- [P1] Plot font is DejaVu Sans; body is Termes. Consider a serif plot font (Phase 5).
- [P1] fig_paired_forest is 5.80 in, slightly wider than the 5.77 in text width; value labels are 6.5 pt.
- [P1] fig_gap_bias: Ours+κ is almost hidden under Ours (they nearly coincide; say so in the caption).
- [P1] Float placement: a textwidth float alone on a page; tune in Phase 5.
- [P2] PENDING EXTERNAL: a full-Duolingo benchmark (another session, Kaggle, launched 2026-11-03; results → Axiom/results/duolingo_full/) may become "Experiment 3" in Ch 6 once results exist. Not in FACTS yet; do not write numbers until the report exists.
- [P2] tk_lit_timeline: the 2016–2026 milestones are tightly stacked (readable).
- [P2] tk_ffbs: the backward-pass label sits far from its arrows (below the z row).
- [P2] tk_phi_q: the q = 2.0 asymptote runs through the "λ = 0.4" legend row.
- [P2] Ad hoc colours (OU bands, FFBS green, MH orange) sit near the ours/ourskappa colours.
- [P2] tk_sequence: the loop tab overlaps its label; it renders at body font size.
- [P3] Terminology: unify "the model" / "the present model" / "the proposed model" → "the proposed model"; "Ours" in tables and legends.
- [P3] tk_dfd1: the "posterior draws" label touches the D3 store line.
- [P3] Tables 3.1 and 3.2 sit on ~40%-blank pages (float placement).
- [P3] The 2016–2026 cluster in tk_lit_timeline; Fig 2.3 is one page after its first mention.
- [P4] _dyn listing line 190 comment wraps onto two printed lines.
- [P4] Symbols list omits some Ch4 internals (a, m, P, R, J, H, h, e, r, ω̄, T_max, ...).
- [P4] Code issue for the USER (not the book): the cold-card path in predict() ignores state memory (FACTS §10).
- [P5] Accepted: four overfull boxes ≤ 3.2 pt; §7.4 five-line spill onto p.97; Table C.2 alone on p.106 (printed).
- [P5] USER: placeholders (guide, HOD, director, logo); verify Zou/Yang/Guttesen 2025 and Zhou 2023 references.
- (Phase 6, LOW) New colours v2 #00838f, GBDT #e65100, v3 #ad1457 are outside the original PLAN palette (accepted).
- (Phase 6, LOW) references.bib choffin2019das3h "12th International Conference" ordinal is not in FACTS §12 (true, unsourced).

## Phase 7 (2026-11-17)
- TOC has dot leaders; reference TOC has none (look choice, optional).
- [FIXED Phase 9.3] TikZ overfull boxes 0.6–3.2 pt (tk_taxonomy, tk_event_pipeline, tk_split_timeline, tk_module_deps): main.log has no Overfull lines now.
- test_phase8_structure.py loss guard is count-based; could store the 231 old label names.
- (Axiom code, not book) client ResearchWorkspace.tsx:459 says "Exact PG draws", contradicting the truncated-series PG approximation in ch5.
- (Axiom code) engine.ts:584 burnout comment says "last 72h + next 48h"; code uses next three scheduled days.
- [KEPT Phase 9.3] ch7 "not thinned": ResearchWorkspace.tsx line 514 shows retained = iterations − warmup, and the workspace code has no thinning step, so the claim stands.
- [FIXED Phase 9.3] fig_exp5_floors: floors labelled one line each in the right margin with leader lines, value labels inside the bars.

## Phase 9.3 (polish, 2026-11-17)
- [LEFT] Anki floors per user (0.4308) and smoothed (0.4307) differ by 0.0001 and are drawn on top of each other; the caption says so only implicitly. Add one clause to the Experiment 5 figure caption.
- [LEFT] Float distance: Table 6.2, Figure 6.2, Figure 6.11, Figure 6.17, Figure 6.18, Table 7.2 and Table 7.3 sit 2 to 3 pages after their first in-text reference (float placement; not moved).
- [LEFT] Cross-chapter forward references (e.g., Table 6.9 cited in Ch 3) are not counted as float problems.
- [OK] Contact sheets of all 158 pages at 30 dpi: no blank pages except chapter ends, the end of References, and the short page before Chapter 6. No orphaned headings found by a last-line check.
- [OK] No TODO, [GUIDE or ?? in the PDF; the only placeholder is [HOD NAME] (intentional).
- [OK] Zero overfull hbox in main.log (threshold 1 pt and above).
