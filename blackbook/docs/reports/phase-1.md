# Phase 1 report: scaffold, build, data figures

## Built
- LaTeX skeleton: main.tex, config.tex (names, roll numbers, placeholder macros for guide/HOD/director/year),
  preamble.tex (Mumbai/VJTI format, colours fsrsopt/fsrsdef/hlr/ours/ourskappa/laglogit, `algobox`
  tcolorbox environment, listings style, natbib numeric), build.sh (latexmk), front matter (title,
  certificate, approval, declaration, acknowledgement, abstract stub, abbreviations, symbols), seven
  chapter files with all OUTLINE section headings + `% TODO`, appendices.tex, references.bib (31 entries).
- binhex.tex: local stand-in (newtx needs it; the TeX tree lacks it). Tested correct for 18 values.
- scripts/make_figures.py (~7 s) → 15 data PDFs in figures/data/ + SOURCES.md. It asserts key values
  against FACTS and aborts on drift.

## Tested
tests/test_build.py, test_bib.py, test_binhex.py, test_figures.py: 144 pass. The build has 0 errors and
0 undefined refs (24 pages, all stubs). Figure include at \textwidth checked in a scratch build.

## Bugs found and fixed
Page numbering (roman/arabic), swallowed spaces after name macros, declaration layout, missing bib
titles, wrong authors (Ye, Walsh), printed "verify" notes, the forest plot hiding HLR, overlapping
gap curves, the gate label on bars, inconsistent Exp 1 colours, "-0.000".

## Next phases must know
- Include figures as `\includegraphics[width=\textwidth]{figures/data/<name>.pdf}`. Names are in SOURCES.md.
- Figure colours for Exp 1 extras: λ≈0 brown #8d6e63, λ=5 purple #6a1b9a.
- user_wins.csv: users_lower_log_loss = users where `model` beats `reference`.
- \nocite{*} is still in main.tex (remove in Phase 5).
- Floats: use [htbp]; fix lonely-float pages in Phase 5.
