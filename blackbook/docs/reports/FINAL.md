# Black book: final summary

## What it is
`blackbook/main.pdf`: a 125-page B.Tech project report (University of Mumbai / VJTI format) for
"A Continuous-Time Hierarchical Bayesian State-Space Model for Spaced Repetition". It rebuilds the
user's Word draft (`source/draft.pdf`) in LaTeX. Every claim is checked against the code and result
files (`docs/FACTS.md`), and the draft's false claims are removed.

Contents: front matter (title, certificate, examiner approval, declaration, acknowledgement, abstract,
TOC, LoF, LoT, abbreviations, symbols), 7 chapters, references (31), appendices A–D.
49 figures (28 TikZ diagrams and 21 data plots generated from the real result files) and 29 tables.

## How to build and test
```
cd /home/amal/fyp/Axiom/blackbook
./build.sh                                   # latexmk → main.pdf
/home/amal/fyp/Axiom/.venv/bin/python scripts/make_figures.py      # regenerate data plots (~10 s)
/home/amal/fyp/Axiom/.venv/bin/python -m pytest tests -q           # 414 tests
```
The diagram gallery is in figures/tikz/gallery.tex. Test counts in the text come from \NumBenchTests in config.tex.

## Only you can do
1. **Fill the placeholders** in `config.tex`: \GuideName, \HODName, \DirectorName (and \AcademicYear, currently
   2026--2027). Replace the "VJTI LOGO" box on the title page with the logo image.
2. **Verify three references** in `references.bib`: Zou et al. 2025 (Cell Reports), Yang et al. 2025
   (Communications Biology) and Guttesen et al. 2025 (Cognition) came from your draft, with no local PDF. Add full
   author lists, volume and pages. Also check Zhou, Tejero-Cantero & Wu 2023 (HOUM, CCN).
3. **Check your college's format rules** (margins, fonts, page order) against this Mumbai-standard layout.
4. **Decide about the code finding (FACTS §10)**: `predict()` gives cards first seen in the test period no latent-state
   memory between their test reviews (43.5% of Anki scored events). The book documents it as a limitation.
   Fixing it would need a rerun of the benchmark.
5. **Optional, TeX install**: `sudo pacman -S texlive-plaingeneric` gives the official binhex.tex. The local
   stand-in in blackbook/ is tested and works.
6. **Commit** blackbook/ when happy (nothing was committed).

## Known limits (accepted)
- All model scores are provisional: no MCMC run met the convergence gate (stated throughout).
- Four overfull boxes ≤ 3.2 pt (invisible), one five-line spill onto p.97, and Table C.2 alone on a page.
- The book reports the Duolingo run as it stood on 2026-11-04. OursV2 / Phase 6 work from the other session is
  deliberately excluded. If it produces final results, add them as a new section.
