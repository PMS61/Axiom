# Phase 7 report: template + front matter to the VJTI reference format (2026-11-17)

## Built
- Template (preamble.tex, main.tex): Times (newtx; commented XeLaTeX block for real Times New Roman), 12 pt, 1.5 spacing.
  Footer "Page N" bottom right on every page, arabic from the title page (= Page 1). Chapter heading one centred bold
  line "Chapter N : Title"; appendices "Appendix A : Title"; sections 14 pt bold. TOC "Contents" with bold
  "Chapter N : Title" rows; front-matter items listed in Contents. Bibliography titled "Bibliography", unsrtnat, "1." labels.
  Links black.
- Front matter rebuilt to reference pages 1–6: Title, Statement of Candidate (frontmatter/statement.tex, replaces
  declaration.tex), Certificate (HOD left / guide "Examiner" right), Approval Sheet (External Examiner / Guide-Supervisor),
  Acknowledgement, Abstract; then Contents, LoF, LoT, Abbreviations, Symbols. config.tex: \DegreeShort, \SemesterLine.

## Tested
tests/test_phase7_format.py (32 tests: footers on all pages, headings, TOC page numbers, front-matter labels, names/rolls).
Full suite: 536 passed, 6 skipped, 1 failed (test_ch3_test_counts_match_code: \NumBenchTests 423 vs 599 tests now in
fsrs_benchmark after the paper work — fix in Phase 9). Build 141 pp, 0 errors, 0 undefined refs.

## Bugs found and fixed
Certificate page numbered 1 (titlepage resets counter); certificate guide label; TOC chapter-number width; LoF/LoT
missing from Contents.

## Next phase must know
Chapter files still old order/titles (Phase 8). \HODName placeholder prints on Certificate and Acknowledgement (user to-do).
