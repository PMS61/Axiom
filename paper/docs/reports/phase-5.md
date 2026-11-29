# Paper Phase 5 report: final srs-benchmark results (2026-11-22)

## What was built
- **5.1 Facts.** `fsrs_benchmark/paper_export.py` has a `--srsb_final` flag. It writes two FACTS sections, `srsb_test` (pre-registered test, 1,000 users) and `srsb_gap` (validation users 8001-8100, gap analysis), plus `paper/data/srsb_test.csv`, `srsb_gap.csv` and `srsb_ablation.csv`. Every number is read from the result files named in `docs/SRSB_FINAL_BRIEF.md`. Rounding is half-up on the file's printed decimal.
- **5.2 Tables.** `paper/scripts/make_tables.py` adds two pre-registered rows to `tables/srsb.tex`. It also writes `tables/srsb_gap.tex` (table*, see Known limits).
- **5.3 Text.** New paragraphs in `sections/results.tex` (pre-registered model, subsection "Where the remaining gap lies", the gap table), `models.tex` (benchmark-tuned variant), the abstract (both main files), `intro.tex` (one contribution), `discussion.tex`, `limitations.tex` (four items), `conclusion.tex`. Every number carries a `% FACTS:` tag.
- **5.4 Publishability.** Hard-coded section numbers are now `\ref`s with labels on all eight sections. The layout reserve before the Discussion heading uses `needspace` with a length macro. The two main files differ only in the author block, the camera switch, the acknowledgements placeholder and the header comments.

## Tested
- `test_paper_export_srsb_final.py`: 13 passed. Values are checked against the result files, the export is idempotent, the other FACTS sections are unchanged, a missing or malformed input raises a clear error, and the candidate and out-of-comparison counts come from the files.
- `test_paper_tables.py`: 7 passed. Pre-registered rows, the gap table rows, and the CI row under each value.
- `test_paper_export.py`: 25 passed.
- `test_paper_export_verify.py`: 6 passed. `test_check_paper.py`: 31 passed.
- `check_paper.py`: 0 problems.
- `build.sh`: both PDFs build. No `??`, no undefined citation or reference.
- Anonymity: `pdftotext` of `main.pdf` has no hit for the author surnames, VJTI, Veermata, Mumbai, the GitHub handle, the Kaggle handle or "Axiom". The only URLs are third-party (the srs-benchmark repository and a Hugging Face dataset).

## Bugs found and fixed
- A malformed result file raised a bare `JSONDecodeError`, and a missing key a bare `KeyError`. Both now name the file.
- The RWKV-Instant 87-user row was missing from `srsb_gap.csv`. Added from the file, not typed.
- Single-column gap table did not fit: the first version was 190pt over the EDM column, and the last single-column version was about 30pt over. The `\shortstack` cells also misaligned. Switched to table*.
- Re-running the export dropped blank lines after a block (`update_facts` used `lstrip`). Fixed.
- Half-way rounding: 0.31425 and 0.30485 now round up, matching the brief and the existing srsb section.
- Answer-duration ablation: the file's diff is 0.00375, which rounds to +0.0038. The brief says +0.0037; FACTS wins, and the text uses +0.0038.
- The 55% gap closure is attributed to keyed statistics and the online layer together. Keyed statistics alone close less (0.0169 to 0.0086).
- The Discussion heading was stranded at the foot of a column. Fixed by reflow.
- Several sentences were wrong or unclear and were rewritten: a double negative ("lower it by $-$"), "the four rows reach", an undefined "sibling and clock set", and the second place attributed to the keyed statistics instead of the pre-registered model.
- Abstract trimmed to 236 words (counted with `pdftotext` of `main.pdf`, the words between ABSTRACT and Keywords).

## Known limits
- The body ends on page 10 in both PDFs, with the references on pages 10-11. The margin is small: any further text pushes the body onto page 11.
- Gap table `tab:srsb_gap` is table*, so it sits at the top of page 9, one page after its first citation. The last single-column version overflowed the EDM column by about 30pt (the first by 190pt), and the table text cannot shrink further without breaking the footnotesize rule.
- Overfull boxes above 5pt that predate this phase and were left alone: abstract line (6.5pt), related work "Public benchmarks" run-in heading (9.8pt), results "v1 margin" sentence (6.7pt), limitations "Validation and model coverage" (6.6pt). Largest box in the whole paper: 9.8pt, below the 10pt limit.
- The ablations use 34 validation users. The sibling effect is an upper bound, because the network never saw note equal to card in training.
- The keyed statistics were never run on test users. The pre-registered model was scored once on test users 1-1000.
- The RWKV-Instant comparison covers 87 of the 100 validation users. The 13 largest did not fit in memory.
- Intervals in the mega3m and cheap summaries have no stated level; the 99% level is taken from the fx code default.

## LOW backlog
- The Phase 5 LOW items are the four `(Phase 5, LOW)` lines in `paper/docs/BACKLOG.md`. None blocks the paper.
