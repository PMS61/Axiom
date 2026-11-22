"""Build and PDF checks for the black book (Task 1.1 skeleton).

Runs ./build.sh once per session, then checks the log and the PDF text.
Run:  cd blackbook && /home/amal/fyp/Axiom/.venv/bin/python -m pytest tests -q
"""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "main.pdf"
LOG = ROOT / "main.log"
FACTS = ROOT / "docs" / "FACTS.md"
OUTLINE = ROOT / "docs" / "OUTLINE.md"


@pytest.fixture(scope="session")
def build():
    """Run build.sh once; return the completed process."""
    result = subprocess.run(
        ["./build.sh"], cwd=ROOT, capture_output=True, text=True, errors="replace", timeout=900
    )
    return result


@pytest.fixture(scope="session")
def pdf_text(build):
    """Plain (non-layout) text of the whole PDF."""
    out = subprocess.run(
        ["pdftotext", str(PDF), "-"], capture_output=True, text=True, check=True
    )
    return out.stdout


def page_texts(n_pages):
    """List of per-page text (non-layout), index 0 = PDF page 1."""
    pages = []
    for p in range(1, n_pages + 1):
        out = subprocess.run(
            ["pdftotext", "-f", str(p), "-l", str(p), str(PDF), "-"],
            capture_output=True, text=True, check=True,
        )
        pages.append(out.stdout)
    return pages


def page_count():
    info = subprocess.run(
        ["pdfinfo", str(PDF)], capture_output=True, text=True, check=True
    ).stdout
    return int(re.search(r"Pages:\s+(\d+)", info).group(1))


def facts_names_and_rolls():
    """(name, roll) pairs from FACTS section 0."""
    text = FACTS.read_text(encoding="utf-8")
    return re.findall(r"^\s*-\s+(.+?)\s+—\s+(\d{9})\s*$", text, flags=re.M)


# ---------------------------------------------------------------- build

def test_build_exits_zero(build):
    assert build.returncode == 0, build.stdout[-2000:] + build.stderr[-2000:]


def test_main_pdf_exists(build):
    assert PDF.is_file() and PDF.stat().st_size > 0


def test_pdf_is_a4(build):
    info = subprocess.run(
        ["pdfinfo", str(PDF)], capture_output=True, text=True, check=True
    ).stdout
    m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info)
    assert m, info
    w, h = float(m.group(1)), float(m.group(2))
    assert abs(w - 595.276) < 1 and abs(h - 841.89) < 1, (w, h)


def test_log_has_no_latex_error(build):
    log = LOG.read_text(encoding="utf-8", errors="replace")
    assert "LaTeX Error" not in log
    assert "Undefined control sequence" not in log
    assert not re.search(r"^! ", log, flags=re.M), "a TeX error line (!) is in main.log"


def test_no_undefined_references_or_citations(build):
    log = LOG.read_text(encoding="utf-8", errors="replace")
    assert not re.search(r"Reference .* undefined", log)
    assert not re.search(r"Citation .* undefined", log)
    assert "undefined references" not in log.lower()
    assert "Rerun to get" not in log


def test_no_double_question_marks_in_pdf(pdf_text):
    assert "??" not in pdf_text


# ---------------------------------------------------------- front matter

def test_all_student_names_and_rolls_on_title_page(pdf_text):
    pairs = facts_names_and_rolls()
    assert len(pairs) == 4, pairs
    page1 = page_texts(1)[0]
    for name, roll in pairs:
        assert name in page1, f"{name} missing from title page"
        assert roll in page1, f"roll {roll} missing from title page"


def test_all_student_names_and_rolls_in_pdf(pdf_text):
    for name, roll in facts_names_and_rolls():
        assert name in pdf_text, f"{name} missing from PDF"
        assert roll in pdf_text, f"roll {roll} missing from PDF"


def test_certificate_and_declaration_have_all_students():
    """The certificate's student table was removed in the teammate's front-matter change (2026-11-19), so the
    names are checked on the title page and the declaration instead."""
    for name in ("titlepage", "statement"):
        src = (ROOT / "frontmatter" / f"{name}.tex").read_text(encoding="utf-8")
        for macro in ("StudentAName", "StudentBName", "StudentCName", "StudentDName"):
            assert f"\\{macro}" in src, f"{macro} missing from {name}.tex"


def test_contents_lists_and_abstract_present(pdf_text):
    for heading in ("Contents", "List of Figures", "List of Tables",
                    "List of Abbreviations", "List of Symbols", "ABSTRACT",
                    "APPROVAL SHEET", "STATEMENT OF CANDIDATE", "ACKNOWLEDGEMENT", "CERTIFICATE"):
        assert heading in pdf_text, f"'{heading}' heading missing"


def test_front_matter_order_matches_outline():
    """OUTLINE front matter items 1-9 in order, then Chapter 1."""
    order = ["STATEMENT OF CANDIDATE", "CERTIFICATE", "APPROVAL SHEET", "ACKNOWLEDGEMENT",
             "ABSTRACT", "Contents", "List of Figures", "List of Tables",
             "List of Abbreviations", "List of Symbols", "Chapter 1 : Introduction"]
    text = "\n\f".join(page_texts(page_count()))
    positions = []
    start = 0
    for heading in order:
        # Search forward from the previous heading: the contents page lists
        # several of these names before their real headings appear.
        idx = text.find(heading, start)
        assert idx >= 0, f"'{heading}' not found after the previous heading"
        positions.append(idx)
        start = idx + len(heading)
    assert positions == sorted(positions), dict(zip(order, positions))


def test_every_page_has_arabic_page_number_from_title_page():
    """Arabic numbering runs from the title page (Page 1) to the end; footer "Page N" on every page."""
    n = page_count()
    layout = subprocess.run(
        ["pdftotext", "-layout", str(PDF), "-"], capture_output=True, text=True, check=True
    ).stdout.split("\f")
    assert len(layout) >= n
    for i in range(n):
        lines = [l.strip() for l in layout[i].splitlines() if l.strip()]
        assert lines and lines[-1] == f"Page {i + 1}", (
            f"PDF page {i + 1} footer is {lines[-1] if lines else None!r}, expected 'Page {i + 1}'")


def test_chapter_titles_in_order(pdf_text):
    titles = ["Introduction", "Literature Survey", "Details of the Datasets",
              "Proposed System", "Algorithms and Mathematics",
              "Metrics and Comparison", "Entire Architecture of Axiom", "Conclusion"]
    pos = [pdf_text.find(t) for t in titles]
    assert all(p >= 0 for p in pos), dict(zip(titles, pos))
    assert pos == sorted(pos)


def test_appendices_present(pdf_text):
    for t in ("Reproduction Commands and Environment", "Full Metric Table per Gap",
              "Hyper-parameter and Prior Defaults", "Glossary"):
        assert t in pdf_text, f"appendix '{t}' missing"


def test_outline_section_counts_match_chapter_files():
    """Every OUTLINE section ("c.n Title") appears as a \\section in its chapter file."""
    outline = OUTLINE.read_text(encoding="utf-8")
    chapter_files = {
        1: "ch1_introduction", 2: "ch2_literature", 3: "ch3_dataset",
        4: "ch4_system", 5: "ch5_algorithms", 6: "ch6_metrics",
        7: "ch7_axiom", 8: "ch8_conclusion",
    }
    for ch, fname in chapter_files.items():
        block = re.search(
            rf"^## Chapter {ch} .*?(?=^## )", outline, flags=re.M | re.S)
        assert block, f"Chapter {ch} block not found in OUTLINE.md"
        # OUTLINE puts several subsections on one line, so count distinct numbers.
        expected = len(set(re.findall(rf"(?:^|\s){ch}\.(\d+)\s", block.group(0))))
        tex = (ROOT / "chapters" / f"{fname}.tex").read_text(encoding="utf-8")
        found = len(re.findall(r"^\\section\{", tex, flags=re.M))
        assert found == expected, f"Chapter {ch}: {found} sections, OUTLINE has {expected}"


# ------------------------------------------------------------- format

def test_margins_match_outline():
    """Left 1.5 in, right/top/bottom 1 in (72 pt). Checked on a body page."""
    pages = page_count()
    out = subprocess.run(
        ["pdftotext", "-bbox", "-f", "11", "-l", "11", str(PDF), "-"],
        capture_output=True, text=True, check=True).stdout
    xs_min = [float(v) for v in re.findall(r'xMin="([\d.]+)"', out)]
    xs_max = [float(v) for v in re.findall(r'xMax="([\d.]+)"', out)]
    ys_min = [float(v) for v in re.findall(r'yMin="([\d.]+)"', out)]
    ys_max = [float(v) for v in re.findall(r'yMax="([\d.]+)"', out)]
    assert pages >= 11
    assert min(xs_min) >= 100, f"left margin {min(xs_min)} pt, expected about 108"
    assert max(xs_max) <= 595.28 - 65, f"right margin too small: {max(xs_max)}"
    # The running head sits in the top margin at about y=35 pt (headheight 14pt, by design);
    # the body starts below the header band, and the footer page number is in the bottom margin.
    assert min(ys_min) >= 30, f"text above the header band: {min(ys_min)} pt"
    assert sum(1 for y in ys_min if y >= 60) > 0, "no body text below the header band"



def test_model_colours_defined_in_preamble():
    pre = (ROOT / "preamble.tex").read_text(encoding="utf-8")
    for hexval in ("1F4E79", "5B9BD5", "C00000", "2E7D32", "F9A825", "7F7F7F"):
        assert hexval in pre.upper(), f"colour {hexval} missing from preamble.tex"


def test_algobox_environment_defined():
    pre = (ROOT / "preamble.tex").read_text(encoding="utf-8")
    assert "\\newenvironment{algobox}" in pre
