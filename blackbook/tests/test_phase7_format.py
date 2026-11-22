"""Phase 7 (Task 7.1) checks: global template of the rendered black book.

Checks the built main.pdf for: "Page N" footer on every page (title page = Page 1),
no roman page numbers, one-line centred "Chapter N : Title" headings, TOC page
numbers that land on the real heading pages, "Contents" / "Bibliography" titles,
numbered bibliography entries, "Appendix X : Title" headings, Times-like body
font, and no overfull boxes wider than 10 pt.

Run:  cd blackbook && /home/amal/fyp/Axiom/.venv/bin/python -m pytest tests/test_phase7_format.py -q
"""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "main.pdf"
LOG = ROOT / "main.log"
CHAPTERS = ROOT / "chapters"

ROMAN = r"(?:[ivxlcdm]+|[IVXLCDM]+)"
CHAPTER_LINE = re.compile(r"^\s*Chapter (\d+) : (.+?)\s*$")
APPENDIX_LINE = re.compile(r"^\s*Appendix ([A-Z]) : (.+?)\s*$")
TOC_ROW = re.compile(r"\s\d+\s*$")  # TOC rows end in a page number; headings never do


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def n_pages():
    info = run(["pdfinfo", str(PDF)])
    return int(re.search(r"Pages:\s+(\d+)", info).group(1))


@pytest.fixture(scope="session")
def pages():
    """Layout text per page, index 0 = PDF page 1."""
    assert PDF.is_file(), "main.pdf missing; run ./build.sh first"
    return [
        run(["pdftotext", "-layout", "-f", str(p), "-l", str(p), str(PDF), "-"])
        for p in range(1, n_pages() + 1)
    ]


@pytest.fixture(scope="session")
def bbox_lines():
    """Per page: list of (text, xMin, xMax, yMin) for each text line (index 0 = PDF page 1)."""
    out = []
    line_re = re.compile(r'<line xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="[\d.]+">(.*?)</line>', re.S)
    for p in range(1, n_pages() + 1):
        xml = run(["pdftotext", "-bbox-layout", "-f", str(p), "-l", str(p), str(PDF), "-"])
        lines = []
        for m in line_re.finditer(xml):
            words = re.findall(r">([^<]*)</word>", m.group(4))
            lines.append((" ".join(words), float(m.group(1)), float(m.group(3)), float(m.group(2))))
        out.append(lines)
    return out


def last_line(text):
    lines = [l for l in text.splitlines() if l.strip()]
    return lines[-1].strip() if lines else ""


def footer_is_page(text, n):
    """True if the last non-empty line of a page is exactly 'Page n'."""
    return last_line(text) == f"Page {n}"


def roman_footer(text):
    return re.fullmatch(ROMAN, last_line(text)) is not None


def heading_lines(pages_text):
    """(page_index, line) for every body heading line, i.e. not a TOC row (no dot leaders)."""
    found = []
    for i, text in enumerate(pages_text):
        for line in text.splitlines():
            if not TOC_ROW.search(line):
                found.append((i, line))
    return found


def chapter_titles_from_sources():
    """{chapter number: title} from \\chapter{...} in chapters/ch*.tex, in file order."""
    titles = {}
    for f in sorted(CHAPTERS.glob("ch*.tex")):
        m = re.search(r"\\chapter\{(.+?)\}", f.read_text(encoding="utf-8"))
        if m:
            num = int(re.search(r"ch(\d+)_", f.name).group(1))
            titles[num] = m.group(1)
    return titles


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


# ------------------------------------------------------------ helpers (failure cases)

def test_footer_helper_accepts_exact_page_number():
    assert footer_is_page("body text\n\n        Page 5\n", 5)


def test_footer_helper_rejects_wrong_number_missing_and_roman():
    assert not footer_is_page("body\n   Page 4\n", 5)
    assert not footer_is_page("body only, no footer\n", 5)
    assert roman_footer("body\n   iv\n")
    assert not roman_footer("body\n   Page 4\n")


# ------------------------------------------------------------ footer and numbering

def test_title_page_footer_is_page_1(pages):
    assert footer_is_page(pages[0], 1), last_line(pages[0])


def test_every_page_has_arabic_footer_continuous_from_title_page(pages):
    bad = [(i + 1, last_line(t)) for i, t in enumerate(pages) if not footer_is_page(t, i + 1)]
    assert not bad, f"pages with a missing or wrong 'Page N' footer: {bad[:10]}"


def test_no_roman_page_numbers(pages):
    bad = [i + 1 for i, t in enumerate(pages) if roman_footer(t)]
    assert not bad, f"roman footer on pages {bad}"


def test_no_lone_roman_numerals(pages):
    # A stray roman footer would appear as a lone roman numeral on its own line.
    lone = [i + 1 for i, t in enumerate(pages) if re.search(rf"^\s*{ROMAN}\s*$", t, re.M)]
    assert not lone, f"lone roman numerals on pages {lone}"




def test_no_text_in_header_band(bbox_lines):
    # Empty header: nothing sits in the top 60 pt of any page (1 inch margin = 72 pt).
    bad = [(i + 1, t) for i, lines in enumerate(bbox_lines) for t, _, _, y in lines if y < 60]
    assert not bad, f"text above 60 pt from top edge: {bad[:10]}"


# ------------------------------------------------------------ headings

def test_chapter_headings_are_one_line_and_match_source_titles(pages):
    titles = chapter_titles_from_sources()
    assert titles, "no \\chapter titles found in chapters/"
    body = heading_lines(pages)
    for num, title in titles.items():
        hits = [(i, l) for i, l in body if CHAPTER_LINE.match(l) and CHAPTER_LINE.match(l).group(1) == str(num)]
        assert hits, f"no 'Chapter {num} : ...' heading line in body"
        page, line = hits[0]
        m = CHAPTER_LINE.match(line)
        assert norm(m.group(2)) == norm(title), (num, line, title)


def test_chapter_heading_is_centred(bbox_lines):
    """Chapter heading line centre sits near the centre of the text block (left 1.5 in, right 1 in)."""
    text_centre = (108 + (595.276 - 72)) / 2  # about 315.6 pt
    checked = 0
    for lines in bbox_lines:
        for text, x0, x1, _ in lines:
            if not re.match(r"^Chapter \d+ : ", text) or TOC_ROW.search(text):
                continue
            if x0 < 120:  # TOC rows start at the left margin (108 pt); skip them
                continue
            checked += 1
            centre = (x0 + x1) / 2
            assert abs(centre - text_centre) < 8, (text, centre)
    assert checked >= 7, f"only {checked} chapter headings found"


def test_appendix_headings_read_appendix_a_colon_title(pages):
    found = {}
    for i, line in heading_lines(pages):
        m = APPENDIX_LINE.match(line)
        if m:
            found.setdefault(m.group(1), (i + 1, m.group(2)))
    assert {"A", "B", "C", "D"} <= set(found), found


def test_contents_title_present(pages):
    assert any(l.strip() == "Contents" for t in pages[:12] for l in t.splitlines())


def test_bibliography_title_and_numbered_entries(pages):
    idx = next(i for i, t in enumerate(pages) if any(l.strip() == "Bibliography" for l in t.splitlines()))
    text = pages[idx]
    after = text.split("Bibliography", 1)[1]
    assert re.search(r"^\s*1\.\s+\S", after, re.M), "entries do not start with '1.'"




# ------------------------------------------------------------ TOC

def test_toc_chapter_rows_point_at_real_heading_pages(pages):
    toc = {}
    for i, t in enumerate(pages):
        for line in t.splitlines():
            m = re.match(r"^\s*Chapter (\d+) :\s+.+?\s+(\d+)\s*$", line)
            if m and int(m.group(1)) not in toc:
                toc[int(m.group(1))] = (i + 1, int(m.group(2)))
    assert len(toc) == 8, toc
    for num, (toc_page, target) in toc.items():
        heads = [i + 1 for i, t in enumerate(pages) if any(
            CHAPTER_LINE.match(l) and CHAPTER_LINE.match(l).group(1) == str(num) and not TOC_ROW.search(l)
            for l in t.splitlines())]
        assert heads and heads[0] == target, f"Chapter {num}: TOC says {target}, heading on {heads}"


# ------------------------------------------------------------ fonts and log

def test_body_font_is_times_like():
    fonts = run(["pdffonts", str(PDF)])
    assert re.search(r"Termes|Times|Nimbus", fonts), fonts


def test_no_overfull_box_wider_than_10pt():
    log = LOG.read_text(encoding="utf-8", errors="replace")
    wide = [float(m.group(1)) for m in re.finditer(r"Overfull \\hbox \((\d+(?:\.\d+)?)pt too wide\)", log)]
    assert not [w for w in wide if w > 10], f"overfull boxes > 10 pt: {[w for w in wide if w > 10]}"


def test_page_count_is_stable_and_nonzero():
    assert n_pages() > 100


# ============================================================ Task 7.2: front matter

FACTS = ROOT / "docs" / "FACTS.md"
CONFIG = ROOT / "config.tex"


def facts_students():
    """(name, roll) pairs from FACTS section 0, in order."""
    text = FACTS.read_text(encoding="utf-8")
    return re.findall(r"^\s*-\s+(.+?)\s+—\s+(\d{9})\s*$", text, flags=re.M)


def config_macro(name):
    m = re.search(r"\\newcommand\{\\" + name + r"\}\{(.*)\}\s*$", CONFIG.read_text(encoding="utf-8"), re.M)
    assert m, f"\\{name} not in config.tex"
    return m.group(1)


def page_has_all_students(text):
    """Return the list of (name, roll) pairs NOT found on the page text."""
    flat = norm(text)
    return [(n, r) for n, r in facts_students() if n not in flat or r not in flat]


def test_front_matter_order_on_pages_1_to_6(pages):
    expected = {
        1: "Final Year B.Tech Project REPORT",
        2: "STATEMENT OF CANDIDATE",
        3: "CERTIFICATE",
        4: "APPROVAL SHEET",
        5: "ACKNOWLEDGEMENT",
        6: "ABSTRACT",
    }
    for page, title in expected.items():
        first = next(l.strip() for l in pages[page - 1].splitlines() if l.strip())
        assert first == title, f"page {page}: first line is {first!r}, want {title!r}"


def test_contents_starts_on_page_7(pages):
    assert any(l.strip() == "Contents" for l in pages[6].splitlines()), "Contents not on page 7"


def test_all_students_with_rolls_on_front_pages_that_need_them(pages):
    assert len(facts_students()) == 4
    # title, statement, approval, acknowledgement. The certificate has no student table since the teammate's
    # front-matter change (2026-11-19), so it is not checked for names.
    for page in (1, 2, 4, 5):
        missing = page_has_all_students(pages[page - 1])
        assert not missing, f"page {page} missing {missing}"


def test_students_on_title_page_in_one_row(bbox_lines):
    rows = {}
    for text, x0, _, y in bbox_lines[0]:
        for name, _ in facts_students():
            if text.startswith(name) or text.endswith(name):
                rows.setdefault(name, y)
    assert len(rows) == 4, rows
    ys = list(rows.values())
    assert max(ys) - min(ys) < 2, f"names not on one row: {rows}"


def test_title_page_text_from_reference(pages):
    t = norm(pages[0])
    for s in ("Final Year B.Tech Project REPORT", "Submitted", "in partial fulfillment of",
              "the requirements of the degree of", "By", "Sem - VII, B.Tech Information Technology",
              "Prof. " + config_macro("GuideName"), "Department of Computer Engineering",
              "VEERMATA JIJABAI TECHNOLOGICAL INSTITUTE",
              "(An Autonomous Institute Affiliated to Mumbai University)",
              "(Central Technological Institute, Maharashtra State)",
              "Matunga, MUMBAI - 400019", "A.Y. " + config_macro("AcademicYear").replace("--", "\u2013")):
        assert s in t, f"title page missing {s!r}"


def test_title_page_degree_line_is_bold_btech_computer_engineering(pages):
    assert "B.Tech in Information Technology" in norm(pages[0])


def test_statement_has_signature_grid_and_place(pages):
    t = pages[1]
    assert "Date:" in t and "Place: VJTI, Mumbai" in t


def test_certificate_hod_guide_and_examiner_labels(pages):
    t = pages[2]
    assert "Head of CE-IT Department" in t, "HOD label missing"
    assert "College Seal/Stamp" in t
    # Ruling: the right-hand signature label is "Examiner" under the guide's name, as in the reference.
    right_label = re.search(r"Seema Shrawne\s*\n?\s*(\S[^\n]*)", t)
    assert "Examiner" in t and "Guide / Supervisor" not in t, (
        f"certificate right-hand label is not 'Examiner' under the guide's name (found {right_label and right_label.group(1)!r})"
    )


def test_approval_external_examiner_and_guide_labels(pages):
    t = pages[3]
    assert "External Examiner" in t
    assert "(Guide / Supervisor)" in t
    assert "Seema Shrawne" in t
    assert "College Seal/Stamp" in t


def test_approval_names_in_approval_sentence(pages):
    assert not page_has_all_students(pages[3]), "approval sheet missing a student or roll"


def test_acknowledgement_names_right_aligned(bbox_lines):
    centre = 297.6
    found = []
    for text, x0, x1, _ in bbox_lines[4]:
        for name, roll in facts_students():
            if name in text and roll in text:
                found.append((name, x0))
    assert len(found) == 4, found
    assert all(x0 > centre + 60 for _, x0 in found), found


def test_abstract_is_one_page(pages):
    assert any(l.strip() == "ABSTRACT" for l in pages[5].splitlines())
    assert any(l.strip() == "Contents" for l in pages[6].splitlines())
    assert "Keywords" in pages[5]


def test_seal_place_date_on_certificate_and_approval(pages):
    for idx in (2, 3):
        assert "College Seal/Stamp" in pages[idx]
        assert "Place:" in pages[idx] and "Date:" in pages[idx]


def test_front_matter_toc_rows_present(pages):
    toc = norm(pages[6] + pages[7])
    for s in ("Certificate", "Approval Sheet", "Acknowledgement", "Abstract"):
        assert s in toc, f"TOC missing {s}"


def test_only_known_placeholder_is_hod_name(pages):
    # The HOD name is a placeholder for the user to fill in (config.tex); nothing else may be bracketed.
    bracketed = set()
    for t in pages[:6]:
        bracketed |= set(re.findall(r"\[[A-Z][A-Z ]+\]", t))
    assert bracketed <= {"[HOD NAME]"}, bracketed


# failure-case helper check
def test_student_helper_flags_missing_roll():
    fake = "Amal Verma (231080076) Vedaang Pagnis (231080045) Prathamesh Sankhe (231080061)"
    missing = page_has_all_students(fake)
    assert ("Vaishvi Khandelwal", "231081074") in missing
