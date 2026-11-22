"""references.bib checked against docs/FACTS.md section 7 (titles from 7.1).

- every FACTS section 7 reference has a bib entry with the right surname and year
- no bib entry without a FACTS source; every DOI in the bib appears in FACTS.md
- entries whose title FACTS 7.1 gives must not keep "[title to be verified]"
"""
import re
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BIB = (ROOT / "references.bib").read_text(encoding="utf-8")
FACTS_TEXT = (ROOT / "docs" / "FACTS.md").read_text(encoding="utf-8")


def norm(s):
    """ASCII lowercase letters only; LaTeX accents and braces removed."""
    s = re.sub(r'\\[\'"^`~=.]', "", s)
    s = s.replace("{", "").replace("}", "").replace("~", "")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z]", "", s.lower())


def parse_bib(text):
    """Return a list of dicts with key, type and fields (balanced braces)."""
    entries = []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        etype, key = m.group(1).lower(), m.group(2)
        i, depth, j = m.end(), 1, m.end()
        while j < len(text) and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        body = text[i:j - 1]
        fields = {}
        for fm in re.finditer(r"(\w+)\s*=\s*", body):
            name, k = fm.group(1).lower(), fm.end()
            if k < len(body) and body[k] == "{":
                d, n = 0, k
                while n < len(body):
                    if body[n] == "{":
                        d += 1
                    elif body[n] == "}":
                        d -= 1
                        if d == 0:
                            break
                    n += 1
                fields.setdefault(name, body[k + 1:n])
            else:
                vm = re.match(r"([^,\n]+)", body[k:])
                if vm:
                    fields.setdefault(name, vm.group(1).strip())
        entries.append({"key": key, "type": etype, "fields": fields})
    return entries


ENTRIES = parse_bib(BIB)


def first_surname(entry):
    """Normalised surname of the first author."""
    author = entry["fields"].get("author", "")
    first = re.split(r"\s+and\s+", author)[0]
    return norm(first.split(",")[0])


def by_surname(surname, year=None):
    """Entries whose first author's surname contains `surname`."""
    hits = [e for e in ENTRIES if norm(surname) in first_surname(e)]
    if year is not None:
        hits = [e for e in hits if e["fields"].get("year", "").startswith(year)]
    return hits


# (label, first-author surname or None, year, title substring or None)
FACTS_REFS = [
    ("Settles & Meeder", "Settles", "2016", None),
    ("Fordyce et al.", "Fordyce", "2025", None),
    ("de Lima & Buratto", "Lima", "2024", None),
    ("Evans et al.", "Evans", "2024", None),
    ("Endres et al.", "Endres", "2025", None),
    ("Kukushkin et al.", "Kukushkin", "2024", None),
    ("Guttesen et al. 2026", "Guttesen", "2026", None),
    ("Serra et al.", "Serra", "2025", None),
    ("Lee & Jung", "Lee", "2025", None),
    ("Polson et al.", "Polson", "2013", None),
    ("Carter & Kohn", "Carter", "1994", None),
    ("Fruhwirth-Schnatter", "Fruhwirth", "1994", None),
    ("West & Harrison", "West", "1997", None),
    ("Sarkka & Solin", "Sarkka", "2019", None),
    ("Ebbinghaus", "Ebbinghaus", "1885", None),
    ("Leitner", "Leitner", "1972", None),
    ("Wozniak (SM-2)", "Wozniak", "1990", None),
    ("Pimsleur", "Pimsleur", "1967", None),
    ("Gelman & Rubin", "Gelman", "1992", None),
    ("Vehtari et al.", "Vehtari", "2021", None),
    ("Lam et al. (Numba)", "Lam", "2015", None),
    ("Van Loan", "VanLoan", "1978", None),
    ("Yu & Meng", "Yu", "2011", None),
    ("Ye, Su & Cao", "Ye", "2022", None),
    ("Walsh et al.", "Walsh", "2018", None),
    ("py-fsrs", None, None, "py-fsrs"),
    ("anki-revlogs-10k", None, None, "anki-revlogs-10k"),
    ("Zhou et al. (HOUM)", "Zhou", "2023", None),
    ("Zou et al.", "Zou", "2025", None),
    ("Yang et al.", "Yang", "2025", None),
    ("Guttesen et al. 2025", "Guttesen", "2025", None),
]

# Entries whose full title FACTS 7.1 gives, keyed by first-author surname.
TITLED_IN_FACTS_71 = [
    "Polson", "Carter", "Fruhwirth", "Ebbinghaus", "Leitner", "Wozniak",
    "Pimsleur", "Gelman", "Vehtari", "Lam", "VanLoan", "Yu", "Walsh", "Zhou",
]


# ---------------------------------------------------------------- coverage

@pytest.mark.parametrize("label,surname,year,title", FACTS_REFS,
                         ids=[r[0] for r in FACTS_REFS])
def test_every_facts_reference_has_an_entry(label, surname, year, title):
    if title is not None:
        assert any(title in e["fields"].get("title", "") for e in ENTRIES), label
        return
    hits = by_surname(surname, year)
    assert hits, f"no bib entry for {label} ({year})"


def test_no_bib_entry_outside_facts():
    # Phase 6: FACTS 12 adds Ke, Friedman, Lindsey, Choffin, Settles (2018), Osika, Shu.
    allowed = {norm(s) for _, s, _, _ in FACTS_REFS if s} | {"openspacedrepetition"} | {
        "ke", "friedman", "lindsey", "choffin", "osika", "shu",
        "pelanek", "peng"}  # Elo and RWKV references added by the teammate (2026-11-19); FACTS 7 marks them unverified
    for e in ENTRIES:
        assert first_surname(e) in allowed or any(
            norm(a) in first_surname(e) for a in allowed), (
            f"{e['key']} is not in FACTS section 7")


# ------------------------------------------------------------- DOIs

def test_every_bib_doi_appears_in_facts():
    for e in ENTRIES:
        doi = e["fields"].get("doi")
        if doi:
            assert doi in FACTS_TEXT, f"DOI {doi} in {e['key']} is not in FACTS.md"


def test_every_facts_doi_is_in_bib():
    facts_dois = {d.rstrip(".") for d in re.findall(r"doi:(10\.[^\s,)]+)", FACTS_TEXT)}
    bib_dois = {e["fields"].get("doi") for e in ENTRIES}
    missing = facts_dois - bib_dois
    assert not missing, f"DOIs in FACTS missing from bib: {sorted(missing)}"


# ------------------------------------------------------- placeholders

@pytest.mark.parametrize("surname", TITLED_IN_FACTS_71)
def test_title_from_facts_71_is_filled_in(surname):
    entries = by_surname(surname)
    assert entries, surname
    for e in entries:
        title = e["fields"].get("title", "")
        assert "to be verified" not in title, (
            f"{e['key']} still has placeholder title '{title}'; FACTS 7.1 gives the title")


def test_ye_author_initials_match_facts_71():
    """FACTS 7.1: Ye, J., Su, J., & Cao, Y."""
    e = by_surname("Ye", "2022")[0]
    assert "Su, J." in e["fields"]["author"], (
        f"{e['key']} author is '{e['fields']['author']}', FACTS 7.1 says Su, J.")


def test_walsh_author_list_is_full():
    e = by_surname("Walsh")[0]
    assert "others" not in e["fields"]["author"], (
        "Walsh author field is 'Walsh and others'; FACTS 7.1 gives the full author list")


def test_zhou_authors_have_initials():
    e = by_surname("Zhou")[0]
    assert "Zhou, H." in e["fields"]["author"], (
        f"Zhou author field '{e['fields']['author']}' lacks initials; FACTS 7.1 gives them")


def test_walsh_is_cognitive_science_2018_ppe_paper():
    """FACTS 7.1: the PPE paper, Cognitive Science 42(S3), 644-691."""
    e = by_surname("Walsh", "2018")[0]
    f = e["fields"]
    assert f.get("journal") == "Cognitive Science", f
    assert f.get("volume") == "42" and f.get("number") == "S3", f
    assert f.get("pages") == "644--691", f


@pytest.mark.parametrize("surname,title_stem", [
    ("Zou", "Benefits of spaced learning are predicted by re-encoding"),
    ("Yang", "Time-dependent consolidation mechanisms of durable memory"),
    ("Guttesen", "Does overnight memory consolidation support next-day learning"),
])
def test_unverified_draft_titles_filled_in(surname, title_stem):
    """FACTS 7.1 gives the draft titles for these; they must not be placeholders."""
    entries = [e for e in by_surname(surname) if e["fields"].get("year") == "2025"]
    assert entries, surname
    for e in entries:
        assert title_stem in e["fields"].get("title", ""), (
            f"{e['key']} title is '{e['fields'].get('title', '')}'")


def test_no_note_prints_verify_text():
    """BIB POLICY (FACTS): no note may print 'verify' or 'unverified' in the PDF."""
    for e in ENTRIES:
        note = e["fields"].get("note", "").lower()
        assert "verif" not in note, f"{e['key']} note prints: '{e['fields']['note']}'"


def test_evans_and_endres_use_article_number_not_pages():
    """BIB POLICY (FACTS): Evans and Endres use number = article number, no pages."""
    for surname, number in (("Evans", "7"), ("Endres", "5")):
        e = by_surname(surname, "20")[0]
        assert e["fields"].get("number") == number, (surname, e["fields"])
        assert "pages" not in e["fields"], (surname, e["fields"])
