"""2026-11-27: second test set, final attempts and speed (after the freeze).

Checks that FACTS section 17 is a verbatim copy of the paper's srsb_after block and that the numbers written in
chapter 6 appear in it. Run:
    cd blackbook && /home/amal/fyp/Axiom/.venv/bin/python -m pytest -q tests/test_phase11_after.py
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FACTS = (ROOT / "docs" / "FACTS.md").read_text(encoding="utf-8")
SEC17 = FACTS[FACTS.index("## 17. After the freeze"):]
CH6 = (ROOT / "chapters" / "ch6_metrics.tex").read_text(encoding="utf-8")
PAPER_FACTS = Path("/home/amal/fyp/Axiom/paper/FACTS.md")


@pytest.mark.skipif(not PAPER_FACTS.is_file(), reason="paper checkout not present")
def test_section_17_is_verbatim_copy():
    paper = PAPER_FACTS.read_text(encoding="utf-8")
    block = paper.split("<!-- facts:srsb_after:start -->\n")[1].split("<!-- facts:srsb_after:end -->")[0]
    assert block.strip() in SEC17


@pytest.mark.parametrize("num", ["0.2962", "0.2802", "0.3083", "0.3324", "0.3013", "0.7921", "0.8214", "0.7724",
                                 "0.7876", "+0.0160", "-0.0121", "-0.0362", "-0.0052", "-0.0006", "-0.0013", "-0.0001",
                                 "0.3136", "0.7579", "0.2966", "-0.0009", "-0.0023", "+0.0004", "+0.0102", "107,073",
                                 "5,999,732", "478,743", "169.3", "162.3", "6.9", "12.4", "19.4", "186", "0.1",
                                 "+0.00008", "+0.00017", "1.9e-15"])
def test_number_in_facts(num):
    assert num in SEC17, num


def test_new_sections_present():
    for label in ["sec:results-exp6-test2", "tab:exp6-test2", "tab:exp6-speed", "sec:results-exp6-final-attempts"]:
        assert f"\\label{{{label}}}" in CH6, label


def test_chapter6_test2_table_values():
    tab = CH6[CH6.index("\\label{tab:exp6-test2}"):CH6.index("\\end{table}", CH6.index("\\label{tab:exp6-test2}"))]
    for v in ["0.2802", "0.2962", "0.3013", "0.3083", "0.3324", "+0.0160", "-0.0121", "-0.0362", "-0.0052"]:
        assert v in tab, v
