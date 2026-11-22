"""Checks the hand-written binhex.tex stand-in (\\nhex{4}{n}) that newtx needs.

Compiles a tiny document in tests/_work (deleted afterwards) and reads the
\\typeout lines from its log.
"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(__file__).resolve().parent / "_work"

VALUES = [0, 1, 9, 10, 15, 16, 255, 256, 4095, 4096, 8191, 8192,
          32767, 32768, 65535, 171, 43981, 61586]


@pytest.fixture(scope="module")
def hex_log():
    WORK.mkdir(exist_ok=True)
    calls = "".join(f"\\myshow{{{v}}}" for v in VALUES)
    tex = (
        "\\documentclass{article}\n"
        "\\makeatletter\n"
        f"\\input{{{ROOT / 'binhex'}}}\n"
        "\\makeatother\n"
        "\\begin{document}\n"
        "\\makeatletter\n"
        "\\newcommand\\myshow[1]{\\edef\\tmp{\\nhex{4}{#1}}\\typeout{HEX #1 = \\tmp}}\n"
        "\\makeatother\n"
        f"{calls}\n"
        "\\end{document}\n"
    )
    (WORK / "hextest.tex").write_text(tex, encoding="utf-8")
    try:
        res = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "hextest.tex"],
            cwd=WORK, capture_output=True, text=True, timeout=120)
        log = (WORK / "hextest.log").read_text(encoding="utf-8", errors="replace")
        yield res.returncode, log
    finally:
        shutil.rmtree(WORK, ignore_errors=True)


def test_compiles_without_error(hex_log):
    code, log = hex_log
    assert code == 0 and "! " not in log, log[-1500:]


@pytest.mark.parametrize("value", VALUES)
def test_hex_value_is_correct(hex_log, value):
    _, log = hex_log
    m = re.search(rf"HEX {value} = ([0-9A-F]+)", log)
    assert m, f"no output for {value}"
    assert m.group(1) == f"{value:04X}", f"{value} -> {m.group(1)}, expected {value:04X}"


def test_output_is_four_uppercase_digits(hex_log):
    _, log = hex_log
    outs = re.findall(r"HEX \d+ = (\S+)", log)
    assert len(outs) == len(VALUES)
    assert all(re.fullmatch(r"[0-9A-F]{4}", o) for o in outs)
