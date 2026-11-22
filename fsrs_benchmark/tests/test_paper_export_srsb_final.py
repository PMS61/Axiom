"""Tests for the srsb_test and srsb_gap FACTS sections and their CSVs (paper_export.py, Phase 5 task 5.1).

The value tests read the real result files under results/ and skip when they are not present. The
idempotence and missing-file tests use temporary folders.
"""
import json
import re
from pathlib import Path

import pytest

from fsrs_benchmark import paper_export as pe

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
needs_results = pytest.mark.skipif(not (RESULTS / pe.SRSB_FINAL_DIR).exists(),
                                   reason="srs-benchmark final result files not present")

# Expected 4-decimal values, copied from docs/SRSB_FINAL_BRIEF.md (the edge values follow FACTS.md).
TEST_TABLE = {
    "Benchmark-tuned GBDT + online layer (ours)": ("0.2999", "0.3049", "0.7946", "0.8013"),
    "Benchmark-tuned GBDT alone (ours)": ("0.3051", "0.3088", "0.7900", "0.7996"),
    "RWKV-Instant": ("0.2828", "0.2860", "0.8265", "0.8319"),
    "RWKV-Curve": ("0.3143", "0.3302", "0.7712", "0.7665"),
    "FSRS-6": ("0.3383", "0.3580", "", ""),
}
GAP_TABLE = [
    # model, LL 100 users, minus base diff, lo, hi, users better, LL 87 users, RWKV minus ours diff, lo, hi
    ("Base (the 78 features of model A)", "0.3119", "", "", "", "", "0.2504", "-0.0169", "-0.0219", "-0.0125"),
    ("+ top-200 keyed statistics", "0.3064", "-0.0056", "-0.0083", "-0.0038", "89",
     "0.2437", "-0.0102", "-0.0129", "-0.0081"),
    ("+ sibling and clock statistics (410 columns)", "0.3045", "-0.0074", "-0.0102", "-0.0054", "93",
     "0.2420", "-0.0086", "-0.0108", "-0.0067"),
    ("+ online layer", "0.3035", "-0.0084", "-0.0113", "-0.0063", "94",
     "0.2410", "-0.0075", "-0.0091", "-0.0061"),
]
ABLATION = {
    "ids": ("+0.0150", "+0.0088", "+0.0248", "0"),
    "secs": ("+0.0084", "+0.0044", "+0.0133", "1"),
    "state": ("+0.0056", "+0.0024", "+0.0100", "5"),
    "days": ("+0.0040", "+0.0018", "+0.0070", "3"),
    "grades4to2": ("+0.0038", "+0.0013", "+0.0073", "6"),
    # file diff is 0.00375: half-up gives +0.0038 (the brief text says 0.0037; FACTS wins, see the report)
    "duration": ("+0.0038", "+0.0018", "+0.0064", "2"),
    "workload": ("+0.0008", "+0.0004", "+0.0013", "4"),
    "dow": ("+0.0000", "+0.0000", "+0.0000", "18"),
}


def _bullets(lines):
    return [line for line in lines if line.startswith("- ")]


def _close(text, value, tol=0.00005 + 1e-9):
    return abs(float(text) - float(value)) <= tol


# ---- values equal the result files ----

@needs_results
def test_srsb_test_table_matches_brief_and_json():
    _, rows = pe.srsb_test_data(RESULTS)
    by_model = {r["model"]: r for r in rows}
    assert set(by_model) == set(TEST_TABLE)
    for model, (ll_w, ll_u, auc_w, auc_u) in TEST_TABLE.items():
        r = by_model[model]
        assert (r["LogLoss_weighted"], r["LogLoss_unweighted"], r["AUC_weighted"], r["AUC_unweighted"]) == \
            (ll_w, ll_u, auc_w, auc_u), model
    cmp_ = json.loads((RESULTS / pe.SRSB_FINAL_DIR / "online_test1000.jsonl.comparison.json").read_text())
    for key, label in pe.SRSB_TEST_LABELS.items():
        assert _close(by_model[label]["LogLoss_weighted"], cmp_["table"][key]["weighted"])
        assert _close(by_model[label]["LogLoss_unweighted"], cmp_["table"][key]["unweighted"])


@needs_results
def test_srsb_test_facts_counts_and_paired_diffs():
    lines, _ = pe.srsb_test_data(RESULTS)
    text = "\n".join(lines)
    assert "Trees: 1047 (" in text                  # Tree= lines in gbdt_test1000.jsonl.model.txt
    assert "Train users: 300 ids (2001-2300), of which 270 fit and 30 holdout" in text
    assert "Fit rows: 10,387,133" in text
    assert "Test users: 1000 ids (1-1000)" in text
    assert "Test reviews: 32,668,830" in text
    assert "learning rate 0.0030" in text and "variant B" in text
    assert "diff -0.0052, 99% CI [-0.0067, -0.0042], CI excludes 0" in text
    assert "diff +0.0171, 99% CI [+0.0154, +0.0191], CI excludes 0" in text
    assert "diff -0.0143, 99% CI [-0.0195, -0.0101], CI excludes 0" in text
    assert "diff -0.0384, 99% CI [-0.0442, -0.0333], CI excludes 0" in text


@needs_results
def test_srsb_gap_table_matches_brief():
    _, rows, _, closed = pe.srsb_gap_data(RESULTS)
    assert len(rows) == len(GAP_TABLE) + 1          # + the RWKV-Instant 87-user row
    assert rows[-1]["model"] == "RWKV-Instant" and rows[-1]["LogLoss_weighted_87users"] == "0.2334"
    keys = ["model", "LogLoss_weighted_100users", "minus_base_diff", "minus_base_lo", "minus_base_hi",
            "users_better_than_base", "LogLoss_weighted_87users", "rwkv_minus_ours_diff",
            "rwkv_minus_ours_lo", "rwkv_minus_ours_hi"]
    for row, expected in zip(rows, GAP_TABLE):
        got = tuple(str(row[k]) if row[k] != "" else "" for k in keys)
        assert got == expected
    assert abs(closed - (1 - 0.00754 / 0.01694)) < 1e-4          # 55% of the 87-user gap closed
    assert f"{closed:.0%}" == "55%"


@needs_results
def test_srsb_ablation_values_and_base():
    _, _, abl, _ = pe.srsb_gap_data(RESULTS)
    by = {r["ablation"]: r for r in abl}
    assert set(by) == set(ABLATION)
    for key, (diff, lo, hi, better) in ABLATION.items():
        r = by[key]
        assert (r["diff"], r["lo"], r["hi"], str(r["ablated_better_users"])) == (diff, lo, hi, better), key
        assert r["normal_LogLoss_weighted"] == "0.2189" and r["users"] == 34


@needs_results
def test_gap_smaller_facts_match_brief():
    lines, _, _, _ = pe.srsb_gap_data(RESULTS)
    text = "\n".join(lines)
    assert "minus top-200 -0.0019, 99% CI [-0.0028, -0.0009], better for 80 of 100 users" in text
    assert "All 1,238 columns at once" in text and "keyed statistics add -0.0010, 99% CI [-0.0015, -0.0006]" in text
    assert "(15 leaves, 300 trees, top-50 columns): weighted log loss 0.3102 against its own base 0.3145, " \
           "diff -0.0043, 99% CI [-0.0073, -0.0018]; with the online layer 0.3086" in text


@needs_results
def test_every_new_bullet_ends_with_a_source():
    for lines in (pe.srsb_test_data(RESULTS)[0], pe.srsb_gap_data(RESULTS)[0]):
        bullets = _bullets(lines)
        assert bullets
        for line in bullets:
            assert line.endswith(")") and "(source: " in line, line


# ---- export: files, markers, idempotence, other sections unchanged ----

def _facts_with_other_section(tmp_path):
    facts = tmp_path / "paper" / "FACTS.md"
    facts.parent.mkdir(parents=True)
    facts.write_text(pe.FACTS_HEADER + "\n## Other section\n\n- Untouched line (source: somewhere)\n")
    return facts


def _strip_blocks(text):
    for name in ("srsb_test", "srsb_gap"):
        start, end = pe._markers(name)
        if start in text:
            text = text.split(start, 1)[0] + text.split(end, 1)[1].lstrip("\n")
    return text


@needs_results
def test_export_writes_csvs_and_markers_idempotently(tmp_path):
    facts = _facts_with_other_section(tmp_path)
    before = facts.read_text()
    out = tmp_path / "paper" / "data"
    pe.export_srsb_final(RESULTS, out)
    first = facts.read_text()
    assert first.count("<!-- facts:srsb_test:start -->") == 1
    assert first.count("<!-- facts:srsb_test:end -->") == 1
    assert first.count("<!-- facts:srsb_gap:start -->") == 1
    assert first.count("<!-- facts:srsb_gap:end -->") == 1
    assert _strip_blocks(first).rstrip() == before.rstrip()    # the other section is unchanged
    pe.export_srsb_final(RESULTS, out)                         # re-run: same file, same CSVs
    assert facts.read_text() == first
    assert (out / "srsb_test.csv").read_text().splitlines()[0] == \
        "model,LogLoss_weighted,LogLoss_unweighted,AUC_weighted,AUC_unweighted"
    assert len((out / "srsb_test.csv").read_text().splitlines()) == 1 + len(TEST_TABLE)
    assert len((out / "srsb_gap.csv").read_text().splitlines()) == 1 + len(GAP_TABLE) + 1
    assert len((out / "srsb_ablation.csv").read_text().splitlines()) == 1 + len(ABLATION)


@needs_results
def test_cli_flag_runs_export(tmp_path):
    facts = _facts_with_other_section(tmp_path)
    rc = pe.main(["--srsb_final", "--results", str(RESULTS), "--out", str(tmp_path / "paper" / "data")])
    assert rc == 0
    assert "<!-- facts:srsb_gap:start -->" in facts.read_text()


def test_missing_input_raises_clear_error(tmp_path):
    empty = tmp_path / "results"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="srs-benchmark final input missing"):
        pe.srsb_test_data(empty)
    with pytest.raises(FileNotFoundError, match="ablations.json"):
        pe.srsb_gap_data(empty)
    out = tmp_path / "paper" / "data"
    with pytest.raises(FileNotFoundError):
        pe.export_srsb_final(empty, out)
    assert not (out / "srsb_test.csv").exists()


def test_marker_block_is_replaced_not_duplicated(tmp_path):
    facts = _facts_with_other_section(tmp_path)
    pe.update_facts(facts, "srsb_test", ["- first (source: a)"])
    pe.update_facts(facts, "srsb_test", ["- second (source: b)"])
    text = facts.read_text()
    assert text.count("<!-- facts:srsb_test:start -->") == 1
    assert "- first" not in text and "- second (source: b)" in text
    assert re.search(r"Untouched line \(source: somewhere\)", text)


@needs_results
def test_candidate_counts_come_from_the_summaries():
    lines, _, _, _ = pe.srsb_gap_data(RESULTS)
    text = "\n".join(lines)
    gen = json.loads((RESULTS / pe.SRSB_FX_MEGA3M).read_text())["n_mega"]
    allc = json.loads((RESULTS / pe.SRSB_FX_FINAL).read_text())["n_mega"]
    assert (gen, allc - gen) == (1036, 210)
    assert f"singles, pairs, triples): {gen:,} (source: results/{pe.SRSB_FX_MEGA3M})" in text
    assert f"clock): {allc - gen:,} (source:" in text
    # 13 = 100 validation users minus the 87 in the RWKV-Instant comparison
    assert "Validation users outside the RWKV-Instant comparison: 13 of 100 " in text


def test_malformed_ablation_json_raises(tmp_path):
    (tmp_path / "srsb_rwkv").mkdir()
    (tmp_path / "srsb_rwkv" / "ablations.json").write_text('{"ids": {')
    with pytest.raises(ValueError, match="srs-benchmark final input malformed: .*ablations.json"):
        pe.srsb_gap_data(tmp_path)
    assert not (tmp_path / "paper" / "FACTS.md").exists()


@needs_results
def test_missing_ablation_key_raises_key_error(tmp_path):
    results = tmp_path / "results"
    (results / "srsb_rwkv").mkdir(parents=True)
    (results / "srsb_fx").symlink_to(RESULTS / "srsb_fx", target_is_directory=True)  # other inputs unchanged
    abl = json.loads((RESULTS / pe.SRSB_RWKV_ABLATIONS).read_text())
    del abl["dow"]
    (results / "srsb_rwkv" / "ablations.json").write_text(json.dumps(abl))
    with pytest.raises(KeyError, match=r"ablations\.json.*missing key 'dow'"):
        pe.srsb_gap_data(results)
