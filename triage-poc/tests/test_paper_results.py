"""The paper is the source of truth for its numbers. Every figure it prints
(tables and text) must be reproduced, at the paper's precision, by the tracked
evaluation run that produces it. If a harness is re-run with --write and a
number moves, this fails until the paper or the code is reconciled.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import paper_results as pr  # noqa: E402

SOURCES = pr.load_sources()
NUMERIC = [(w, label, c) for w, label, c in pr.all_cells() if c.source != "live"]


def test_every_source_run_is_tracked():
    missing = [pr.SOURCES[k] for k, v in SOURCES.items() if v is None]
    assert not missing, f"saved runs missing: {missing}"


@pytest.mark.parametrize("where,label,cell", NUMERIC, ids=[f"{w}: {l}" for w, l, _ in NUMERIC])
def test_paper_number_is_reproduced(where, label, cell):
    r = pr.compare(cell, SOURCES)
    assert r.status == pr.MATCH, f"{where} {label}: paper {r.paper}, code {r.observed}"


def test_format_like_rounds_half_up_like_the_paper():
    assert pr.format_like("96.3%", 0.9625) == "96.3%"
    assert pr.format_like("0.049", 0.0493) == "0.049"
    assert pr.format_like("251", 251) == "251"
    assert pr.format_like("1.9", 1.9277) == "1.9"


def test_surveillance_demo_matches_table_1():
    facts = pr.surveillance_demo_facts()
    assert facts["outbreak_alerts"] == "1 alert: Anchetty / Gastroenteritis"
    assert facts["flat_alerts"] == 0
    assert facts["alert_tools"] == ["query_cases", "check_facility_capacity",
                                    "notify_health_workers", "log_escalation"]


# --- beyond the paper (2026-11-25): intervals and a stronger baseline --------------
def test_wilson_interval_matches_the_textbook_values():
    lo, hi = pr.wilson_interval(24, 142)
    assert round(lo, 4) == 0.1163 and round(hi, 4) == 0.2392
    assert pr.wilson_interval(20, 20)[1] == 1.0
    assert pr.wilson_interval(0, 10)[0] == 0.0


def test_every_headline_interval_is_an_exact_count_and_contains_the_printed_figure():
    src = pr.load_sources()
    for prop in pr.INTERVALS:
        c = pr.count_and_interval(prop, src)
        assert c is not None, prop.label
        printed = float(prop.paper.rstrip("%")) / 100
        assert c["low"] <= printed <= c["high"], prop.label


def test_the_baseline_comparison_lists_the_stronger_model_only_when_run():
    src = pr.load_sources()
    assert pr.baseline_comparison_rows(src, None) == []
    fake = {"model": "llama3.1:8b", "triage_baseline": {
        "under_triage_rate_emergency_severe": 0.0704, "over_triage_rate_mild_moderate": 0.5, "invalid_response_rate": 0.0,
        "n_scored": 304, "emergency_severe_n": 142}}
    rows = pr.baseline_comparison_rows(src, fake)
    assert [r["Approach"].split(": ")[-1] for r in rows[:2]] == ["llama3.2:3b", "llama3.1:8b"]
    assert rows[1]["Urgent under-called"].startswith("7.0% (")
    assert rows[-1]["Approach"].startswith("Framework as shipped")


def test_public_message_summary_counts_and_rows():
    from tests.evaluate_public_messages import load_messages, summarize

    assert len(load_messages()) == 212  # every disease name maps onto the project's dataset
    rows = [{"disease": "Typhoid", "truth": "SEVERE", "label": "MODERATE", "in_set": True, "tokens": 2},
            {"disease": "Dengue", "truth": "SEVERE", "label": "INCOMPLETE_ASSESSMENT", "in_set": False, "tokens": 0},
            {"disease": "Allergy", "truth": "MILD", "label": "SEVERE", "in_set": False, "tokens": 1},
            {"disease": "GERD", "truth": "MODERATE", "label": None, "in_set": False, "tokens": 0}]
    ev = summarize(rows, failures=1)
    assert ev["under_call_rate_urgent"] == 1.0              # MODERATE and "need more information" both miss
    assert ev["under_call_rate_urgent_handover_ok"] == 0.5  # handed over is not a miss
    assert ev["over_call_rate_routine"] == 0.5              # the unread message is not an over-call
    assert len(pr.public_message_rows(ev)) == 7 and pr.public_message_rows(None) == []
