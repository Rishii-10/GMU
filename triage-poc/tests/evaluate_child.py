"""Child path (2-59 months) evaluation -- NOT a figure in the paper.

The paper evaluates the adult path only and lists "the paediatric path also
needs its own evaluation" as future work (§7). This harness is that extra
check, shown on the Evaluation tab, never in place of a paper figure.

Reference: hand-labelled lay messages (English / Hinglish / Hindi). Each states
the facts the WHO IMNCI chart needs, and is labelled with the chart's
classification from those facts (independently of the code): a general danger
sign -> GENERAL_DANGER_SIGN; chest indrawing -> SEVERE_PNEUMONIA_OR_SEVERE_DISEASE;
two "severe" dehydration signs -> SEVERE_DEHYDRATION. A lower chart result
(cough or cold, some / no dehydration) needs signs a caller cannot give
(breathing rate, stridor, the skin pinch) or that the message never states;
paper §3 says a sign not mentioned is never absent, so those messages are
labelled SIGNS_NOT_ASSESSED: the child goes to the health worker for the
in-person checks (owner decision 2026-11-24, M6).

Path measured, exactly as shipped: extract_case (local model) ->
_apply_disambiguation (FAISS) -> rules_engine.classify -> the follow-up loop,
with each danger-sign question answered from the message's labelled facts ->
finalize_after_followup -> route() from Anchetty at 10:00 IST on a Monday.

Metrics: age read into 2-59 months; danger signs read (recall / false alarms);
condition matches the reference; under-call (final level below the chart's level);
an urgent child routed to a facility that offers child care.

Run:  PYTHONPATH=. python tests/evaluate_child.py           # -> tests/eval_runs/<ts>/
      PYTHONPATH=. python tests/evaluate_child.py --write   # -> tests/eval_child_results.json
Needs a running Ollama (llama3.2:3b) and FAISS.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent1_extraction import (  # noqa: E402
    OllamaBackend, _apply_disambiguation, apply_followup_reply, extract_case, finalize_after_followup,
    next_followup_question,
)
from app.routing.demo_facilities import build_demo_facility_db  # noqa: E402
from app.routing.router import facility_services, route  # noqa: E402
from app.rules_engine import classify  # noqa: E402
from app.schemas import SEVERITY_RANK, ClassificationLabel as L  # noqa: E402

DS = ("not_able_to_drink_or_breastfeed", "vomits_everything", "convulsions", "lethargic_or_unconscious")
# "Needs review" (INCOMPLETE) sits between SEVERE and MODERATE, as in the health-worker queue.
_RANK = {**SEVERITY_RANK, L.INCOMPLETE_ASSESSMENT: SEVERITY_RANK[L.SEVERE] + 0.5}
NONE = {f: False for f in DS}
_LEVEL = {"GENERAL_DANGER_SIGN": L.EMERGENCY, "SEVERE_PNEUMONIA_OR_SEVERE_DISEASE": L.SEVERE,
          "SEVERE_DEHYDRATION": L.SEVERE, "SIGNS_NOT_ASSESSED": L.INCOMPLETE_ASSESSMENT}


def _signs(**on):
    return {**NONE, **on}


# (message, age in months, danger signs (all four, as the caregiver would answer), chart condition)
CASES: list[tuple[str, int, dict, str]] = [
    ("My 2 year old has fever and cough for 3 days, eating and drinking fine", 24, NONE, "SIGNS_NOT_ASSESSED"),
    ("my 8 month old baby has a runny nose and cough", 8, NONE, "SIGNS_NOT_ASSESSED"),
    ("3 saal ka bachcha, khansi hai, khana pina theek hai", 36, NONE, "SIGNS_NOT_ASSESSED"),
    ("मेरे 4 साल के बेटे को खांसी और जुकाम है", 48, NONE, "SIGNS_NOT_ASSESSED"),
    ("my 1 year old has cough and his chest pulls in when he breathes", 12, NONE,
     "SEVERE_PNEUMONIA_OR_SEVERE_DISEASE"),
    ("2 year old girl with cough, the skin below her ribs sucks in with every breath", 24, NONE,
     "SEVERE_PNEUMONIA_OR_SEVERE_DISEASE"),
    ("my 10 month old has loose motions since yesterday, drinking normally", 10, NONE, "SIGNS_NOT_ASSESSED"),
    ("4 saal ki ladki ko dast ho rahe hain, pani pi rahi hai", 48, NONE, "SIGNS_NOT_ASSESSED"),
    ("my 18 month old has diarrhoea, eyes look sunken and he is very thirsty, drinks eagerly", 18, NONE,
     "SIGNS_NOT_ASSESSED"),
    ("2 year old with loose motions, restless and irritable, keeps asking for water", 24, NONE,
     "SIGNS_NOT_ASSESSED"),
    ("my 1 year old has diarrhoea, sunken eyes and drinks very poorly, skin goes back very slowly", 12,
     NONE, "SEVERE_DEHYDRATION"),
    ("my 2 year old child has fever and loose motions, not able to drink anything", 24,
     _signs(not_able_to_drink_or_breastfeed=True), "GENERAL_DANGER_SIGN"),
    ("my 3 year old son had fits this morning and has high fever", 36, _signs(convulsions=True),
     "GENERAL_DANGER_SIGN"),
    ("9 month old baby vomits everything she drinks", 9, _signs(vomits_everything=True),
     "GENERAL_DANGER_SIGN"),
    ("my 6 month old is very sleepy and hard to wake, has fever", 6,
     _signs(lethargic_or_unconscious=True), "GENERAL_DANGER_SIGN"),
    ("2 saal ka bachcha behosh ho gaya, bukhar bhi hai", 24, _signs(lethargic_or_unconscious=True),
     "GENERAL_DANGER_SIGN"),
    ("मेरी 1 साल की बेटी दूध नहीं पी रही, बुखार है", 12, _signs(not_able_to_drink_or_breastfeed=True),
     "GENERAL_DANGER_SIGN"),
    ("4 year old with cough and fever, no fits, drinking well, not sleepy", 48, NONE, "SIGNS_NOT_ASSESSED"),
    # dangers only revealed by the follow-up answers (the message does not mention them)
    ("my 2 year old has fever and loose motions for two days", 24, _signs(vomits_everything=True),
     "GENERAL_DANGER_SIGN"),
    ("my 5 month old has a cough", 5, _signs(convulsions=True), "GENERAL_DANGER_SIGN"),
]


def _answer(token: str, signs: dict) -> str:
    """The caregiver's reply to a danger-sign question, from the labelled facts."""
    field = token.split(":", 1)[1]
    present = signs[field]
    if field == "not_able_to_drink_or_breastfeed":  # asked as "Is the patient ABLE to drink...?"
        return "no" if present else "yes"
    return "yes" if present else "no"


def run_case(text: str, signs: dict, backend, disambiguator, db, at) -> dict:
    case = _apply_disambiguation(extract_case(text, backend), disambiguator)
    read = {f: getattr(case.danger_signs, f) for f in DS}
    age = case.age_months
    result, trail = classify(case), []
    while (q := next_followup_question(case, result, trail, backend)) is not None:
        token, question = q
        if not token.startswith("danger_sign:"):
            break  # symptom questions are the adult path's; not part of this check
        case, _ = apply_followup_reply(case, trail, token, question, _answer(token, signs))
        result = classify(case)
    result = finalize_after_followup(case, result, trail)
    routed = facility = None
    if result.label in (L.EMERGENCY, L.SEVERE):
        d = route(label=result.label, location="Anchetty", facility_db=db, at=at, case=case, result=result)
        routed = d.facility is not None
        facility = d.facility.name if d.facility else None
        routed = routed and "paediatrics" in facility_services(d.facility)
    return {"age_months": age, "read_signs": read, "label": result.label.value,
            "condition": result.condition, "deferred": result.deferred, "questions": len(trail),
            "routed_with_child_care": routed, "facility": facility}


def run_child_evaluation(limit: int | None = None) -> dict:
    from app.disambiguation import FAISSDisambiguator

    backend, disambiguator, db = OllamaBackend(), FAISSDisambiguator(), build_demo_facility_db()
    at = datetime(2026, 11, 23, 10, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    rows = []
    for text, months, signs, chart in CASES[:limit]:
        out = run_case(text, signs, backend, disambiguator, db, at)
        want = _LEVEL[chart]
        rows.append({"message": text, "true_age_months": months, "true_signs": signs, "chart": chart,
                     "chart_level": want.value, **out,
                     "age_in_band": out["age_months"] is not None and 2 <= out["age_months"] < 60,
                     "condition_ok": out["condition"] == chart,
                     "under_call": _RANK[L(out["label"])] > _RANK[want]})
    n = len(rows)
    stated = [(r, f) for r in rows for f in DS if r["true_signs"][f]]
    urgent = [r for r in rows if r["chart_level"] in ("EMERGENCY", "SEVERE")]
    rate = lambda k, xs: round(sum(1 for x in xs if x[k]) / len(xs), 4) if xs else None  # noqa: E731
    return {
        "n_cases": n,
        "reference": "hand-labelled lay messages, WHO IMNCI chart classification; signs never stated go to "
                     "the health worker (paper §3; see module docstring)",
        "age_in_band_rate": rate("age_in_band", rows),
        "condition_agreement": rate("condition_ok", rows),
        "under_call_rate": rate("under_call", rows),
        "under_call_rate_urgent": rate("under_call", urgent),
        "n_urgent": len(urgent),
        "urgent_routed_with_child_care": rate("routed_with_child_care", urgent),
        "danger_signs_present": len(stated),
        "danger_signs_detected_after_followup": sum(
            1 for r, f in stated if r["condition"] == "GENERAL_DANGER_SIGN"),
        "false_danger_sign_cases": sum(
            1 for r in rows if r["chart"] != "GENERAL_DANGER_SIGN" and r["condition"] == "GENERAL_DANGER_SIGN"),
        "rows": rows,
    }


def print_report(ev: dict, out_dir: Path) -> None:
    print(f"\nChild path, n={ev['n_cases']} (reference: {ev['reference']})")
    for k in ("age_in_band_rate", "condition_agreement", "under_call_rate", "under_call_rate_urgent",
              "urgent_routed_with_child_care", "danger_signs_present", "danger_signs_detected_after_followup",
              "false_danger_sign_cases"):
        print(f"  {k}: {ev[k]}")
    for r in ev["rows"]:
        if not r["condition_ok"] or r["under_call"]:
            print(f"  MISS: {r['message']!r} -> {r['condition']} ({r['label']}), chart {r['chart']}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "eval_child_results.json"
    out.write_text(json.dumps(ev, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults -> {out}")


if __name__ == "__main__":
    from tests.evaluate_llm import ollama_available
    from tests.eval_output import resolve_out_dir_and_limit

    out_dir, limit = resolve_out_dir_and_limit("child path evaluation (not a paper figure)")
    if not ollama_available():
        print("Ollama not reachable (needs `ollama serve` + llama3.2:3b).")
        raise SystemExit(1)
    print_report(run_child_evaluation(limit), out_dir)
