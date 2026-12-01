"""Messages written by people, from a public dataset -- NOT a figure in the paper.

The paper's messages are rendered from the benchmark's symptom lists (clean, or
with lay / code-mixed phrasing). This harness runs the shipped pipeline on
free-text symptom descriptions that people wrote themselves: the test split of
the public "symptom_to_diagnosis" dataset (gretelai, Hugging Face, Apache-2.0;
see data/PROVENANCE.md). 212 English messages, 22 diseases, all of which are in
this project's dataset.

What it is not: real caregiver messages. They are English only, written for a
dataset (not sent by a caregiver about a patient), and carry no age. That gap
remains open (it needs messages collected from caregivers, with consent).

Path measured, exactly as shipped, single pass: extract_case (local model) ->
_apply_disambiguation (FAISS) -> the age set to adult (the 22 diseases are
adult conditions and the messages state none) -> rules_engine.classify with the
production classifier. No follow-up: there is no patient record to answer the
questions from. Truth: the urgency level of the labelled disease in
data/disease_severity.csv (the paper's ground truth).

Metrics: under-call (final level less urgent than the truth; "need more
information" counts as a miss, as in evaluate_end_to_end), the same with
"need more information" counted as handed to a health worker, over-call of
routine cases, exact level, the true disease in the possible-condition set,
extraction failures (of which the model ran past its time limit twice), mean
symptoms recognised.

Run:  PYTHONPATH=. python tests/evaluate_public_messages.py           # -> tests/eval_runs/<ts>/
      PYTHONPATH=. python tests/evaluate_public_messages.py --write   # -> tests/eval_public_messages_results.json
Needs a running Ollama (llama3.2:3b) and FAISS.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent1_extraction import (  # noqa: E402
    BackendUnavailable, ExtractionValidationError, OllamaBackend, _apply_disambiguation, extract_case,
)
from app.disease_classifier import severity_for_disease  # noqa: E402
from app.disease_kb import DiseaseKB  # noqa: E402
from app.rules_engine import classify  # noqa: E402
from app.schemas import SEVERITY_RANK, ClassificationLabel as L  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data" / "symptom_to_diagnosis_test.jsonl"
# the dataset's disease names -> this project's (where the spelling differs)
_ALIAS = {"peptic ulcer disease": "Peptic ulcer diseae", "gastroesophageal reflux disease": "GERD"}
_URGENT = (L.EMERGENCY, L.SEVERE)
_MISS = 99  # rank of "need more information" when it counts as a miss


def load_messages(path: Path = DATA) -> list[tuple[str, str]]:
    """(message, project disease name) for every row."""
    names = {d.strip().lower(): d for d in DiseaseKB.load().diseases}
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            label = row["output_text"].strip().lower()
            out.append((row["input_text"], _ALIAS.get(label) or names[label]))
    return out


def run_public_messages(limit: int | None = None) -> dict:
    from app.disambiguation import FAISSDisambiguator

    backend, disambiguator, kb = OllamaBackend(), FAISSDisambiguator(), DiseaseKB.load()
    rows, failures, timeouts = [], 0, 0
    for text, disease in load_messages()[:limit]:
        truth = severity_for_disease(disease, kb)
        try:
            try:
                parsed = extract_case(text, backend)
            except BackendUnavailable:  # a slow first call (model loading) times out: retry once
                parsed = extract_case(text, backend)
            case = _apply_disambiguation(parsed, disambiguator)
        except (BackendUnavailable, ExtractionValidationError, ValueError, KeyError) as e:
            failures += 1  # a model that runs past its time limit twice is a failure too, as in the app
            timeouts += isinstance(e, BackendUnavailable)
            rows.append({"disease": disease, "truth": truth.value, "label": None, "in_set": False, "tokens": 0})
            continue
        case = case.model_copy(update={"age_group": "adult", "age_months": None})
        result = classify(case)
        rows.append({"disease": disease, "truth": truth.value, "label": result.label.value,
                     "condition": result.condition, "set_size": len(result.prediction_set),
                     "in_set": disease in result.prediction_set
                     or (not result.prediction_set and result.probable_disease == disease),
                     "tokens": len(case.symptom_tokens or [])})
    return summarize(rows, failures, timeouts)


def summarize(rows: list[dict], failures: int, timeouts: int = 0) -> dict:
    def rank(label, strict=True):
        if label is None:
            return _MISS
        lab = L(label)
        if lab == L.INCOMPLETE_ASSESSMENT:
            return _MISS if strict else -1  # handed to a health worker: never counted as under-called
        return SEVERITY_RANK[lab]

    urgent = [r for r in rows if L(r["truth"]) in _URGENT]
    routine = [r for r in rows if L(r["truth"]) not in _URGENT]
    rate = lambda k, xs: round(k / len(xs), 4) if xs else None  # noqa: E731
    return {
        "n": len(rows),
        "source": "gretelai/symptom_to_diagnosis test split (Hugging Face, Apache-2.0)",
        "note": "messages written by people for a public dataset, English, no age; NOT caregiver "
                "messages; single pass, no follow-up; not a figure in the paper",
        "extraction_failures": failures,
        "extraction_timeouts": timeouts,
        "n_urgent": len(urgent),
        "n_routine": len(routine),
        "under_call_rate_urgent": rate(sum(rank(r["label"]) > SEVERITY_RANK[L(r["truth"])] for r in urgent), urgent),
        "under_call_rate_urgent_handover_ok": rate(
            sum(rank(r["label"], strict=False) > SEVERITY_RANK[L(r["truth"])] for r in urgent), urgent),
        "need_more_information_rate": rate(sum(r["label"] == L.INCOMPLETE_ASSESSMENT.value for r in rows), rows),
        "over_call_rate_routine": rate(
            sum(r["label"] not in (None, L.INCOMPLETE_ASSESSMENT.value)
                and SEVERITY_RANK[L(r["label"])] < SEVERITY_RANK[L(r["truth"])] for r in routine), routine),
        "exact_level_rate": rate(sum(r["label"] == r["truth"] for r in rows), rows),
        "true_disease_in_set_rate": rate(sum(r["in_set"] for r in rows), rows),
        "mean_symptoms_recognised": round(sum(r["tokens"] for r in rows) / len(rows), 2) if rows else None,
        "rows": rows,
    }


def print_report(ev: dict, out_dir: Path) -> None:
    print(f"\nPublic messages, n={ev['n']} ({ev['source']})")
    for k, v in ev.items():
        if k not in ("rows", "source", "note"):
            print(f"  {k}: {v}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "eval_public_messages_results.json"
    out.write_text(json.dumps(ev, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults -> {out}")


if __name__ == "__main__":
    from tests.eval_output import resolve_out_dir_and_limit
    from tests.evaluate_llm import ollama_available

    out_dir, limit = resolve_out_dir_and_limit("public free-text messages (not a paper figure)")
    if not ollama_available():
        print("Ollama not reachable (needs `ollama serve` + llama3.2:3b).")
        raise SystemExit(1)
    print_report(run_public_messages(limit), out_dir)
