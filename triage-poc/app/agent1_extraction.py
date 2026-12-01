"""
Agent 1 -- Field Extraction & Triage Agent.

Pluggable LLM backend + one callable pipeline function that goes:
    raw SMS/IVR text  ->  LLM backend  ->  schemas.ExtractedCase (validated)
    ->  rules_engine.classify()  ->  schemas.ClassificationResult

Backend selection here is manual (pass a backend instance in); the
Degradation Controller (Step 4 / Milestone 6.5) is what will make this
choice automatically per connectivity tier. Building three backends now
(Ollama, Groq, Regex) is not scope creep -- Section 5.2 of the Implementation
Plan assigns exactly these three to the WiFi/2G, and SMS/USSD tiers, so the
Degradation Controller has real things to select between when it's built.

FAISS-based disambiguation (Milestone 3 in the plan's own build order) IS
wired in, via extract_case_with_followup()'s optional `disambiguator`
param (see app/disambiguation.py and _apply_disambiguation() below). It
sets `symptom`/`disambiguation_confidence`, and can additionally backfill
case.cough.present/case.diarrhea.present via apply_disambiguation_fallback()
-- but only for a field a backend never assessed at all; see that
function's docstring for the exact rule. `disambiguation_confidence` stays
None whenever no disambiguator is passed (the default is a StubDisambiguator
no-op) or the backend never populated `symptom` in the first place.
"""
from __future__ import annotations

import json
import logging
import os
import re
from abc import ABC, abstractmethod
from typing import Callable, Optional

import requests

from app.schemas import (
    AgeGroup,
    ClassificationLabel,
    ClassificationResult,
    CoughDifficultBreathing,
    DiarrheaAssessment,
    ExtractedCase,
    Severity,
)
from app.rules_engine import classify as rules_classify
from app.disambiguation import DANGER_SIGN_PHRASES, DisambiguationResult, Disambiguator, StubDisambiguator
from app.case_store import CaseStore
from app import followup_policy
from app import negation
from app import followup_question_selector as fqs

log = logging.getLogger("triage.agent1")

EXTRACTION_SYSTEM_PROMPT = """You are a medical field-extraction assistant for a rural SMS/IVR triage \
system. Extract ONLY the fields below from the patient/caregiver message. Support Hindi, Tamil, \
English, and mixed lay terms. Do not diagnose. Do not invent values -- if a field is genuinely not \
present in the message, set it to null (for booleans, null means "not stated", NOT false). Return \
strict JSON only, matching exactly this shape:

{
  "symptoms": [string, ...],
  "denied_symptoms": [string, ...],
  "duration": string or null,
  "severity": "mild" | "moderate" | "severe" | "unknown",
  "age_group": "infant" | "child" | "adult" | "elderly" | null,
  "age_months": integer or null,
  "location": string or null,
  "notes": string or null,
  "danger_signs": {
    "not_able_to_drink_or_breastfeed": true | false | null,
    "vomits_everything": true | false | null,
    "convulsions": true | false | null,
    "lethargic_or_unconscious": true | false | null
  },
  "cough": {"present": true | false | null, "duration_days": integer or null},
  "diarrhea": {
    "present": true | false | null,
    "duration_days": integer or null,
    "blood_in_stool": true | false | null,
    "restless_or_irritable": true | false | null,
    "sunken_eyes": true | false | null,
    "drinks_eagerly_thirsty": true | false | null,
    "drinks_poorly_or_not_able": true | false | null
  }
}

SYMPTOMS -- "symptoms" is a JSON array. List EVERY distinct symptom the message mentions as its own \
separate string item, in the caller's own words (lightly normalized to a short phrase). Do NOT merge \
several symptoms into one item, and do NOT drop any symptom. Keep each item to a single symptom. \
Preserve the caller's language/script (do not translate).

KEEP INTENSITY WORDS INSIDE THE SYMPTOM. If the caller qualifies a symptom ("mild fever", "high \
fever", "severe chest pain"), that qualifier is PART OF the symptom item -- keep it there. The \
separate "severity" field describes the overall case and must NEVER be used to strip a word out of \
the symptom: "mild fever" is ["mild fever"], never ["fever"].

A MESSAGE CAN BE ONE WORD. If the whole message is just a symptom name, that is still a symptom -- \
copy it through. But return [] whenever the message names no symptom, however short it is. Report \
ONLY symptoms that are actually written in THIS message: never copy a symptom from the examples \
below, and never guess one because the message is unclear. Greetings, thanks, questions and \
personal details contain no symptoms.
Examples:
  - "I am 45, chest pain, sweating, breathless and vomiting" -> "symptoms": ["chest pain", "sweating", "breathlessness", "vomiting"]
  - "pet dard aur ulti ho rahi hai" -> "symptoms": ["pet dard", "ulti"]
  - "50 yo with cough and high fever" -> "symptoms": ["cough", "high fever"]
  - "mild fever" -> "symptoms": ["mild fever"]   (NOT ["fever"] -- keep the qualifier)
  - "cough" -> "symptoms": ["cough"]
  - "baby not feeding well" -> "symptoms": ["not feeding well"]
  - "my son is 3 years old" -> "symptoms": []
  - "thank you" -> "symptoms": []
  - "hello doctor, are you there?" -> "symptoms": []

DENIED SYMPTOMS -- "denied_symptoms" lists every symptom the caller says the patient does NOT have \
("no cough", "not breathless", "ulti nahi hai"), without the negation word. A denied symptom must \
NEVER appear in "symptoms". Something the patient cannot do ("not able to drink", "can't breathe", \
"not eating", "no appetite") is a symptom, not a denial. Return [] when nothing is denied. Report \
ONLY denials actually written in THIS message -- never copy one from the examples below.
Examples:
  - "fever but no cough" -> "symptoms": ["fever"], "denied_symptoms": ["cough"]
  - "chest pain, not breathless, no sweating" -> "symptoms": ["chest pain"], "denied_symptoms": ["breathless", "sweating"]
  - "sir dard hai, ulti nahi hai" -> "symptoms": ["sir dard"], "denied_symptoms": ["ulti"]
  - "child not able to drink" -> "symptoms": ["not able to drink"], "denied_symptoms": []

Only set a danger_signs/cough/diarrhea field to true or false if the message actually states or \
clearly implies it; otherwise leave it null. Exam-only signs (breathing rate count, chest indrawing, \
skin pinch) are never askable from a text message -- do not attempt to fill those; they are not in \
this schema for that reason.

AGE NORMALIZATION -- age_months must always be a whole number of MONTHS. Watch the unit; never \
copy the bare number when the unit is not months:
  - "<N> years old" / "<N> saal"        -> N * 12   (e.g. "2 years" -> 24, "5 years" -> 60, "70 years" -> 840)
  - "<N> months old" / "<N> mahine"     -> N        (e.g. "6 months" -> 6)
  - "<N> weeks old" / "<N> hafte"       -> about N / 4, rounded down (e.g. "6 weeks" -> 1, "3 weeks" -> 0)
  - "<N> days old" / "<N> din"          -> about N / 30, rounded down (e.g. "10 days" -> 0)
  - "newborn" / "just born" / "abhi paida hua" / "a few days old"  -> 0
  - "one and a half years" / "1.5 years" -> 18   (convert the fraction too)
If the message gives a phrase like "turned 5 last month" or "5th birthday", that means 5 YEARS -> 60, \
not 5 months -- read the whole phrase, not just the nearest number to a unit word. \
If age is given only vaguely with no number ("a baby", "a toddler", "an old man", "elderly"), leave \
age_months null and set age_group instead. If age is not mentioned at all, set BOTH age_months and \
age_group to null."""


class BackendUnavailable(RuntimeError):
    """Raised when a backend cannot serve this request at all (missing
    credentials, connection refused, non-2xx after retries). The
    Degradation Controller (Step 4) catches this to fall back a tier."""


class LLMBackend(ABC):
    name: str = "abstract"

    # Whether this backend can meaningfully hold up its end of a follow-up
    # round-trip (send a question, get a reply, re-extract). False by
    # default -- a backend has to opt in. RegexBackend deliberately does
    # not override this: a keyword matcher can't ask or interpret a
    # clarifying question, so pretending it can would be dishonest. See
    # extract_case_with_followup().
    supports_followup: bool = False

    @abstractmethod
    def extract(self, patient_text: str, context: Optional[list[str]] = None) -> dict:
        """Return the raw parsed JSON dict described in EXTRACTION_SYSTEM_PROMPT."""

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        """Freeform text generation (arbitrary system + user prompt -> raw
        text back), for pipeline points that need prose rather than
        extract()'s structured-JSON contract -- currently
        app.routing.report's doctor-facing report generation, Agent 3's
        only LLM use.

        Default here raises BackendUnavailable -- same explicit-opt-in
        pattern as `supports_followup` above: a backend has to override
        this to claim it can generate freeform text. RegexBackend
        deliberately does not override it (a keyword matcher cannot
        generate prose), so calling generate_text() on it correctly raises
        rather than silently returning something meaningless. Callers
        (e.g. generate_doctor_report()) catch BackendUnavailable and
        degrade to a non-LLM fallback rather than needing to know in
        advance which concrete backend type they were given -- this is
        the single polymorphic call site every backend goes through, with
        no isinstance-based dispatch anywhere in the caller.
        """
        raise BackendUnavailable(f"{self.name} does not support generate_text()")


def _extract_json_object(text: str) -> dict:
    """LLMs sometimes wrap JSON in prose or code fences even when asked not
    to. Pull out the first balanced {...} block and parse that."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError(f"expected a JSON object, got {type(obj).__name__}")
    return obj


def _response_json(resp, who: str) -> dict:
    """The HTTP body as a JSON object. A body that is not JSON, or not an
    object, means the service cannot serve this request: BackendUnavailable,
    so every caller's existing fallback applies instead of a crash."""
    try:
        body = resp.json()
    except ValueError as e:
        raise BackendUnavailable(f"{who} returned a response body that is not JSON") from e
    if not isinstance(body, dict):
        raise BackendUnavailable(f"{who} returned an unexpected response ({type(body).__name__})")
    return body


def _ollama_response_text(resp) -> str:
    text = _response_json(resp, "Ollama").get("response")
    if not isinstance(text, str):
        raise BackendUnavailable("Ollama response has no text in its 'response' field")
    return text


def _groq_response_text(resp) -> str:
    try:
        text = _response_json(resp, "Groq")["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise BackendUnavailable("Groq response is missing choices[0].message.content") from e
    if not isinstance(text, str):
        raise BackendUnavailable("Groq response content is not text")
    return text


class OllamaBackend(LLMBackend):
    """Local Llama 3.2 3B via Ollama's HTTP API. This is the 2G/offline
    fallback per Section 5.2 -- no external network dependency once the
    model is pulled locally."""

    name = "ollama_llama3.2:3b"
    supports_followup = True

    def __init__(self, model: str = "llama3.2:3b", host: str = "http://localhost:11434", timeout: int = 30):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def extract(self, patient_text: str, context: Optional[list[str]] = None) -> dict:
        context = context or []
        user_msg = patient_text
        if context:
            user_msg = "PRIOR TURNS:\n" + "\n".join(context) + f"\n\nLATEST MESSAGE:\n{patient_text}"
        try:
            resp = requests.post(
                f"{self.host}/api/generate",
                json={
                    "model": self.model,
                    "system": EXTRACTION_SYSTEM_PROMPT,
                    "prompt": user_msg,
                    "format": "json",
                    "stream": False,
                    "options": {"temperature": 0.0},
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except requests.RequestException as e:
            raise BackendUnavailable(f"Ollama unreachable at {self.host}: {e}") from e

        raw = _ollama_response_text(resp)
        try:
            return _extract_json_object(raw)
        except (json.JSONDecodeError, ValueError) as e:
            raise BackendUnavailable(f"Ollama returned non-JSON output: {raw[:300]!r}") from e

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        try:
            resp = requests.post(
                f"{self.host}/api/generate",
                json={
                    "model": self.model,
                    "system": system_prompt,
                    "prompt": user_prompt,
                    "stream": False,
                    "options": {"temperature": 0.2},
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except requests.RequestException as e:
            raise BackendUnavailable(f"Ollama unreachable at {self.host}: {e}") from e
        text = _ollama_response_text(resp).strip()
        if not text:
            raise BackendUnavailable("Ollama returned an empty response")
        return text


class GroqBackend(LLMBackend):
    """Cloud primary backend (WiFi/2G tiers per Section 5.2). Requires
    GROQ_API_KEY. Not exercised by the Step 1 integration test in this repo
    -- no API key is configured in this environment -- but the interface is
    real and ready for the Degradation Controller to call."""

    name = "groq"
    supports_followup = True

    def __init__(self, model: str = "llama-3.1-8b-instant", timeout: int = 15):
        self.model = model
        self.timeout = timeout
        self.api_key = os.environ.get("GROQ_API_KEY")

    def extract(self, patient_text: str, context: Optional[list[str]] = None) -> dict:
        if not self.api_key:
            raise BackendUnavailable("GROQ_API_KEY not set")
        context = context or []
        user_msg = patient_text
        if context:
            user_msg = "PRIOR TURNS:\n" + "\n".join(context) + f"\n\nLATEST MESSAGE:\n{patient_text}"
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except requests.RequestException as e:
            raise BackendUnavailable(f"Groq API call failed: {e}") from e

        raw = _groq_response_text(resp)
        try:
            return _extract_json_object(raw)
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            raise BackendUnavailable(f"Groq returned non-JSON output: {raw[:300]!r}") from e

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        if not self.api_key:
            raise BackendUnavailable("GROQ_API_KEY not set")
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.2,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except requests.RequestException as e:
            raise BackendUnavailable(f"Groq API call failed: {e}") from e
        text = _groq_response_text(resp).strip()
        if not text:
            raise BackendUnavailable("Groq returned an empty response")
        return text


# Minimal bilingual keyword table for the SMS/USSD (Tier 4) fallback. This is
# a deliberately small starting point, not a claim of NLP coverage -- see
# module docstring. Extend as Milestone 6.5 benchmark data reveals gaps.
_KEYWORDS = {
    "symptom": [
        (re.compile(r"बुखार|fever"), "fever"),
        (re.compile(r"खांसी|खाँसी|cough"), "cough"),
        (re.compile(r"दस्त|diarrhea|diarrhoea|loose motion"), "diarrhea"),
        (re.compile(r"साँस|sans|breath"), "difficulty breathing"),
    ],
    "danger_true": [
        (re.compile(r"पी नहीं|not drinking|can'?t drink|unable to drink"), "not_able_to_drink_or_breastfeed"),
        (re.compile(r"बेहोश|unconscious|unresponsive"), "lethargic_or_unconscious"),
        (re.compile(r"दौरा|convuls|fit\b|seizure"), "convulsions"),
        (re.compile(r"vomit.*everything|उल्टी.*सब"), "vomits_everything"),
    ],
}


class RegexBackend(LLMBackend):
    """No-LLM deterministic keyword extractor. This is the SMS/USSD tier
    (Tier 4) backend per Section 5.2 -- 'Regex/keyword extraction, no LLM
    call'. Only ever produces true (never false) for danger signs it
    matches a keyword for; everything else stays null/not-assessed, which
    is the honest, safe behavior for a method this coarse."""

    name = "regex_keyword"

    def extract(self, patient_text: str, context: Optional[list[str]] = None) -> dict:
        text = patient_text.lower()
        symptom = None
        for pattern, label in _KEYWORDS["symptom"]:
            if pattern.search(text):
                symptom = label
                break

        danger_signs = {
            "not_able_to_drink_or_breastfeed": None,
            "vomits_everything": None,
            "convulsions": None,
            "lethargic_or_unconscious": None,
        }
        for pattern, field in _KEYWORDS["danger_true"]:
            if pattern.search(text):
                danger_signs[field] = True

        return {
            "symptom": symptom,
            "duration": None,
            "severity": "unknown",
            # No age keywords in this backend -- leave age genuinely unset
            # (None), same honest-absence handling as age_months just below.
            # Coercing to a literal "unknown" here was a hardcoded default:
            # it made "this coarse backend never looks at age" indistinguishable
            # from "age was assessed and is unknown". rules_engine.classify()
            # now routes a None age to AGE_UNKNOWN_CANNOT_ROUTE.
            "age_group": None,
            "age_months": None,
            "location": None,
            "notes": patient_text,
            "danger_signs": danger_signs,
            "cough": {"present": symptom == "cough" or None, "duration_days": None} if symptom == "cough" else None,
            "diarrhea": {"present": True, "duration_days": None, "blood_in_stool": None,
                         "restless_or_irritable": None, "sunken_eyes": None,
                         "drinks_eagerly_thirsty": None, "drinks_poorly_or_not_able": None}
            if symptom == "diarrhea" else None,
        }


def _sanitize_enum_fields(parsed: dict) -> dict:
    """Small local models occasionally emit a near-miss enum value (stray
    characters, wrong case, a translated word) instead of one of the exact
    literals the prompt specifies. Sanitization's only job is "don't let
    garbage through as if it were data" -- not to guess what the model
    meant.

      - severity: an unrecognized string OR an explicit null -> "unknown".
        "unknown" IS a first-class, honest value on the severity scale (there
        is no "severity not assessed" state distinct from it), so this is a
        safe floor, not an invented value. The explicit-null case matters in
        practice: it was the sole cause of every observed extraction failure
        (D-SEV, see the inline note below).
      - age_group: an unrecognized string -> None ("not stated"). Unlike
        severity, age_group now has a real absent state (Optional, default
        None), and None/UNKNOWN are NOT the same: None = "we don't have a
        usable age", UNKNOWN = "a caller explicitly set it to unknown".
        Coercing junk to the literal "unknown" would manufacture the
        second from the first. An unrecognized value carries no usable age
        information, so it becomes None and rules_engine.classify() routes
        it to AGE_UNKNOWN_CANNOT_ROUTE rather than assuming a pediatric
        age band.

    This does NOT try to recover a trivially-fixable near-miss (case-fold
    "ADULT" -> "adult", map the lay term "baby" -> "infant"). That is
    extraction's job, and doing it here would blur the line between
    "reject malformed output" and "re-do the model's work". (If a specific
    recoverable pattern turns out to matter, that's a deliberate extraction
    -prompt or post-processing change to propose, not something to smuggle
    into sanitization.)

    Intentionally does NOT touch the danger_signs/cough/diarrhea booleans
    -- those must stay exactly True/False/None, with no coercion, since
    that distinction is the hard safety requirement this schema exists to
    enforce."""
    parsed = dict(parsed)
    # D-SEV: an EXPLICIT `"severity": null` must be handled here, not left to
    # pydantic. `ExtractedCase.severity` is non-Optional (default UNKNOWN), so
    # a present-but-null key raised ExtractionValidationError and threw the
    # whole case away. Measured on the labelled fixture, that single branch
    # accounted for EVERY extraction failure (4/30 = 13.3%): llama3.2:3b emits
    # `severity: null` for bare complaints like "chest pain" / "headache".
    # Mapping it to UNKNOWN is the same decision this function already makes
    # for an unrecognized string, and is sound for the reason given above:
    # UNKNOWN is a first-class, honest point on the severity scale, so there is
    # no information to lose. Absent key -> untouched (pydantic's default
    # applies); only a present null/garbage value is normalized.
    if "severity" in parsed:
        sev = parsed["severity"]
        if sev is None or sev not in {e.value for e in Severity}:
            parsed["severity"] = Severity.UNKNOWN.value
    ag = parsed.get("age_group")
    if ag is not None and ag not in {e.value for e in AgeGroup}:
        parsed["age_group"] = None
    return parsed


def _normalize_symptom_fields(parsed: dict) -> dict:
    """Normalize Agent 1's symptom output to the list contract.

    The extraction prompt now asks for `"symptoms": [...]` (one item per
    distinct symptom) so a multi-symptom message is no longer collapsed to a
    single phrase -- the live 3B model was returning only the first symptom
    in the old single `"symptom"` string (e.g. a heart-attack message gave
    just "chest pain", dropping sweating/breathlessness/vomiting). This
    produces the canonical `parsed["symptoms"]` list used to build
    symptom_tokens.

    Backward compatible: a backend or test double that still returns the
    older single `"symptom"` string (RegexBackend, the per-file test
    doubles) is accepted -- its string is clause-split into the list and the
    exact legacy `symptom` string is left untouched. When the new list key
    is present, `symptom` is set to the joined list so the pediatric
    disambiguate() path and the adult-route presence check
    (followup_policy.missing_required) keep working unchanged.
    """
    parsed = dict(parsed)
    raw = parsed.get("symptoms", None)

    def _collect(phrases: list) -> list[str]:
        items: list[str] = []
        for x in phrases:
            if x is None:
                continue
            for clause in _split_symptom_clauses(str(x)):
                s = clause.strip()
                if s and s not in items:
                    items.append(s)
        return items

    if isinstance(raw, (list, str)):
        # New list contract (or a lone string the model emitted under the new key).
        source = raw if isinstance(raw, list) else [raw]
        items = _collect(source)
        parsed["symptoms"] = items
        parsed["symptom"] = ", ".join(items) if items else None
    else:
        # Legacy single "symptom" string: keep it verbatim, derive the list.
        legacy = parsed.get("symptom")
        parsed["symptoms"] = _collect([legacy]) if isinstance(legacy, str) else []
    denied = parsed.get("denied_symptoms")
    if isinstance(denied, str):
        denied = [denied]
    parsed["denied_symptoms"] = _collect(denied) if isinstance(denied, list) else []
    return parsed


def _apply_negation_scan(raw_text: str, parsed: dict) -> dict:
    """Move denied symptoms out of `symptoms` and recover denials the LLM dropped.

    Runs on the RAW message, independently of the LLM (app.negation). Needed
    because llama3.2:3b, measured live, drops English denials ("fever but no
    cough" -> ["fever"]) and copies the noun out of a Hinglish one ("ulti nahi
    hai" -> ["ulti"]), which the matcher then reads as vomiting PRESENT. The
    legacy `symptom` string is rebuilt only when the list actually changed, so
    callers that never mention a denial see an identical case.
    """
    parsed = dict(parsed)
    symptoms = list(parsed.get("symptoms") or [])
    present, denied = negation.split_denials(
        raw_text, symptoms, parsed.get("denied_symptoms") or []
    )
    parsed["denied_symptoms"] = denied
    if present != symptoms:
        parsed["symptoms"] = present
        parsed["symptom"] = ", ".join(present) if present else None
    return parsed


_NEGATION_BEFORE = re.compile(r"\b(?:no|not|never|without|denies|denied|nahi|nahin)\b|नहीं", re.IGNORECASE)
# Chest indrawing as a caregiver says it. Measured (child evaluation): "his
# chest pulls in when he breathes" and "the skin below her ribs sucks in" were
# not read, so a severe-pneumonia sign became a mild cough.
_CHEST_INDRAWING = re.compile(
    r"\bchest\s+indrawing\b|\bpasli\s+chal"
    r"|\b(?:chest|ribs?|skin)\b[^.,;]{0,30}?\b(?:pull|suck|sink|draw|cav|go)\w*\s+in\b",
    re.IGNORECASE,
)


def _apply_danger_sign_scan(raw_text: str, parsed: dict) -> dict:
    """Mark a WHO danger sign the message states in plain words ("not feeding",
    "very sleepy", "had fits") even when the model missed it. Only ever sets a
    sign True; a denied one ("no fits", "has had no convulsions", "fits nahi")
    is skipped."""
    clauses = [c for c in negation.split_clauses(raw_text) if negation.negated_core(c) is None]

    def _stated(pattern, clause) -> bool:
        m = pattern.search(clause)
        if not m:
            return False
        # "not able to drink" carries its own negation: only a negation before it
        # cancels it. Any other sign is cancelled by a negation anywhere in the
        # clause ("fits nahi aaye", "his chest does not pull in").
        own_negation = pattern is DANGER_SIGN_PHRASES["not_able_to_drink_or_breastfeed"]
        return not _NEGATION_BEFORE.search(clause[:m.start()] if own_negation else clause)

    found = [f for f, p in DANGER_SIGN_PHRASES.items() if any(_stated(p, c) for c in clauses)]
    indrawing = any(_stated(_CHEST_INDRAWING, c) for c in clauses)
    if not found and not indrawing:
        return parsed
    parsed = dict(parsed)
    if found:
        parsed["danger_signs"] = {**(parsed.get("danger_signs") or {}), **{f: True for f in found}}
    if indrawing:  # a caregiver can describe it ("his chest pulls in"); the chart rates it severe
        parsed["cough"] = {**(parsed.get("cough") or {}), "present": True, "chest_indrawing": True}
    return parsed


# --- Deterministic <2-month infant-age safety net -----------------------------
#
# Phase 1 Part B found that llama3.2:3b (and small models generally) copy the
# bare number when the age unit is "weeks"/"days" ("3 weeks old" -> age_months=3,
# "6 week old" -> 6) and return None for "newborn". Every one of those failures
# pushes a genuine <2-month infant OUT of the young-infant escalation range
# (rules_engine: age_months < 2), silently routing a neonate through the
# pediatric IMNCI path -- the single highest-risk failure mode in the pipeline.
#
# Prompt instructions alone were judged insufficient for a boundary this
# dangerous, so this regex runs on the RAW patient text, independently of the
# LLM, and overrides age_months when it finds explicit evidence of a <2-month
# infant that the LLM's value contradicts or misses.
#
# COVERAGE (deliberately narrow -- this is a safety net, not a general age
# parser):
#   - "<N> day(s) old",  "<N>-day-old"      -> N // ~30.44 months
#   - "<N> week(s) old",  "<N>-week-old"     -> N*7 // ~30.44 months
#   - "newborn" / "new-born" / "just born" / "just delivered" / "neonate" /
#     "neonatal"                              -> 0
# and only when the derived value is < 2 (i.e. actually inside the young-infant
# band). A "10 week old" -> 2 months is left entirely to the LLM; this net does
# not touch it.
#
# KNOWN GAPS (not covered, by design -- flagged, not silently half-handled):
#   - "born three weeks ago", "delivered last month", spelled-out numbers
#     ("three weeks old"), and any age in a non-English script. Extend only
#     with real benchmark evidence, same policy as the _KEYWORDS table.
#   - It never RAISES an age (e.g. "turned 5 last month" -> LLM's wrong "5"
#     is not an infant pattern, so this net stays out of it -- see the Part B
#     report note on why number/unit-separated phrasing is not reliably
#     fixable at this layer).
_MONTHS_PER_DAY = 1.0 / 30.44
_YOUNG_INFANT_BOUNDARY_MONTHS = 2  # mirrors rules_engine.MODULE_AGE_MIN_MONTHS

_INFANT_AGE_TEXT_PATTERNS: list[tuple[re.Pattern, Callable[[re.Match], int]]] = [
    (re.compile(r"\b(?:new[\s-]?born|just\s+born|just\s+delivered|neonate|neonatal)\b", re.IGNORECASE),
     lambda m: 0),
    (re.compile(r"\b(\d{1,3})\s*[-\s]?\s*days?\s*[-\s]?\s*old\b", re.IGNORECASE),
     lambda m: int(int(m.group(1)) * _MONTHS_PER_DAY)),
    (re.compile(r"\b(\d{1,2})\s*[-\s]?\s*weeks?\s*[-\s]?\s*old\b", re.IGNORECASE),
     lambda m: int(int(m.group(1)) * 7 * _MONTHS_PER_DAY)),
]


def _infant_age_months_from_text(raw_text: str) -> Optional[int]:
    """Return an explicit <2-month age in whole months if `raw_text` contains
    day/week/newborn infant-age phrasing that lands inside the young-infant
    band; None otherwise. Never returns a value >= 2 -- patterns that would
    compute higher are out of this net's scope and are left to the LLM."""
    best: Optional[int] = None
    for pattern, to_months in _INFANT_AGE_TEXT_PATTERNS:
        m = pattern.search(raw_text)
        if m is None:
            continue
        months = to_months(m)
        if months < _YOUNG_INFANT_BOUNDARY_MONTHS:
            best = months if best is None else min(best, months)
    return best


def _apply_infant_age_floor(raw_text: str, parsed: dict) -> dict:
    """If the raw text carries explicit <2-month infant-age evidence and the
    backend's age_months does NOT already sit in that band (it's None, or it's
    >= 2 -- the exact Part B failure shape), override age_months with the
    deterministic value and leave an audit note. A backend value that is
    already < 2 is left untouched (it and this net agree on the thing that
    matters -- the young-infant boundary)."""
    floor = _infant_age_months_from_text(raw_text)
    if floor is None:
        return parsed
    llm_age = parsed.get("age_months")
    if isinstance(llm_age, int) and 0 <= llm_age < _YOUNG_INFANT_BOUNDARY_MONTHS:
        return parsed
    parsed = dict(parsed)
    parsed["age_months"] = floor
    note = (
        f"[age_months set to {floor} by deterministic infant-age rule: raw text "
        f"matched day/week/newborn phrasing; backend had age_months={llm_age!r}]"
    )
    existing = parsed.get("notes")
    parsed["notes"] = f"{existing} {note}" if existing else note
    return parsed


# --- Explicit age in the text ------------------------------------------------
# The model sometimes keeps the number but drops its unit ("I am 40" ->
# age_months=40, an adult sent down the child path). An age the text states
# explicitly wins. In a message only clear age phrasing counts ("40 years
# old", "I am 40", "2 mahine ka bachcha"), so a duration such as "fever for 3
# days" or "3 din ka bukhar" is never read as an age, and a decimal ("1.5
# years") is left to the model. In a reply to the age question any number with
# a unit counts ("1 year 6 months" = 18), and a bare number means years.
_AGE_UNITS: tuple[tuple[str, float], ...] = (
    (r"days?|din|दिन", _MONTHS_PER_DAY),
    (r"weeks?|wks?|hafte|hafta|हफ्ते|हफ़्ते|सप्ताह", 7 * _MONTHS_PER_DAY),
    (r"months?|mos?|mahine|mahina|महीने|महीना", 1.0),
    (r"years?|yrs?|saal|sal|varsh|baras|साल|वर्ष|बरस", 12.0),
)
_AGE_NUM = r"(?<![\d.])(\d{1,3})(?![\d.]\d)"
# "old", or Hindi ka/ki/ke followed by a person ("2 mahine ka bachcha"), not by
# an illness ("3 din ka bukhar" = a 3-day fever).
_AGE_MARK = (r"\s*[-\s]?\s*(?:old\b|(?:ka|ki|ke|का|की|के)\s+(?:bach\w*|bet[aie]\w*|ladk\w*|baby|munn\w*|"
             r"aadmi|admi|aurat|mard|mariz|mareez|बच्\w*|बेट\w*|लड़क\w*|शिशु|आदमी|औरत))")
_AGE_YEARS_MONTHS = re.compile(_AGE_NUM + r"\s*(?:years?|yrs?|saal|sal)\s*(?:and\s+)?" + _AGE_NUM
                               + r"\s*(?:months?|mos?|mahine|mahina)")
_AGE_YEARS_ONLY = re.compile(
    r"(?:\b(?:i am|i'm|aged?)\s*:?\s*" + _AGE_NUM + r"(?!\s*-?\s*(?:days?|weeks?|months?|mos?)\b))"
    r"|(?:" + _AGE_NUM + r"\s*(?:yo|y/o|y\.o\.)(?![a-z]))"
)


def age_months_from_text(text: str, reply: bool = False) -> Optional[int]:
    """Whole months for the one explicit age in `text`; None when there is no
    explicit age or the text states two different ones. reply=True reads an
    answer to "How old is the patient?"."""
    t = (text or "").lower()
    both = _AGE_YEARS_MONTHS.search(t)
    if both and (reply or re.match(r"\s*old\b", t[both.end():])):
        return int(both.group(1)) * 12 + int(both.group(2))
    found: set[int] = set()
    for unit, months_per in _AGE_UNITS:
        pattern = rf"{_AGE_NUM}\s*[-\s]?\s*(?:{unit})(?![a-z])" + ("" if reply else _AGE_MARK)
        found.update(int(int(m.group(1)) * months_per) for m in re.finditer(pattern, t))
    found.update(int(m.group(1) or m.group(2)) * 12 for m in _AGE_YEARS_ONLY.finditer(t))
    if reply and not found:
        bare = re.fullmatch(r"[^\d.]*?(\d{1,3})[^\d.]*", t)
        if bare:
            found.add(int(bare.group(1)) * 12)
    return found.pop() if len(found) == 1 else None


def _apply_age_from_text(raw_text: str, parsed: dict) -> dict:
    """Use the age the message states explicitly when the model read it differently."""
    months = age_months_from_text(raw_text)
    if months is None or parsed.get("age_months") == months:
        return parsed
    parsed = dict(parsed)
    note = f"[age_months set to {months} from the age stated in the message; backend had {parsed.get('age_months')!r}]"
    parsed["age_months"] = months
    parsed["notes"] = f"{parsed['notes']} {note}" if parsed.get("notes") else note
    return parsed


class ExtractionValidationError(RuntimeError):
    """Raised when the backend's output can't be made to fit ExtractedCase
    even after enum sanitization -- e.g. a required field has the wrong
    type. Distinct from BackendUnavailable: the backend responded, but its
    content doesn't validate. Callers (the future Degradation Controller)
    should treat this the same as a failed attempt for fallback purposes."""


def extract_case(
    raw_text: str,
    backend: LLMBackend,
    context: Optional[list[str]] = None,
    case_id: Optional[str] = None,
    language: Optional[str] = None,
) -> ExtractedCase:
    """LLM/backend call -> schema validation. Raises ExtractionValidationError
    if the backend's output doesn't fit the schema (any shape: not an
    object, wrong field types, ...) -- this is intentional: a malformed
    extraction must not silently become a classified case, nor crash the
    request with an untyped error."""
    parsed = backend.extract(raw_text, context=context)
    if not isinstance(parsed, dict):
        raise ExtractionValidationError(
            f"{backend.name} output is not a JSON object ({type(parsed).__name__})"
        )
    try:
        parsed = _sanitize_enum_fields(parsed)
        parsed = _normalize_symptom_fields(parsed)
        parsed = _apply_negation_scan(raw_text, parsed)
        parsed = _apply_danger_sign_scan(raw_text, parsed)
        parsed = _apply_age_from_text(raw_text, parsed)
        parsed = _apply_infant_age_floor(raw_text, parsed)
        return ExtractedCase(
            raw_symptom_text=raw_text,
            case_id=case_id,
            language=language,
            llm_backend=backend.name,
            **parsed,
        )
    except (ValueError, TypeError, AttributeError, KeyError) as e:  # pydantic.ValidationError is a ValueError; the rest are malformed shapes. A code bug is not hidden as "could not understand".
        raise ExtractionValidationError(
            f"{backend.name} output did not validate against ExtractedCase: {e}"
        ) from e


def extract_and_classify(
    raw_text: str,
    backend: LLMBackend,
    context: Optional[list[str]] = None,
    case_id: Optional[str] = None,
    language: Optional[str] = None,
) -> tuple[ExtractedCase, ClassificationResult]:
    """The one callable pipeline function Step 1 asks for: raw text -> validated
    schema -> IMNCI classification, as a single call."""
    case = extract_case(raw_text, backend, context=context, case_id=case_id, language=language)
    result = rules_classify(case)
    return case, result


# ---------------------------------------------------------------------------
# Multi-turn follow-up loop (additive to the single-shot flow above; nothing
# in extract_case()/extract_and_classify() changes).
# ---------------------------------------------------------------------------

# Deterministic, auditable question templates -- one per DangerSigns field.
# Question generation is plain Python, not an LLM call: this keeps the
# question itself part of the auditable rules layer, consistent with the
# project's design that the LLM never makes a decision (it reads the message,
# phrases questions, writes the handoff report and the surveillance brief). If a case ever needs a
# clinically-tailored/LLM-generated follow-up question instead of a fixed
# template, that's a real design change and should be asked about, not
# assumed -- see the caller's task instructions.
DANGER_SIGN_FOLLOWUP_QUESTIONS: dict[str, str] = {
    "not_able_to_drink_or_breastfeed": "Is the patient able to drink or breastfeed normally?",
    "vomits_everything": "Does the patient vomit up everything they eat or drink?",
    "convulsions": "Has the patient had any convulsions or fits during this illness?",
    "lethargic_or_unconscious": "Is the patient unusually sleepy, hard to wake, or unconscious?",
}

# What a "yes" to each DANGER_SIGN_FOLLOWUP_QUESTIONS template means for the
# danger-sign field. The drink question is phrased positively ("Is the patient
# ABLE to drink...?") because that is how a caregiver understands it, so a
# "yes" sets not_able_to_drink_or_breastfeed=False; every other template asks
# about the sign directly, so "yes" sets it True.
DANGER_SIGN_YES_MEANS_PRESENT: dict[str, bool] = {
    "not_able_to_drink_or_breastfeed": False,
    "vomits_everything": True,
    "convulsions": True,
    "lethargic_or_unconscious": True,
}

# Trail tokens for danger-sign questions carry this prefix so they can never be
# mistaken for (or counted as) a dataset symptom token.
DANGER_SIGN_TOKEN_PREFIX = "danger_sign:"


def is_danger_sign_token(token: Optional[str]) -> bool:
    return bool(token) and token.startswith(DANGER_SIGN_TOKEN_PREFIX)


def next_danger_sign_question(
    case: ExtractedCase, result: ClassificationResult, trail: Optional[list[dict]] = None
) -> Optional[tuple[str, str]]:
    """The next unassessed WHO general danger sign to ask about, or None.

    Fires only for an INCOMPLETE_ASSESSMENT whose missing fields include a
    danger sign that is still None on the case (the paediatric IMNCI gate,
    rules_engine.check_danger_sign_completeness). Fixed order, starting with
    the ability to drink, because IMCI requires all four before any
    classification is safe -- there is no "most informative" choice to make
    among mandatory checks. A sign already asked (in `trail`) and left
    unanswered is not asked again -- it stays None, so the case stays
    INCOMPLETE and is deferred to the health worker instead of looping.
    Returns (token, english_question).
    """
    if result.label != ClassificationLabel.INCOMPLETE_ASSESSMENT:
        return None
    asked = {t.get("token") for t in trail or []}
    for field in DANGER_SIGN_FOLLOWUP_QUESTIONS:
        if (
            field in result.missing_fields
            and getattr(case.danger_signs, field) is None
            and DANGER_SIGN_TOKEN_PREFIX + field not in asked
        ):
            return DANGER_SIGN_TOKEN_PREFIX + field, DANGER_SIGN_FOLLOWUP_QUESTIONS[field]
    return None


# One generic clarifier for app.followup_policy.missing_required_adult()'s
# single sentinel field ("symptom_tokens" -- see that function's docstring
# for why it's checked via case.symptom rather than a fixed per-field
# checklist like the pediatric danger signs above). Deliberately one broad
# question, not 131 field-specific ones -- the dataset vocabulary is far
# too large for a per-token template, and one open question is exactly the
# "ask minimal" behavior the follow-up policy exists to enforce.
ADULT_SYMPTOM_FOLLOWUP_QUESTION = (
    "What is the main problem? Please describe it in a few words "
    "(for example: fever, chest pain, vomiting, loose motions)."
)

# Clarifier for rules_engine.classify()'s AGE_UNKNOWN_CANNOT_ROUTE
# (missing_fields=["age_months"]): every route -- pediatric IMNCI, adult
# dataset, young-infant escalation -- turns on age, so a case with no age
# at all cannot be routed without assuming one. Asks for the actual age
# rather than just a band; the unit examples deliberately include "weeks"
# so a caregiver of a young infant answers in a form the <2-month boundary
# can use.
AGE_CLARIFIER_FOLLOWUP_QUESTION = (
    "How old is the patient? Please give an age -- for example "
    "\"3 weeks\", \"6 months\", \"4 years\", or \"70 years\"."
)
# Trail token of the age question in the follow-up chat (same name as the field).
AGE_FOLLOWUP_TOKEN = "age_months"

# Merged lookup _followup_question_for() searches -- keeps
# DANGER_SIGN_FOLLOWUP_QUESTIONS itself unchanged (existing callers/tests
# import it directly and expect exactly its 4 entries).
_FOLLOWUP_QUESTIONS: dict[str, str] = {
    **DANGER_SIGN_FOLLOWUP_QUESTIONS,
    "symptom_tokens": ADULT_SYMPTOM_FOLLOWUP_QUESTION,
    "age_months": AGE_CLARIFIER_FOLLOWUP_QUESTION,
}


def _followup_question_for(missing_fields: list[str]) -> Optional[str]:
    """One targeted question per turn (Section 2.3 step 5 of the
    Implementation Plan), for the first missing field we have a template
    for. Returns None if nothing missing has a template -- the loop stops
    rather than asking a question it can't generate deterministically."""
    for field in missing_fields:
        if field in _FOLLOWUP_QUESTIONS:
            return _FOLLOWUP_QUESTIONS[field]
    return None


def question_for_incomplete_result(result: ClassificationResult) -> Optional[str]:
    """The SECOND entry point into the follow-up module, alongside
    extract_case_with_followup()'s pre-classification loop below.

    Two valid flows into the follow-up module, both real:
      (A) Agent 1 -> follow-up module directly, PRE-classification:
          extract_case_with_followup()'s loop below, gated by
          app.followup_policy.missing_required() -- asks before ever
          calling rules_classify(), so a case that's already resolvable
          doesn't waste a classify() call.
      (B) Rules Engine -> follow-up module, POST-classification: THIS
          function. Takes rules_classify()'s own ClassificationResult --
          specifically one with label=INCOMPLETE_ASSESSMENT and a real
          `missing_fields` list (from
          rules_engine.check_danger_sign_completeness() on the pediatric
          route, or classify_via_dataset()'s INSUFFICIENT_SYMPTOM_DATA on
          the adult route) -- and returns the next question to ask,
          reusing the exact same deterministic templates (_FOLLOWUP_
          QUESTIONS) flow (A) uses. This is the real, standalone shape a
          caller using the single-shot extract_and_classify() (no loop)
          needs: extract -> classify -> got INCOMPLETE_ASSESSMENT? -> ask
          this question -> (later, on the next inbound message) extract
          again with the answer folded into context -> classify again.
          It is also the more production-realistic shape for an async
          SMS/IVR channel, where "classify, then decide whether to ask"
          naturally happens as a separate step per inbound message rather
          than a single blocking loop.

    Returns None if `result.label` isn't INCOMPLETE_ASSESSMENT (nothing to
    ask -- the case was already classified) or if none of
    `result.missing_fields` has a template (same "don't generate a
    question we can't ask deterministically" rule as
    _followup_question_for()).
    """
    if result.label != ClassificationLabel.INCOMPLETE_ASSESSMENT:
        return None
    return _followup_question_for(result.missing_fields)


# Maps a disambiguated symptom category onto the ExtractedCase field it can
# fall back into. Deliberately mirrors app.disambiguation.VOCABULARY's two
# categories exactly -- there is no third entry here for the same reason
# there is no "fever" entry in VOCABULARY: rules_engine.py has no axis for
# anything else, so there is nothing else a fallback could usefully target.
_FALLBACK_CATEGORY_TO_FIELD: dict[str, str] = {
    "cough_or_difficult_breathing": "cough",
    "diarrhea": "diarrhea",
}


def apply_disambiguation_fallback(
    case: ExtractedCase, disambiguation: DisambiguationResult
) -> ExtractedCase:
    """Backfills case.cough.present / case.diarrhea.present from an already-
    computed disambiguation result -- ONLY when a backend never assessed
    that field at all. This is a fallback for what structured extraction
    missed, never a correction to what it found:

      - `disambiguation.matched_category` is None (no match, or below the
        disambiguator's own confidence threshold -- both StubDisambiguator
        and FAISSDisambiguator only ever return a non-None category when
        confident; see their docstrings) -> no-op.
      - The matched category isn't one this rules engine can act on (today
        that's impossible given app.disambiguation.VOCABULARY, but this is
        a defensive no-op, not an assumption) -> no-op.
      - The relevant block (case.cough / case.diarrhea) is None entirely,
        i.e. the backend never populated it -> create a fresh block with
        present=True and every other field left at its default None
        (duration_days, breaths_per_minute, chest_indrawing, etc. were
        never assessed by anything and must stay honestly None -- this
        function must never invent a value for them).
      - The block exists but its `present` field is specifically None
        (the backend built the block -- e.g. it captured duration_days
        from context -- but never resolved whether the symptom is present)
        -> set `present=True` on a copy of that SAME block, preserving
        every other field already on it untouched. Discarding a field the
        backend legitimately extracted (e.g. duration_days=3) just because
        this function is also filling in `present` would throw away real
        information for no clinical-safety reason -- the invariant this
        function protects is about `present` specifically, not about
        whether the block object already exists.
      - The block exists and `present` is already True or False -- the
        backend already explicitly assessed this axis from the patient's
        actual words -- -> untouched, no matter what the symptom string
        says. The LLM backend reading the real message gets first say;
        disambiguation on the coarser `symptom` string never overrides it.

    Never touches danger_signs, symptom, disambiguation_confidence, or any
    field on an axis the matched category doesn't correspond to (e.g. a
    "diarrhea" match never touches case.cough).

    Non-mutating: returns a new ExtractedCase (and, when it changes, a new
    nested CoughDifficultBreathing/DiarrheaAssessment) via model_copy(
    update=...), same pattern as _apply_disambiguation() and
    rules_engine.most_severe_wins().

    Kept separate from _apply_disambiguation() (which only ever touches
    `symptom`/`disambiguation_confidence`) so this classification-affecting
    step is independently testable/auditable on its own, without needing a
    live backend or LLM call -- just a case and a DisambiguationResult.
    """
    category = disambiguation.matched_category
    field_name = _FALLBACK_CATEGORY_TO_FIELD.get(category) if category is not None else None
    if field_name is None:
        return case

    block = getattr(case, field_name)

    if block is None:
        block_cls = CoughDifficultBreathing if field_name == "cough" else DiarrheaAssessment
        return case.model_copy(update={field_name: block_cls(present=True)})

    if block.present is None:
        return case.model_copy(update={field_name: block.model_copy(update={"present": True})})

    # block.present is already True or False -- already explicitly assessed
    # by the backend from the patient's own words; disambiguation must
    # never override that, regardless of what the symptom string says.
    return case


# Splits a free-text symptom string on common list separators ("and",
# commas, semicolons, ampersands) so a message reporting several symptoms
# at once (e.g. "chest pain and breathlessness and sweating" -- a very
# common real caregiver message shape) can have EACH symptom matched
# against the dataset vocabulary independently, rather than the whole
# multi-symptom sentence being embedded as one query and matching only
# whichever single symptom dominates that combined embedding. Each
# resulting clause is still matched via a single top-1 nearest-neighbor
# call (match_dataset_symptom() itself is unchanged) -- this only changes
# WHAT text gets matched, not how matching works.
# Separators between symptoms. English "and"/"&"/comma/semicolon as before,
# PLUS code-mixed conjunctions the live runs exposed: a Hinglish message like
# "pet dard aur ulti" was matched as ONE clause and embedded to the wrong
# token (yellowing_of_eyes) because "aur" was not a separator; splitting on it
# yields "pet dard" -> stomach_pain and "ulti" -> vomiting (both already
# aliased). "+"/"/" and the Hindi (और/तथा) and Tamil (மற்றும்) words for "and"
# are included for the same reason. Devanagari/Tamil words are matched without
# \b (ASCII word boundaries do not apply to those scripts).
_SYMPTOM_CLAUSE_SPLIT = re.compile(
    r"\s*(?:,|;|&|\+|/|और|तथा|மற்றும்|\band\b|\baur\b|\bplus\b)\s*",
    re.IGNORECASE,
)


def _split_symptom_clauses(text: str) -> list[str]:
    clauses = [c.strip() for c in _SYMPTOM_CLAUSE_SPLIT.split(text) if c.strip()]
    return clauses or [text]


# Guards for the terse-message safety net in _apply_disambiguation(). Only a
# very short message is eligible (a long message the model found no symptom in
# is a genuine "no symptom stated", not a dropped one), and only a near-exact
# vocabulary match passes. See the inline rationale for the measured margin.
_RAW_TEXT_FALLBACK_MAX_WORDS = 4
_RAW_TEXT_FALLBACK_MIN_CONFIDENCE = 0.90


# A denied phrase is matched far more strictly than a reported one. A wrong
# PRESENT token is caught by the worst-case label; a wrong ABSENT token is not,
# because a denial can rule a severe disease out of the set. Same bar, and same
# measured reason, as the raw-text fallback below (2026-11-13, this index):
# bare symptom names score 0.977-1.000 ("breathless", "cough", "ulti"), while
# generic/non-symptom words reach 0.858 ("pain" -> joint_pain) and 0.818
# ("khansi" -> itching, before its alias was added).
_DENIED_SYMPTOM_MIN_CONFIDENCE = 0.90


def _apply_disambiguation(case: ExtractedCase, disambiguator: Disambiguator) -> ExtractedCase:
    """Matches reported symptoms (see _match_reported_symptoms) and then the
    caller's explicit denials (`denied_symptoms`) to dataset tokens.

    Denials go to `absent_symptom_tokens` only, matched at
    _DENIED_SYMPTOM_MIN_CONFIDENCE, and never overlap `symptom_tokens`: when
    a token is both reported and denied, present wins (the conservative
    reading, since the worst-case label protects a present token and nothing
    protects a wrongly-absent one).
    """
    case = _match_reported_symptoms(case, disambiguator)
    if not case.denied_symptoms:
        return case
    absent = list(case.absent_symptom_tokens)
    for phrase in case.denied_symptoms:
        for clause in _split_symptom_clauses(phrase):
            m = disambiguator.match_dataset_symptom(clause)
            tok = m.matched_category
            if (
                tok is not None
                and m.confidence >= _DENIED_SYMPTOM_MIN_CONFIDENCE
                and tok not in case.symptom_tokens
                and tok not in absent
            ):
                absent.append(tok)
    if absent == list(case.absent_symptom_tokens):
        return case
    return case.model_copy(update={"absent_symptom_tokens": absent})


def _match_reported_symptoms(case: ExtractedCase, disambiguator: Disambiguator) -> ExtractedCase:
    """Runs disambiguation on the free-text `symptom` field once, applies
    its result to `symptom`/`disambiguation_confidence`, and then hands the
    same result to apply_disambiguation_fallback() to (maybe) backfill
    case.cough/case.diarrhea. Running the disambiguator exactly once here
    -- rather than a second time inside the fallback step -- matters for
    two reasons: it avoids a redundant embedding-model call, and it avoids
    a subtly wrong second call, since by the time the fallback step would
    run, `case.symptom` may already have been overwritten to the matched
    category string below (disambiguating that string a second time is not
    the same question as disambiguating the original free text).

    If `case.symptom` is None, disambiguation is skipped entirely -- there
    is nothing to disambiguate, and running it on None would just be
    manufacturing a result out of nothing. (case.cough/case.diarrhea are
    left exactly as the backend produced them in this case, same as
    before.)

    Non-mutating: returns a new ExtractedCase via model_copy(update=...),
    same pattern already used in rules_engine.most_severe_wins(). Because
    model_copy's default update is shallow, danger_signs remains the exact
    same nested object on the copy -- not merely equal, but literally
    unchanged; cough/diarrhea are also left as the same object unless
    apply_disambiguation_fallback() decides to replace one.

    Also calls disambiguator.match_dataset_symptom() on each clause of the
    ORIGINAL symptom text (split via _split_symptom_clauses(), before
    `symptom` may be overwritten to the pediatric matched category above)
    to populate `symptom_tokens` for app.disease_classifier's dataset-
    driven path -- a separate axis from the pediatric symptom/cough/
    diarrhea fallback above (see app.disambiguation module docstring for
    why the two are independent indexes). Matching per-clause rather than
    the whole string once means a message reporting several symptoms (e.g.
    "chest pain and breathlessness and sweating") gets multiple tokens
    instead of just whichever symptom dominates the combined embedding.
    Safe to call unconditionally: the Disambiguator ABC's default
    match_dataset_symptom() is an honest no-op, so StubDisambiguator and
    any future implementation that doesn't support it simply leave
    symptom_tokens untouched.
    """
    # Phrases to match to dataset tokens: prefer the structured `symptoms`
    # list (Agent 1 now returns one item per distinct symptom); fall back to
    # clause-splitting the legacy single `symptom` string for callers or
    # backends that only set that (e.g. manually-built test cases, the
    # RegexBackend). Each phrase is still further clause-split as a safety
    # net, in case one item carries more than one symptom.
    source_phrases = list(case.symptoms) or (
        _split_symptom_clauses(case.symptom) if case.symptom else []
    )

    # SAFETY NET for a terse message the model drops entirely. llama3.2:3b
    # returns symptoms=[] for the bare one-word message "cough" (while
    # handling "I have a cough" and even "khaansi" correctly) -- a message
    # that IS a symptom name should never yield zero symptoms. When extraction
    # found nothing at all, the raw message itself is offered as one candidate
    # phrase.
    #
    # Gated at HIGH confidence, and that gate is load-bearing rather than
    # decorative: the production threshold of 0.45 does NOT reliably reject
    # non-symptom text. Measured against this index, "thank you" -> diarrhoea
    # at 0.529, "my name is Ram" -> chest_pain at 0.504 and "35" -> diarrhoea
    # at 0.583, all of which clear 0.45. Normally the LLM shields the matcher
    # from such text by only emitting clinical phrases, so bypassing it needs
    # a much stricter bar. Exact/near-exact symptom names score >= 0.98 while
    # the observed non-symptom phrases top out at 0.583, so any cut in that
    # gap behaves identically -- the value is not finely tuned, and
    # tests/test_extraction_coverage.py locks the adversarial cases.
    # Never for a message that denies something: "no chest pain" must not come
    # back as chest pain present (paper §4.1).
    if not source_phrases and case.raw_symptom_text and not case.denied_symptoms:
        raw = case.raw_symptom_text.strip()
        if raw and len(raw.split()) <= _RAW_TEXT_FALLBACK_MAX_WORDS:
            probe = disambiguator.match_dataset_symptom(raw)
            if (
                probe.matched_category is not None
                and probe.confidence >= _RAW_TEXT_FALLBACK_MIN_CONFIDENCE
            ):
                source_phrases = [raw]

    if case.symptom is None and not source_phrases:
        return case

    updates: dict = {}
    # Pediatric cough/diarrhea category disambiguation still runs once on the
    # combined symptom text, exactly as before. Skipped when there is no
    # combined text to run it on (then there is no fallback step either).
    result = None
    if case.symptom is not None:
        result = disambiguator.disambiguate(case.symptom)
        updates["disambiguation_confidence"] = result.confidence
        if result.matched_category is not None:
            updates["symptom"] = result.matched_category

    new_tokens: list[str] = []
    for phrase in source_phrases:
        for clause in _split_symptom_clauses(phrase):
            token = disambiguator.match_dataset_symptom(clause).matched_category
            if token is not None and token not in case.symptom_tokens and token not in new_tokens:
                new_tokens.append(token)
    if new_tokens:
        updates["symptom_tokens"] = case.symptom_tokens + new_tokens

    case = case.model_copy(update=updates)
    if result is None:
        return case
    return apply_disambiguation_fallback(case, result)


def extract_case_with_followup(
    raw_text: str,
    backend: LLMBackend,
    answer_provider: Optional[Callable[[str], str]] = None,
    case_id: Optional[str] = None,
    language: Optional[str] = None,
    max_followup_turns: int = 2,
    disambiguator: Optional[Disambiguator] = None,
) -> tuple[ExtractedCase, list[dict[str, str]]]:
    """Wraps extract_case() with a bounded multi-turn follow-up loop gated
    by app.followup_policy.missing_required() -- the minimum-viable-info
    gate (user-flagged requirement): ask only for what's genuinely missing
    and genuinely needed to triage, nothing more, since a caregiver
    messaging in an emergency has low patience for extra questions. For
    the pediatric route that's the four DangerSigns fields (a single
    confirmed True danger sign overrides every other finding in
    rules_engine.classify, so an unassessed danger sign is the one gap
    worth a round-trip on before falling through to INCOMPLETE_ASSESSMENT);
    for the adult/out-of-band dataset route it's having any reported
    symptom text at all. See app/followup_policy.py for the exact rules.

    Backend scope: only backends with `supports_followup = True` (Ollama,
    Groq) participate in the loop. RegexBackend (supports_followup=False by
    default) always falls through after exactly one pass -- a keyword
    matcher cannot hold up its end of a clarifying-question exchange, so
    this function does not pretend otherwise.

    `answer_provider`: given the generated follow-up question text, returns
    the caregiver's reply. This callback is the seam between this
    synchronous loop and the real system's future async webhook/session-
    store layer (Milestone 1/6 -- not built yet): in production, "ask a
    question and get an answer" means "send an SMS/IVR prompt and wait for
    the next inbound message on this phone number's session," which needs
    infrastructure this repo doesn't have yet. If `answer_provider` is None,
    the loop has no way to get an answer and does not attempt one -- this
    degrades to exactly one extract_case() call, matching prior behavior.

    Context handling (the specific failure mode to guard against): the
    backend context passed on every re-extraction call always starts with
    the original message and only ever grows -- it is never rebuilt from
    just the latest turn, so the original message cannot silently drop out
    after turn 1. `raw_text` itself is also passed unchanged as the primary
    argument on every call (so the returned case's `raw_symptom_text` always
    reflects what the patient originally said, never a follow-up answer).

    Turn cap: `max_followup_turns` (default 2) bounds cost/latency on the
    Ollama/Groq round-trip. If the cap is hit and DangerSigns is still
    incomplete, this function returns the case as-is -- it does NOT fill
    the remaining fields with a guessed False. The caller (rules_engine.
    classify, via extract_and_classify_with_followup or directly) will then
    correctly produce INCOMPLETE_ASSESSMENT. Defaulting unresolved fields to
    False after the cap was considered and rejected: that would silently
    convert "we tried and still don't know" into "assessed as absent,"
    exactly the None/False conflation this schema exists to prevent.

    `disambiguator`: applied exactly once, on the FINAL case, right before
    this function returns -- regardless of which of the three exit paths
    above produced that final case (RegexBackend/no-followup-support,
    natural completion once DangerSigns resolves, or the turn cap being
    hit). Concretely this means the loop above now has a single shared exit
    point that every path funnels through, with disambiguation applied
    there once, rather than wastefully re-disambiguating on every
    intermediate re-extraction. Defaults to StubDisambiguator() (a no-op
    that leaves `symptom` untouched and `disambiguation_confidence` at
    None) so every caller that predates this parameter -- including the
    existing follow-up test suite -- sees byte-for-byte the same behavior
    as before. Disambiguation updates `symptom`/`disambiguation_confidence`
    directly, and may ALSO backfill case.cough.present or
    case.diarrhea.present via apply_disambiguation_fallback() -- but only
    when a backend never assessed that field at all (block missing, or
    block present but its `present` field is None); it never overrides a
    field a backend already explicitly set to True or False, and it never
    touches danger_signs. See _apply_disambiguation()'s and
    apply_disambiguation_fallback()'s docstrings for the exact rules.

    Returns (final_case, followup_audit_trail). `followup_audit_trail` is a
    list of {"question": ..., "answer": ...} dicts, one entry per follow-up
    turn actually taken -- it never includes the original raw_text. This is
    a separate structure from the backend context on purpose: the context
    list is an internal detail assembled to keep the backend grounded, the
    audit trail is the caller-facing record of what was actually asked.
    """
    backend_context: list[str] = [f"ORIGINAL MESSAGE: {raw_text}"]
    followup_trail: list[dict[str, str]] = []

    case = extract_case(raw_text, backend, context=None, case_id=case_id, language=language)

    if backend.supports_followup:
        turns_used = 0
        while (
            answer_provider is not None
            and turns_used < max_followup_turns
            and followup_policy.missing_required(case)  # bare-minimum-info gate, see app/followup_policy.py
        ):
            question = _followup_question_for(followup_policy.missing_required(case))
            if question is None:
                break  # nothing missing has a template -- can't generate a deterministic question

            answer = answer_provider(question)
            # "token" names what was asked (same trail shape as the post-classification loop)
            token = next(f for f in followup_policy.missing_required(case) if f in _FOLLOWUP_QUESTIONS)
            followup_trail.append({"question": question, "answer": answer, "token": token})
            turns_used += 1

            backend_context.append(f"FOLLOW-UP Q: {question}")
            backend_context.append(f"FOLLOW-UP A: {answer}")

            case = extract_case(
                raw_text, backend, context=list(backend_context), case_id=case_id, language=language
            )

    # Single shared exit point (see docstring above): disambiguation always
    # runs here, once, on whatever case this function is about to return.
    case = _apply_disambiguation(case, disambiguator or StubDisambiguator())
    return case, followup_trail


def extract_and_classify_with_followup(
    raw_text: str,
    backend: LLMBackend,
    answer_provider: Optional[Callable[[str], str]] = None,
    case_id: Optional[str] = None,
    language: Optional[str] = None,
    max_followup_turns: int = 2,
    disambiguator: Optional[Disambiguator] = None,
    case_store: Optional[CaseStore] = None,
) -> tuple[ExtractedCase, list[dict[str, str]], ClassificationResult]:
    """Convenience wrapper mirroring extract_and_classify(), but through the
    follow-up loop. Thin by design -- all the actual logic lives in
    extract_case_with_followup(); this just adds the rules_engine.classify()
    call so callers don't have to remember to do it themselves, matching the
    existing extract_case()/extract_and_classify() pairing.

    `case_store`: optional app.case_store.CaseStore. When provided, this is
    the pipeline's single point where a finished case gets logged (area +
    classification, see CaseStore.record() for exactly what's persisted --
    never the raw patient text). Defaults to None (no recording) so every
    existing caller -- including the full pre-this-task test suite -- keeps
    working with zero I/O side effects unless a caller opts in."""
    case, followup_trail = extract_case_with_followup(
        raw_text,
        backend,
        answer_provider=answer_provider,
        case_id=case_id,
        language=language,
        max_followup_turns=max_followup_turns,
        disambiguator=disambiguator,
    )
    result = rules_classify(case)
    if case_store is not None:
        case_store.record(case, result)
    return case, followup_trail, result


# ---------------------------------------------------------------------------
# Adaptive post-classification follow-up (CP-driven)
# ---------------------------------------------------------------------------

_ADAPTIVE_FOLLOWUP_SYSTEM_PROMPT = """\
You are a multilingual rural-health triage assistant. Your task is to convert
a raw symptom token (from a medical vocabulary list) into a single, clear
yes/no question appropriate for a caregiver or patient in a low-resource
setting. The question must:
  1. Be answerable with a simple "yes" or "no".
  2. Use plain everyday language — no medical jargon.
  3. Be specific enough that the answer will help distinguish between the
     listed possible diseases.
  4. Be written in simple English, one short sentence (at most 12 words),
     because it will be machine-translated for the patient.
Output ONLY the question text — no preamble, no explanation, no quotation marks.
"""


def generate_followup_question_text(
    question_token: str,
    prediction_set: list[str],
    severity_map: dict[str, str],
    backend: "LLMBackend",
    language: Optional[str] = None,
) -> str:
    """Ask the LLM backend (local Ollama by default) to turn a symptom token into a natural-language
    yes/no question. Falls back to the template dictionary when the backend
    is unavailable or raises.

    This is the one place in the pipeline where the LLM does real clinical
    reasoning work: it must phrase the question correctly given (a) the
    symptom being probed, (b) which diseases are in contention, and (c) the
    patient's language, drawing on its training knowledge of how symptoms
    present across those diseases.
    """
    disease_list = ", ".join(
        f"{d} ({severity_map.get(d, 'UNKNOWN')})" for d in prediction_set
    )
    # Always English: the LanguageGateway translates it for the caller.
    user_prompt = (
        f"Symptom token to ask about: {question_token!r}\n"
        f"Diseases in contention: {disease_list}\n"
        f"Ask a yes/no question about this symptom that helps distinguish "
        f"between the listed diseases."
    )
    template = fqs.template_for(question_token)
    try:
        text = backend.generate_text(_ADAPTIVE_FOLLOWUP_SYSTEM_PROMPT, user_prompt).strip()
    except Exception as exc:
        log.warning("follow-up phrasing failed, using the template: %s", exc)
        return template
    # The model only phrases the chosen question (paper §4.3). Measured: it
    # drifted to other questions ("Is vomiting bringing up food or bile?" for
    # vomiting) or assumed a symptom ("Is your breathlessness worse when lying
    # down?"), and the "no" was then recorded against the chosen symptom.
    return text if _asks_the_same(text, template) else template


# Words a rephrased question may add or drop without changing what it asks.
_QUESTION_FILLER = negation._stems(
    "is are was were do does did have has had having the any patient you your they their there this that "
    "what which feel feels feeling felt experiencing experience notice noticed currently now today recently "
    "lately been being get getting with some much"
)


def _asks_the_same(text: str, template: str) -> bool:
    """True when `text` keeps every content word of the template question and
    adds none of its own."""
    meant = negation._stems(template) - _QUESTION_FILLER
    return bool(meant) and negation._stems(text) - _QUESTION_FILLER == meant


# Not "ok"/"okay": to "Is the patient able to drink?" it may only mean "noted".
_YES_WORDS = {"yes", "y", "yeah", "yep", "true", "haan", "han", "haa", "ha", "ji", "हाँ", "हां", "हा",
              "sure", "aamam", "aama", "ama", "ஆமாம்", "ஆம்"}
_NO_WORDS = {"no", "n", "nope", "false", "nahi", "nahin", "nai", "na", "नहीं", "नही", "ना",
             "not", "never", "illai", "illa", "இல்லை"}
# A hedge or non-answer anywhere in the reply means "ask again" -- never a yes
# or no (paper §4.3). Measured: "no idea" and "nahi pata" were read as no.
_HEDGE = re.compile(
    r"\b(?:n\s*/\s*a|may\s*be|perhaps|not\s+sure|unsure|i\s+think|(?:do\s*n'?t|do\s+not|dont)\s+know|idk|no\s+idea|"
    r"no\s+clue|can'?t\s+say|cannot\s+say|sometimes|a\s+little|kind\s+of|sort\s+of|"
    r"pata\s+nahi\w*|nahi\w*\s+pata|ma+lu+m\s+nahi\w*|nahi\w*\s+ma+lu+m|kabhi\s+kabhi|thoda|"
    r"theriyala|theriyadhu|therila)\b|पता\s*नहीं|नहीं\s*पता|मालूम\s*नहीं|शायद|தெரியல|தெரியாது",
    re.IGNORECASE,
)


def parse_yes_no(text: str) -> Optional[bool]:
    """True for a yes, False for a no, None when the reply is neither
    (caller should re-ask). Read from the first word ('haan ji', 'no, not
    really'), ignoring the polite 'ji' ('ji nahi' is no). A hedge anywhere,
    or a reply that says both yes and no, is unclear. A bare '1' / '0' (a
    keypad answer) counts only on its own, so '1 week' is not a yes."""
    t = (text or "").lower()
    if _HEDGE.search(t):
        return None
    words = re.findall(r"[\wऀ-ॿ஀-௿]+", t)
    if words in (["1"], ["0"]):
        return words == ["1"]
    words = [w for w in words if w != "ji"] or words  # a lone "ji" is still yes
    if not words or (set(words) & _YES_WORDS and set(words) & _NO_WORDS):
        return None
    if words[0] in _YES_WORDS or words[:2] == ["of", "course"]:
        return True
    if words[0] in _NO_WORDS:
        return False
    return None


def next_followup_question(
    case: "ExtractedCase",
    result: "ClassificationResult",
    trail: list[dict[str, str]],
    backend: "LLMBackend",
    max_turns: int = 3,
    language: Optional[str] = None,
) -> Optional[tuple[str, str]]:
    """Pick the next follow-up question, or None when no more are needed.

    Returns (symptom_token, english_question_text). Stateless: everything it
    needs is passed in (the case so far + the Q&A trail), so it works the same
    for a blocking loop and for a one-message-at-a-time channel like SMS.
    Never re-asks a symptom already reported (yes) or already asked (yes/no).
    """
    from app.disease_classifier import get_default_classifier, severity_for_disease

    # An unknown age is asked first (every route depends on it); the answer
    # re-classifies, and so re-routes, the same case. Asked once.
    if (AGE_FOLLOWUP_TOKEN in result.missing_fields and case.age_months is None
            and AGE_FOLLOWUP_TOKEN not in {t.get("token") for t in trail}):
        return AGE_FOLLOWUP_TOKEN, AGE_CLARIFIER_FOLLOWUP_QUESTION

    # Mandatory danger-sign checks come first and do not consume the
    # symptom-question budget: IMCI needs all four answered, and one "yes"
    # forces EMERGENCY on the next classify(), which then ends the loop.
    danger_q = next_danger_sign_question(case, result, trail)
    if danger_q is not None:
        return danger_q

    symptom_turns = sum(1 for t in trail
                        if not is_danger_sign_token(t.get("token")) and t.get("token") != AGE_FOLLOWUP_TOKEN)
    if symptom_turns >= max_turns or len(result.prediction_set) <= 1:
        return None  # cap reached, CONFIDENT, or nothing to narrow

    clf = get_default_classifier()
    rows_by_disease = clf._rows_by_disease
    severity_map = {d: severity_for_disease(d).value for d in result.prediction_set}

    # Real posteriors instead of a uniform prior. `result.candidates` carries
    # the emergency-boosted, renormalized NB scores the CP gate just computed,
    # so passing them makes the information-gain calculation weight each
    # disease by how likely it actually is. Previously this was hardcoded to
    # None, which made the selector assume every disease in the set was
    # equally probable -- discarding information the pipeline had already
    # produced one function call earlier.
    #
    # Defensive: only used when every prediction-set member has a score, so a
    # partial candidate list (e.g. the ABSTAIN path truncates to 5) falls back
    # to the uniform prior rather than silently scoring on a subset.
    in_set = set(result.prediction_set)
    scores = {c.name: c.score for c in result.candidates if c.name in in_set}
    posteriors = None
    if in_set and in_set.issubset(scores) and sum(scores.values()) > 0:
        total = sum(scores[d] for d in in_set)
        posteriors = {d: scores[d] / total for d in in_set}

    fq = fqs.select_followup_question(
        prediction_set=result.prediction_set,
        severity_map=severity_map,
        known_tokens=(
            list(case.symptom_tokens)
            + list(case.absent_symptom_tokens)
            + [t["token"] for t in trail]
        ),
        rows_by_disease=rows_by_disease,
        vocabulary=list(clf.kb.vocabulary),
        posteriors=posteriors,
        loop_count=len(trail),
    )
    if fq is None:
        return None  # no discriminating question available
    text = generate_followup_question_text(
        fq.symptom_token, result.prediction_set, severity_map, backend, language=language
    )
    return fq.symptom_token, text


def record_followup_answer(
    case: "ExtractedCase",
    trail: list[dict[str, str]],
    token: str,
    question: str,
    answer: str,
) -> "ExtractedCase":
    """Store one Q&A in the trail and fold the answer into the case.

    A danger-sign token (DANGER_SIGN_TOKEN_PREFIX) sets that WHO danger-sign
    field to True/False using DANGER_SIGN_YES_MEANS_PRESENT; an unparseable
    reply leaves it None ("not assessed"), never False.

    A 'yes' appends to `symptom_tokens` (a positive finding). A 'no' appends
    to `absent_symptom_tokens` (a CONFIRMED NEGATIVE finding), which the
    classifier turns into a Bernoulli absence term.

    A 'no' used to be recorded in the trail only, purely to stop the same
    question being re-asked. That wasted the answer: the question had been
    chosen by information gain, which models P(absent) as well as P(present),
    so discarding denials left the selector optimising for evidence the model
    then ignored -- and measurably so (resolution 0.194, worse than asking
    a random relevant question, 0.291). Keeping them raises resolution to 0.748
    (tests/evaluate_followup.py).

    The two lists stay separate on purpose: an absent token must never leak
    into `symptom_tokens`, where it would be read as a positive finding. An
    unparseable answer updates neither list (the UI re-prompts instead).
    """
    trail.append({"question": question, "answer": answer, "token": token})
    if token == AGE_FOLLOWUP_TOKEN:
        months = age_months_from_text(answer, reply=True)
        return case if months is None else case.model_copy(update={"age_months": months})
    verdict = parse_yes_no(answer)
    if is_danger_sign_token(token):
        if verdict is None:
            return case
        field = token[len(DANGER_SIGN_TOKEN_PREFIX):]
        value = verdict if DANGER_SIGN_YES_MEANS_PRESENT[field] else not verdict
        signs = case.danger_signs.model_copy(update={field: value})
        return case.model_copy(update={"danger_signs": signs})
    if verdict is True and token not in case.symptom_tokens:
        case = case.model_copy(update={"symptom_tokens": case.symptom_tokens + [token]})
    elif verdict is False and token not in case.absent_symptom_tokens:
        case = case.model_copy(
            update={"absent_symptom_tokens": case.absent_symptom_tokens + [token]}
        )
    return case


# Why a case is handed to the health worker, with the plain-language
# explanation shown in the health-worker queue.
DEFERRAL_REASONS: dict[str, str] = {
    "YOUNG_INFANT_NO_VALIDATED_RULESET": "Infant under 2 months -- no validated rules; needs a health worker.",
    "DANGER_SIGNS_UNANSWERED": "One or more WHO danger signs could not be confirmed with the caller.",
    "AGE_UNKNOWN": "The patient's age is not known, so no assessment route can be chosen.",
    "SYMPTOMS_INSUFFICIENT": "Not enough symptom information to assess.",
    "ASSESSMENT_INCOMPLETE": "The assessment could not be completed from the caller's answers.",
    "DIFFERENTIAL_UNRESOLVED": "Questions did not narrow the case to one condition; labelled by the most serious one still possible.",
    "FOLLOWUP_INTERRUPTED": "The follow-up questions could not be completed; the caller was told you will follow up.",
    "SIGNS_NEED_IN_PERSON_CHECK": "Signs that could make the child's case more urgent were not reported or cannot be "
                                  "checked by message (for example breathing rate, chest indrawing, the skin pinch); "
                                  "see the child in person.",
}

_INCOMPLETE_CONDITION_TO_REASON = {
    "YOUNG_INFANT_NO_VALIDATED_RULESET": "YOUNG_INFANT_NO_VALIDATED_RULESET",
    "DANGER_SIGNS_NOT_FULLY_ASSESSED": "DANGER_SIGNS_UNANSWERED",
    "AGE_UNKNOWN_CANNOT_ROUTE": "AGE_UNKNOWN",
    "INSUFFICIENT_SYMPTOM_DATA": "SYMPTOMS_INSUFFICIENT",
    "SIGNS_NOT_ASSESSED": "SIGNS_NEED_IN_PERSON_CHECK",
}


def finalize_after_followup(
    case: "ExtractedCase", result: "ClassificationResult", trail: list[dict[str, str]]
) -> "ClassificationResult":
    """Mark the final result DEFERRED when follow-up could not finish the case.

    Call once the exchange has ended (next_followup_question returned None).
    Deferred when the case is still INCOMPLETE_ASSESSMENT, or when more than one
    condition is still possible. The label is NOT changed: an unresolved case
    keeps its worst-case urgency label (and therefore its routing); deferral
    only adds that a human must finish the assessment. Idempotent.
    """
    if result.label == ClassificationLabel.INCOMPLETE_ASSESSMENT:
        reason = _INCOMPLETE_CONDITION_TO_REASON.get(result.condition or "", "ASSESSMENT_INCOMPLETE")
    elif len(result.prediction_set) > 1:
        reason = "DIFFERENTIAL_UNRESOLVED"
    else:
        return result.model_copy(update={"deferred": False, "deferral_reason": None})
    if result.deferred and result.deferral_reason == reason:
        return result
    asked = sum(1 for t in trail if not t.get("unanswered"))
    note = (
        f"DEFERRED to health worker ({reason}) after {asked} answered follow-up "
        f"question(s): {DEFERRAL_REASONS[reason]}"
    )
    return result.model_copy(
        update={"deferred": True, "deferral_reason": reason, "reasoning": list(result.reasoning) + [note]}
    )


# How many unclear replies ("maybe", "not sure", "?") one question tolerates.
# The first is answered by repeating the question; the second records the
# question as UNANSWERED (no evidence either way) so the exchange cannot loop.
MAX_UNCLEAR_REPLIES = 2


def apply_followup_reply(
    case: "ExtractedCase",
    trail: list[dict[str, str]],
    token: str,
    question: str,
    answer: str,
    unclear_so_far: int = 0,
    gateway: Optional["LanguageGateway"] = None,
) -> tuple["ExtractedCase", str]:
    """Handle ONE reply to the pending follow-up question.

    Returns (case, status):
      - "recorded": a yes/no was read and folded into the case;
      - "reask":    the reply was unclear; ask the SAME question again (the
                    case and trail are unchanged -- a hedge is never coerced);
      - "unanswered": the MAX_UNCLEAR_REPLIES-th unclear reply; the question
                    is stored in the trail with no evidence and the loop moves on.
    The single source of truth for both the UI chat and the blocking loop.
    """
    def _read(reply: str):
        return age_months_from_text(reply, reply=True) if token == AGE_FOLLOWUP_TOKEN else parse_yes_no(reply)

    understood = _read(answer)
    if understood is None and gateway is not None:
        # Paper §4.3: replies are read in the sender's language. A reply the
        # word lists do not cover is read from its English translation.
        english = gateway.reply_to_english(answer)
        if english != answer and _read(english) is not None:
            answer, understood = english, _read(english)
    if understood is not None:
        return record_followup_answer(case, trail, token, question, answer), "recorded"
    if unclear_so_far + 1 < MAX_UNCLEAR_REPLIES:
        return case, "reask"
    trail.append({"question": question, "answer": answer, "token": token, "unanswered": "true"})
    return case, "unanswered"


def classify_with_adaptive_followup(
    case: "ExtractedCase",
    backend: "LLMBackend",
    answer_provider: Optional[Callable[[str], str]] = None,
    max_turns: int = 3,
    language: Optional[str] = None,
    case_store: Optional["CaseStore"] = None,
    gateway: Optional["LanguageGateway"] = None,
) -> tuple["ClassificationResult", list[dict[str, str]]]:
    """Blocking version of the post-classification follow-up loop: asks via
    `answer_provider` until the prediction set is resolved or max_turns is
    reached. `gateway` (optional) translates each outgoing question; the trail
    keeps the English text. Built from next_followup_question() and
    record_followup_answer(), the same pieces a one-message-at-a-time channel
    (SMS, the Streamlit Caller tab) uses. answer_provider=None skips the loop.
    """
    result = rules_classify(case)
    trail: list[dict[str, str]] = []

    if answer_provider is not None:
        while True:
            nxt = next_followup_question(case, result, trail, backend, max_turns, language)
            if nxt is None:
                break
            token, question = nxt
            outgoing = gateway.from_english(question) if gateway is not None else question
            unclear = 0
            while True:
                case, status = apply_followup_reply(
                    case, trail, token, question, answer_provider(outgoing), unclear, gateway
                )
                if status != "reask":
                    break
                unclear += 1
            result = rules_classify(case)
        result = finalize_after_followup(case, result, trail)

    if case_store is not None:
        case_store.record(case, result)
    return result, trail
