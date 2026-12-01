"""Regression tests for owner-reported defects (2026-11-22) and the fixes
decided on 2026-11-23 (CODEBASE_CONTEXT.md §14, D-TESTPASS-2026-11-23):

  1. Young infant (< 2 months): handed straight to the health worker, as the
     paper's §3 says (no questions, no override, no routing). A danger sign
     with an UNKNOWN age is EMERGENCY + routed and the age is asked; the age
     answer re-classifies the same case. An age the message states explicitly
     wins over the model's reading. An urgent case with nothing eligible
     within 60 km is routed after widening.
  2. "not able to drink" matched the dataset token history_of_alcohol_consumption.
     That token now needs the phrase to name alcohol.
  3. Untrusted text rendered as markup: the doctor report (raw-HTML block) is
     HTML-escaped; caller text / model output shown through st.markdown is
     Markdown-escaped.
  4. A malformed Ollama/Groq or Google Translate response raised an untyped
     error. It now raises BackendUnavailable / ExtractionValidationError (LLM)
     or degrades to passthrough (translation).
  M6 (owner decision 2026-11-24, paper §3): on the child path a sign nobody
     checked is not an absent sign. A MILD/MODERATE result stands only when no
     unassessed sign could raise it; otherwise the child goes to the health
     worker (INCOMPLETE / SIGNS_NOT_ASSESSED, deferred).
"""
import ast
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import followup_policy  # noqa: E402
from app.agent1_extraction import (  # noqa: E402
    AGE_CLARIFIER_FOLLOWUP_QUESTION,
    BackendUnavailable,
    ExtractionValidationError,
    GroqBackend,
    LLMBackend,
    OllamaBackend,
    RegexBackend,
    age_months_from_text,
    apply_followup_reply,
    extract_case,
    finalize_after_followup,
    next_followup_question,
    record_followup_answer,
)
from app.integrations.language_gateway import LanguageGateway  # noqa: E402
from app.integrations.translation import GoogleTranslateProvider  # noqa: E402
from app.routing.demo_facilities import build_demo_facility_db  # noqa: E402
from app.routing.router import required_services, route  # noqa: E402
from app.rules_engine import classify  # noqa: E402
from app.schemas import ClassificationLabel, DangerSigns, ExtractedCase  # noqa: E402

DANGER_FIELDS = ["not_able_to_drink_or_breastfeed", "vomits_everything", "convulsions", "lethargic_or_unconscious"]


# --- 1. young infant: paper §3, handed straight to the health worker -----------
_AT = datetime(2026, 11, 22, 6, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("age_months", [0, 1])
@pytest.mark.parametrize("field", DANGER_FIELDS + [None])
def test_young_infant_is_handed_straight_to_the_health_worker(age_months, field, monkeypatch):
    def _fail(case):
        raise AssertionError("young infants must never reach classify_via_dataset()")

    monkeypatch.setattr("app.rules_engine.classify_via_dataset", _fail)
    case = ExtractedCase(raw_symptom_text="x", age_months=age_months, symptom_tokens=["high_fever"],
                         danger_signs=DangerSigns(**({field: True} if field else {})))
    result = classify(case)
    assert result.label == ClassificationLabel.INCOMPLETE_ASSESSMENT
    assert result.condition == "YOUNG_INFANT_NO_VALIDATED_RULESET"
    assert next_followup_question(case, result, [], RegexBackend()) is None  # nothing is asked
    assert followup_policy.missing_required(case) == []
    final = finalize_after_followup(case, result, [])
    assert final.deferred and final.deferral_reason == "YOUNG_INFANT_NO_VALIDATED_RULESET"
    assert route(label=result.label, location="Anchetty", facility_db=build_demo_facility_db(),
                 at=_AT, case=case, result=result).no_facility_found  # not routed


# --- 1b. danger sign with unknown age (owner decision 2026-11-23) --------------
def _unknown_age_with_fits():
    return ExtractedCase(raw_symptom_text="x", symptom_tokens=["high_fever"], danger_signs=DangerSigns(convulsions=True))


def test_danger_sign_with_unknown_age_is_emergency_routed_and_asks_the_age():
    case = _unknown_age_with_fits()
    result = classify(case)
    assert result.label == ClassificationLabel.EMERGENCY and result.condition == "GENERAL_DANGER_SIGN"
    assert result.missing_fields == ["age_months"]
    dispatch = route(label=result.label, location="Anchetty", facility_db=build_demo_facility_db(),
                     at=_AT, case=case, result=result)
    assert dispatch.facility is not None
    assert next_followup_question(case, result, [], RegexBackend()) == ("age_months", AGE_CLARIFIER_FOLLOWUP_QUESTION)


@pytest.mark.parametrize("reply, label, condition", [
    ("3 weeks", ClassificationLabel.INCOMPLETE_ASSESSMENT, "YOUNG_INFANT_NO_VALIDATED_RULESET"),
    ("2 years", ClassificationLabel.EMERGENCY, "GENERAL_DANGER_SIGN"),
    ("40 years", ClassificationLabel.EMERGENCY, None),
])
def test_the_age_answer_reclassifies_the_same_case(reply, label, condition):
    case, trail = _unknown_age_with_fits(), []
    case, status = apply_followup_reply(case, trail, "age_months", AGE_CLARIFIER_FOLLOWUP_QUESTION, reply)
    assert status == "recorded"
    result = classify(case)
    assert result.label == label
    assert condition is None or result.condition == condition
    assert next_followup_question(case, result, trail, RegexBackend()) is None or result.prediction_set


def test_an_unclear_age_answer_is_asked_again_then_left_unanswered():
    case, trail = _unknown_age_with_fits(), []
    case, s1 = apply_followup_reply(case, trail, "age_months", "How old?", "don't know", 0)
    case, s2 = apply_followup_reply(case, trail, "age_months", "How old?", "no idea", 1)
    assert (s1, s2) == ("reask", "unanswered") and case.age_months is None
    result = classify(case)
    assert result.label == ClassificationLabel.EMERGENCY
    assert next_followup_question(case, result, trail, RegexBackend()) is None  # asked once only


def test_unknown_age_without_a_danger_sign_asks_the_age_in_the_chat():
    case = ExtractedCase(raw_symptom_text="x", symptom_tokens=["high_fever", "headache"])
    result = classify(case)
    assert result.condition == "AGE_UNKNOWN_CANNOT_ROUTE"
    assert next_followup_question(case, result, [], RegexBackend())[0] == "age_months"


@pytest.mark.parametrize("text, months", [
    ("I am 40, I have fever but no cough", 480),
    ("My 2 year old child has fever and loose motions for two days", 24),
    ("my 3 week old baby has fever", 0),
    ("50 yo, cough", 600),
    ("2 mahine ka bachcha", 2),
    ("aged 70", 840),
    ("I am 3 months old", 3),
    ("fever for 3 days", None),              # a duration is not an age
    ("cough since 2 years", None),
    ("I am 40 and my baby is 3 weeks old", None),  # two ages: leave it to the reader
])
def test_explicit_age_in_a_message(text, months):
    assert age_months_from_text(text) == months


@pytest.mark.parametrize("reply, months", [
    ("3 weeks", 0), ("6 months", 6), ("4 years", 48), ("70", 840), ("2 saal", 24), ("10 din", 0),
    ("don't know", None), ("yes", None), ("", None),
])
def test_age_in_a_reply(reply, months):
    assert age_months_from_text(reply, reply=True) == months


def test_the_stated_age_wins_over_the_model_reading():
    class _Backend(RegexBackend):
        def extract(self, raw_text, context=None):
            return {"age_months": 40, "age_group": "adult", "symptoms": ["fever"]}

    assert extract_case("I am 40, I have fever but no cough", _Backend()).age_months == 480


def test_urgent_case_with_nothing_eligible_within_60_km_is_still_routed():
    case = ExtractedCase(raw_symptom_text="x", age_months=480, symptom_tokens=["high_fever"],
                         danger_signs=DangerSigns(convulsions=True))
    result = classify(case)
    night = datetime(2026, 11, 22, 20, 0, tzinfo=timezone.utc)  # 01:30 IST
    dispatch = route(label=result.label, location=(12.0, 77.75), facility_db=build_demo_facility_db(),
                     at=night, case=case, result=result)
    assert not dispatch.no_facility_found and dispatch.facility is not None
    assert dispatch.radius_km_used == 120.0


# --- 2. "not able to drink" is not alcohol history ----------------------------
@pytest.fixture(scope="module")
def faiss():
    pytest.importorskip("faiss")
    pytest.importorskip("sentence_transformers")
    from app.disambiguation import FAISSDisambiguator

    return FAISSDisambiguator()


@pytest.mark.parametrize("phrase", ["not able to drink", "unable to drink", "can't drink", "not drinking",
                                    "drinking eagerly"])
def test_drinking_phrases_never_become_alcohol_history(faiss, phrase):
    assert faiss.raw_dataset_top1(phrase)[0] == "history_of_alcohol_consumption"  # the embedding confusion
    assert faiss.match_dataset_symptom(phrase).matched_category != "history_of_alcohol_consumption"


@pytest.mark.parametrize("phrase", ["history of alcohol consumption", "history_of_alcohol_consumption",
                                    "drinks alcohol daily", "heavy drinker", "drinks beer", "शराब पीता है"])
def test_real_alcohol_history_still_matches(faiss, phrase):
    assert faiss.match_dataset_symptom(phrase).matched_category == "history_of_alcohol_consumption"


def test_adult_not_able_to_drink_gets_no_alcohol_token_through_the_pipeline(faiss):
    from app.agent1_extraction import _apply_disambiguation

    class _Scripted(LLMBackend):
        name = "scripted"

        def extract(self, text, context=None):
            return {"symptoms": ["not able to drink", "vomiting"], "denied_symptoms": [], "age_group": "adult"}

    case = _apply_disambiguation(extract_case("not able to drink, vomiting", _Scripted()), faiss)
    assert "history_of_alcohol_consumption" not in case.symptom_tokens
    assert "vomiting" in case.symptom_tokens


# --- 2b. reading the message (2026-11-23) ---------------------------------------
@pytest.mark.parametrize("phrase", [
    "fits", "had fits", "seizures", "convulsions", "not feeding", "very sleepy", "sleepy", "drowsy",
    "unconscious", "hard to wake", "40", "40 years", "35 saal", "drinks a lot of water", "sharab peeta hai",
])
def test_phrases_that_are_not_dataset_symptoms_get_no_token(faiss, phrase):
    assert faiss.match_dataset_symptom(phrase).matched_category is None


@pytest.mark.parametrize("phrase, token", [
    ("watery eyes", "watering_from_eyes"), ("body ache", "muscle_pain"), ("muscle pain", "muscle_pain"),
    ("khansi", "cough"), ("fever", "high_fever"), ("vomits everything", "vomiting"), ("sir dard", "headache"),
])
def test_real_symptoms_still_match(faiss, phrase, token):
    assert faiss.match_dataset_symptom(phrase).matched_category == token


def test_labelled_sample_accuracy_is_unchanged(faiss):
    from tests.fixtures.symptom_calibration import CALIBRATION_SAMPLE

    correct = sum(faiss.match_dataset_symptom(t).matched_category == want for t, want in CALIBRATION_SAMPLE)
    assert correct == 78  # same as before the 2026-11-23 guard (80 phrases)


def _scripted(symptoms, denied=(), **extra):
    class _Backend(LLMBackend):
        name = "scripted"

        def extract(self, text, context=None):
            return {"symptoms": list(symptoms), "denied_symptoms": list(denied), **extra}

    return _Backend()


@pytest.mark.parametrize("text, signs", [
    ("my baby is not feeding and very sleepy", {"not_able_to_drink_or_breastfeed", "lethargic_or_unconscious"}),
    ("60 year old, had fits today and very high fever", {"convulsions"}),
    ("child vomits everything", {"vomits_everything"}),
    ("he is unconscious", {"lethargic_or_unconscious"}),
    ("no fits, fever", set()),            # a denied danger sign is not set
    ("She is restless, has had no convulsions, and is alert and not lethargic", set()),
    ("child is not vomiting everything", set()),
    ("child not able to drink", {"not_able_to_drink_or_breastfeed"}),
    ("fever and cough", set()),
])
def test_plain_word_danger_signs_are_recorded(text, signs):
    ds = extract_case(text, _scripted([])).danger_signs
    assert {f for f in DANGER_FIELDS if getattr(ds, f) is True} == signs


@pytest.mark.parametrize("text, indrawing", [
    ("my 1 year old has cough and his chest pulls in when he breathes", True),
    ("2 year old girl with cough, the skin below her ribs sucks in with every breath", True),
    ("cough, no chest indrawing", None),
    ("cough and cold", None),
])
def test_chest_indrawing_said_in_plain_words_is_recorded(text, indrawing):
    case = extract_case(text, _scripted(["cough"], age_months=12))
    assert (case.cough.chest_indrawing if case.cough else None) is indrawing
    if indrawing:
        assert classify(case.model_copy(update={"danger_signs": DangerSigns(**{f: False for f in DANGER_FIELDS})})
                        ).condition == "SEVERE_PNEUMONIA_OR_SEVERE_DISEASE"


def test_a_short_denial_is_never_read_as_present(faiss):
    from app.agent1_extraction import _apply_disambiguation

    case = _apply_disambiguation(extract_case("no chest pain", _scripted([], ["chest pain"])), faiss)
    assert "chest_pain" not in case.symptom_tokens and "chest_pain" in case.absent_symptom_tokens


@pytest.mark.parametrize("message, reported, tokens", [
    # the model translated or paraphrased: a real symptom must never be dropped
    ("saans lene mein taklif", ["breathlessness"], ["breathlessness"]),
    ("I have a temperature and my head hurts", ["high fever", "headache"], ["high_fever", "headache"]),
])
def test_a_translated_symptom_is_kept(faiss, message, reported, tokens):
    from app.agent1_extraction import _apply_disambiguation

    assert _apply_disambiguation(extract_case(message, _scripted(reported)), faiss).symptom_tokens == tokens


# --- 2c. follow-up questions and replies (2026-11-23) --------------------------
@pytest.mark.parametrize("reply, expected", [
    ("yes", True), ("haan ji", True), ("ji haan", True), ("sure", True), ("of course", True), ("ok", None),
    ("N/A", None),
    ("aamam", True), ("no", False), ("ji nahi", False), ("nahi ji", False), ("never", False),
    ("not at all", False), ("illai", False), ("no, not really", False), ("1", True), ("0", False),
    ("no idea", None), ("nahi pata", None), ("pata nahi", None), ("no clue", None), ("yes maybe", None),
    ("no maybe", None), ("yes and no", None), ("no... actually yes", None), ("1 week", None), ("maybe", None),
    ("not sure", None), ("I think so", None), ("mujhe nahi pata", None), ("theriyala", None), ("", None),
])
def test_replies_are_never_guessed(reply, expected):
    from app.agent1_extraction import parse_yes_no

    assert parse_yes_no(reply) is expected


def test_the_paper_reply_list_is_still_read_exactly():
    from app.agent1_extraction import parse_yes_no
    from tests.evaluate_robustness import REPLY_VARIANTS

    assert [r for r, e in REPLY_VARIANTS if parse_yes_no(r) != e] == []


def test_an_unclear_reply_is_read_from_its_translation():
    class _Gateway:
        def reply_to_english(self, text):
            return {"वह पी सकता है": "yes, he can drink"}.get(text, text)

    case = ExtractedCase(raw_symptom_text="x", age_months=24, symptom_tokens=["high_fever"])
    case, status = apply_followup_reply(case, [], "danger_sign:not_able_to_drink_or_breastfeed",
                                        "Is the patient able to drink?", "वह पी सकता है", 0, _Gateway())
    assert status == "recorded" and case.danger_signs.not_able_to_drink_or_breastfeed is False


@pytest.mark.parametrize("token, phrased, kept", [
    ("vomiting", "Is vomiting bringing up food or bile?", False),
    ("breathlessness", "Is your breathlessness worse when you're lying down?", False),
    ("rusty_sputum", "Does your cough bring up yellow or green mucus?", False),
    ("chest_pain", "Does the chest pain feel like pressure or tightness?", False),
    ("vomiting", "Are you vomiting?", True),
    ("chest_pain", "Do you have pain or tightness in the chest?", True),
])
def test_a_rephrased_question_must_still_ask_the_chosen_symptom(token, phrased, kept):
    from app.agent1_extraction import generate_followup_question_text
    from app import followup_question_selector as fqs

    class _Backend(RegexBackend):
        def generate_text(self, system_prompt, user_prompt):
            return phrased

    asked = generate_followup_question_text(token, ["A", "B"], {}, _Backend())
    assert asked == (phrased if kept else fqs.template_for(token))


# --- 3. untrusted text is escaped before it is rendered -----------------------
def _md_plain():
    src = (Path(__file__).resolve().parent.parent / "streamlit_app.py").read_text(encoding="utf-8")
    ns = {"re": re}
    for node in ast.parse(src).body:
        if (isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "_MD_SYNTAX") or (
                isinstance(node, ast.FunctionDef) and node.name == "md_plain"):
            exec(compile(ast.Module([node], []), "streamlit_app", "exec"), ns)
    return ns["md_plain"]


def test_md_plain_neutralises_markdown_links_images_and_formatting():
    md_plain = _md_plain()
    out = md_plain("![x](http://evil.example/p.png) [click](http://e) **b** $x$ <b>")
    assert "![" not in out and "](" not in out and "**" not in out and "$x$" not in out
    # every escaped character still reads the same once Markdown removes the backslashes
    assert re.sub(r"\\(.)", r"\1", out) == "![x](http://evil.example/p.png) [click](http://e) **b** $x$ <b>"
    assert md_plain(None) == ""


def test_doctor_report_and_caller_message_are_escaped_in_the_page(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    from app.case_store import CaseStore

    monkeypatch.setattr(CaseStore.__init__, "__defaults__", (str(tmp_path / "cases.sqlite"),))
    monkeypatch.setattr("app.surveillance.state.DEFAULT_STATE_PATH", str(tmp_path / "surv.sqlite"))
    canned = {"symptom": "fever", "age_months": 8,
              "danger_signs": {"not_able_to_drink_or_breastfeed": True, "vomits_everything": False,
                               "convulsions": False, "lethargic_or_unconscious": False}}
    evil = '<img src=x onerror="alert(1)"> ![t](http://evil.example/t.png)'
    app = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
    with patch("app.agent1_extraction.OllamaBackend.extract", return_value=dict(canned)), \
         patch("app.agent1_extraction.OllamaBackend.generate_text", return_value=evil), \
         patch("app.agent1_extraction._apply_disambiguation", side_effect=lambda case, _d: case):
        at = AppTest.from_file(app, default_timeout=120)
        at.session_state["role"] = "Caller"  # signed in (the sign-in form has its own tests)
        at.run()
        at.sidebar.selectbox[0].set_value("Anchetty").run()
        at.text_area[0].set_value("baby 8 months " + evil)
        at.button[0].click().run()
        at.session_state["role"] = "Doctor"  # the handoff report and the message echo are the doctor's
        at.run()
    assert not at.exception, [e.value for e in at.exception]
    md = [m.value for m in at.markdown]
    report = [v for v in md if 'class="report"' in v]
    assert report, "handoff report not rendered"
    assert "<img" not in report[0] and "&lt;img" in report[0]
    # "Message as entered" echoes the caller's text through st.markdown: escaped, so no image loads
    raw_echo = [v for v in md if "evil" in v and 'class="report"' not in v]
    assert raw_echo and all("![t](" not in v for v in raw_echo)
    assert any(r"\!\[t\]\(http://evil\.example/t\.png\)" in v for v in raw_echo)


# --- 4. malformed service responses -------------------------------------------
def _resp(json_value=None, json_error=None):
    r = MagicMock(status_code=200)
    r.raise_for_status.return_value = None
    if json_error is not None:
        r.json.side_effect = json_error
    else:
        r.json.return_value = json_value
    return r


_BAD_OLLAMA = [
    pytest.param(_resp(json_error=ValueError("Expecting value")), id="body-not-json"),
    pytest.param(_resp(["not", "an", "object"]), id="body-is-a-list"),
    pytest.param(_resp({"response": None}), id="response-null"),
    pytest.param(_resp({"response": 42}), id="response-not-text"),
    pytest.param(_resp({"done": True}), id="response-missing"),
]


@pytest.mark.parametrize("resp", _BAD_OLLAMA)
def test_malformed_ollama_reply_is_backend_unavailable(resp):
    with patch("requests.post", return_value=resp):
        with pytest.raises(BackendUnavailable):
            OllamaBackend().extract("fever")
        with pytest.raises(BackendUnavailable):
            OllamaBackend().generate_text("s", "u")


@pytest.mark.parametrize("text", ["[1, 2]", "42", '"just a string"', "no json here"])
def test_ollama_reply_that_is_not_a_json_object_is_backend_unavailable(text):
    with patch("requests.post", return_value=_resp({"response": text})):
        with pytest.raises(BackendUnavailable):
            OllamaBackend().extract("fever")


def test_empty_generated_text_is_backend_unavailable_so_callers_fall_back():
    from app.routing.report import generate_doctor_report

    with patch("requests.post", return_value=_resp({"response": "   "})):
        with pytest.raises(BackendUnavailable):
            OllamaBackend().generate_text("s", "u")
        case = ExtractedCase(raw_symptom_text="fits", age_months=8, danger_signs=DangerSigns(convulsions=True))
        result = classify(case)
        dispatch = route(label=result.label, location="Anchetty", facility_db=build_demo_facility_db(),
                         at=datetime(2026, 11, 22, 6, 0, tzinfo=timezone.utc), case=case, result=result)
        report = generate_doctor_report(case, result, dispatch, OllamaBackend())
    assert report.strip()  # deterministic fallback, not an empty report


@pytest.mark.parametrize("body", [{"choices": []}, {"choices": [{"message": {}}]}, {"error": "x"},
                                  {"choices": [{"message": {"content": None}}]}])
def test_malformed_groq_reply_is_backend_unavailable(body, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    with patch("requests.post", return_value=_resp(body)):
        with pytest.raises(BackendUnavailable):
            GroqBackend().extract("fever")
        with pytest.raises(BackendUnavailable):
            GroqBackend().generate_text("s", "u")


@pytest.mark.parametrize("parsed", [
    ["a", "list"],
    "a string",
    None,
    {"symptoms": 5},
    {"symptoms": [1, None, {"x": 1}]},
    {"denied_symptoms": "fever"},
    {"danger_signs": "yes"},
    {"danger_signs": ["convulsions"]},
    {"cough": "yes"},
    {"age_months": {"nested": 1}},
    {"age_group": ["adult"]},
    {"severity": 3},
])
def test_malformed_extraction_shape_never_raises_an_untyped_error(parsed):
    """Either tolerated into a valid case or a typed ExtractionValidationError
    -- never a TypeError/AttributeError/KeyError out of the pipeline."""
    class _Bad(LLMBackend):
        name = "bad"

        def extract(self, text, context=None):
            return parsed

    try:
        case = extract_case("fever", _Bad())
    except ExtractionValidationError:
        return
    assert isinstance(case, ExtractedCase)
    if not isinstance(parsed, dict):
        pytest.fail("a non-object extraction must be rejected")


_BAD_GOOGLE = [
    pytest.param(_resp(json_error=ValueError("Expecting value")), id="body-not-json"),
    pytest.param(_resp({"data": {}}), id="no-translations"),
    pytest.param(_resp({"data": {"translations": []}}), id="empty-translations"),
    pytest.param(_resp({"data": {"translations": [{"translatedText": None}]}}), id="text-null"),
    pytest.param(_resp({"data": {"translations": "oops"}}), id="translations-not-a-list"),
    pytest.param(_resp(["x"]), id="body-is-a-list"),
]


@pytest.mark.parametrize("resp", _BAD_GOOGLE)
def test_malformed_google_translate_reply_degrades_to_passthrough(resp):
    provider = GoogleTranslateProvider(api_key="fake-key")
    with patch("requests.post", return_value=resp):
        one = provider.translate("बुखार", target_language="en")
        batch = provider.translate_batch(["a", "b"], target_language="hi")
        lang = provider.detect_language("बुखार")
    assert one.translated_text == "बुखार" and one.source_language is None
    assert [r.translated_text for r in batch] == ["a", "b"]
    assert lang is None


def test_google_batch_with_fewer_translations_than_inputs_keeps_every_string():
    provider = GoogleTranslateProvider(api_key="fake-key")
    short = _resp({"data": {"translations": [{"translatedText": "A-hi"}]}})
    with patch("requests.post", return_value=short):
        out = provider.translate_batch(["A", "B", "C"], target_language="hi")
    assert [r.translated_text for r in out] == ["A", "B", "C"]


def test_language_gateway_survives_a_malformed_translate_service():
    provider = GoogleTranslateProvider(api_key="fake-key")
    gw = LanguageGateway(translator=provider)
    with patch("requests.post", return_value=_resp(json_error=ValueError("bad"))):
        assert gw.to_english("बुखार है") == "बुखार है"
        assert gw.from_english_batch(["Go now"]) == ["Go now"]


# --- 5. error handling in the library (2026-11-23) ------------------------------
def test_language_gateway_never_raises_when_the_service_is_down():
    class _Down:
        def detect_language(self, text):
            raise RuntimeError("down")

        def translate(self, text, target_language="en"):
            raise RuntimeError("down")

    gw = LanguageGateway(translator=_Down())
    assert gw.to_english("bukhar hai") == "bukhar hai" and gw.language is None
    assert gw.reply_to_english("haan") == "haan"


def test_any_report_failure_gives_the_plain_report():
    from app.routing.report import generate_doctor_report

    class _Odd(RegexBackend):
        def generate_text(self, system_prompt, user_prompt):
            raise ValueError("unexpected")

    case = ExtractedCase(raw_symptom_text="x", age_months=480, symptom_tokens=["chest_pain"])
    result = classify(case)
    dispatch = route(label=result.label, location="Anchetty", facility_db=build_demo_facility_db(),
                     at=_AT, case=case, result=result)
    assert generate_doctor_report(case, result, dispatch, _Odd())  # the deterministic summary, not an error


def test_a_code_bug_in_extraction_is_not_reported_as_not_understood():
    with patch("app.agent1_extraction._apply_negation_scan", side_effect=NameError("bug")):
        with pytest.raises(NameError):
            extract_case("fever", _scripted(["fever"]))


def test_the_case_store_works_across_threads(tmp_path):
    import threading

    from app.case_store import CaseStore

    store = CaseStore(str(tmp_path / "c.sqlite"))
    case = ExtractedCase(raw_symptom_text="x", age_months=480, symptom_tokens=["chest_pain"], location="Anchetty")
    errors = []
    t = threading.Thread(target=lambda: errors.append(None) if store.record(case, classify(case)) else None)
    t.start()
    t.join()
    assert errors == [None] and store.health_worker_queue()


def test_a_damaged_results_file_is_reported_as_missing_not_read(tmp_path):
    import paper_results

    (tmp_path / "eval_oos_results.json").write_text("{not json", encoding="utf-8")
    assert paper_results.load_sources(tmp_path)["oos"] is None


def test_an_outbound_translation_that_fell_back_to_english_is_noticed():
    provider = GoogleTranslateProvider(api_key="fake-key")
    gw = LanguageGateway(translator=provider)
    gw.language = "hi"
    with patch("requests.post", side_effect=__import__("requests").ConnectionError("down")):
        assert gw.from_english("Go now") == "Go now"
    assert gw.translation_failed

# --- M6: on the child path an unassessed sign is not an absent one (paper §3) ---
_NO_DS = DangerSigns(not_able_to_drink_or_breastfeed=False, vomits_everything=False,
                     convulsions=False, lethargic_or_unconscious=False)


def _child_case(**kw):
    return ExtractedCase(raw_symptom_text="x", age_months=24, danger_signs=_NO_DS, **kw)


def test_m6_child_cough_without_the_in_person_checks_goes_to_the_health_worker():
    from app.agent1_extraction import finalize_after_followup
    from app.schemas import CoughDifficultBreathing, DiarrheaAssessment

    case = _child_case(cough=CoughDifficultBreathing(present=True), diarrhea=DiarrheaAssessment(present=False))
    result = classify(case)
    assert result.label == ClassificationLabel.INCOMPLETE_ASSESSMENT and result.condition == "SIGNS_NOT_ASSESSED"
    assert result.missing_fields == ["chest_indrawing", "stridor_when_calm", "breaths_per_minute"]
    assert next_followup_question(case, result, [], RegexBackend()) is None  # nothing a caller can answer
    final = finalize_after_followup(case, result, [])
    assert final.deferred and final.deferral_reason == "SIGNS_NEED_IN_PERSON_CHECK"


def test_m6_some_dehydration_is_not_final_while_severe_dehydration_is_still_possible():
    from app.schemas import CoughDifficultBreathing, DiarrheaAssessment

    d = DiarrheaAssessment(present=True, restless_or_irritable=True, drinks_eagerly_thirsty=True)
    result = classify(_child_case(cough=CoughDifficultBreathing(present=False), diarrhea=d))
    assert result.condition == "SIGNS_NOT_ASSESSED"
    assert "skin_pinch_goes_back_very_slowly" in result.missing_fields
    assert "some dehydration" in " ".join(result.reasoning).lower().replace("_", " ")


def test_m6_a_child_with_only_fever_is_not_mild_until_cough_and_diarrhoea_are_known():
    from app.schemas import CoughDifficultBreathing, DiarrheaAssessment

    assert classify(_child_case()).missing_fields == ["cough", "diarrhea"]
    told = _child_case(cough=CoughDifficultBreathing(present=False), diarrhea=DiarrheaAssessment(present=False))
    assert classify(told).label == ClassificationLabel.MILD


def test_m6_severe_and_emergency_are_never_held_back_by_unassessed_signs():
    from app.schemas import CoughDifficultBreathing

    severe = classify(_child_case(cough=CoughDifficultBreathing(present=True, chest_indrawing=True)))
    assert severe.label == ClassificationLabel.SEVERE and severe.condition == "SEVERE_PNEUMONIA_OR_SEVERE_DISEASE"
    emergency = classify(ExtractedCase(raw_symptom_text="x", age_months=24, danger_signs=DangerSigns(convulsions=True)))
    assert emergency.label == ClassificationLabel.EMERGENCY


def test_m6_fully_checked_child_keeps_the_chart_result():
    from app.schemas import CoughDifficultBreathing, DiarrheaAssessment

    cough = CoughDifficultBreathing(present=True, breaths_per_minute=30, chest_indrawing=False, stridor_when_calm=False)
    result = classify(_child_case(cough=cough, diarrhea=DiarrheaAssessment(present=False)))
    assert result.label == ClassificationLabel.MILD and result.condition == "COUGH_OR_COLD"
