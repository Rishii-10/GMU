"""UI error handling and translation, exercised headlessly with Streamlit's
AppTest (no browser). The LLM backend is patched, so these need neither Ollama
nor FAISS -- they check what a user SEES when things go wrong:

  * Ollama down  -> a calm message with a next step, never the raw
                    "start `ollama serve`" text or a traceback;
  * any other failure inside the pipeline -> contained, same treatment;
  * an empty message -> a plain prompt;
  * the health-worker view is translated into the caller's language, while the
    doctor view stays English;
  * no use of the deprecated `use_container_width` argument;
  * sign-in: a role and one shared test password; each role sees only its view.
Tests sign in by setting the session's role (the sign-in form has its own tests).
"""
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from app.agent1_extraction import BackendUnavailable  # noqa: E402
from app.integrations.translation import TranslationResult, Translator  # noqa: E402

@pytest.fixture(autouse=True)
def _isolated_stores(tmp_path, monkeypatch):
    """Keep test runs out of the developer's real case log and surveillance
    memory (the page writes to both on every assessment / first load)."""
    from app.case_store import CaseStore

    monkeypatch.setattr(CaseStore.__init__, "__defaults__", (str(tmp_path / "cases.sqlite"),))
    monkeypatch.setattr("app.surveillance.state.DEFAULT_STATE_PATH", str(tmp_path / "surv.sqlite"))


APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
MESSAGE = "My 8 month old baby has a fever and is coughing, not able to drink"


def _start(role: str = "Caller", timeout: int = 120) -> AppTest:
    """The page, signed in as `role`."""
    at = AppTest.from_file(APP, default_timeout=timeout)
    at.session_state["role"] = role
    return at.run()


def _as(at: AppTest, role: str) -> AppTest:
    """Switch role within the same session (the case stays)."""
    at.session_state["role"] = role
    return at.run()


def _run_assess(text: str = MESSAGE, timeout: int = 120) -> AppTest:
    at = _start(timeout=timeout)
    at.text_area[0].set_value(text)
    at.button[0].click().run()
    return at


def _visible_text(at: AppTest) -> str:
    parts = [e.value for e in at.error] + [w.value for w in at.warning] + [i.value for i in at.info]
    parts += [m.value for m in at.markdown] + [c.value for c in at.caption]
    return "\n".join(parts)


def test_backend_down_shows_friendly_message_not_raw_error():
    with patch("app.agent1_extraction.OllamaBackend.extract",
               side_effect=BackendUnavailable("Ollama unreachable at http://localhost:11434: refused")):
        at = _run_assess()
    assert not at.exception, "an unhandled exception reached the page"
    assert at.error, "expected a visible error message"
    headline = at.error[0].value
    assert "not responding" in headline
    assert "press Assess again" in headline
    assert "ollama serve" not in headline.lower()
    assert "unreachable at" not in headline  # the raw exception is only in the collapsed details
    assert "go to the nearest health centre" in headline


def test_offline_assistant_is_flagged_before_the_user_presses_assess():
    import streamlit as st

    st.cache_data.clear()  # the probe result is cached for 10 s across runs
    with patch("requests.get", side_effect=ConnectionError("refused")):
        at = _start()
    assert not at.exception
    assert any("assessment assistant is offline" in w.value for w in at.warning)
    assert any("offline" in m.value for m in at.sidebar.markdown)


def test_unexpected_pipeline_error_is_contained():
    with patch("app.agent1_extraction.extract_case", side_effect=RuntimeError("boom")):
        at = _run_assess()
    assert not at.exception
    assert at.error and "Something went wrong" in at.error[0].value
    assert "boom" not in at.error[0].value


def test_empty_message_asks_for_symptoms():
    at = _start()
    at.button[0].click().run()
    assert not at.exception
    assert any("describe the patient's symptoms" in w.value for w in at.warning)


class _FakeHindi(Translator):
    """Detects Hindi; 'translates' English into Hindi by tagging the string."""

    def detect_language(self, text):
        return "hi"

    def translate(self, text, target_language="en"):
        out = text if target_language == "en" else f"[hi] {text}"
        return TranslationResult(original_text=text, translated_text=out,
                                 source_language="hi", target_language=target_language)


_CANNED = {
    "symptom": "fever and cough",
    "age_months": 8,
    "danger_signs": {"not_able_to_drink_or_breastfeed": True, "vomits_everything": False,
                     "convulsions": False, "lethargic_or_unconscious": False},
}


def test_health_worker_view_is_translated_and_doctor_view_is_not():
    with patch("app.integrations.language_gateway.get_translator", return_value=_FakeHindi()), \
         patch("app.agent1_extraction.OllamaBackend.extract", return_value=dict(_CANNED)), \
         patch("app.agent1_extraction.OllamaBackend.generate_text", side_effect=BackendUnavailable("down")), \
         patch("app.agent1_extraction._apply_disambiguation", side_effect=lambda case, _d: case):
        at = _as(_run_assess(), "Health worker")
        assert not at.exception, [e.value for e in at.exception]
        # health worker: the operational instruction and headings arrive translated
        assert "[hi] Escort the patient or arrange immediate transport" in _visible_text(at)
        at = _as(at, "Doctor")
    assert not at.exception, [e.value for e in at.exception]
    text = _visible_text(at)
    # doctor view: clinical content stays English
    assert "Clinical views are shown in English." in text
    assert "[hi] Clinical" not in text


def test_paper_results_tab_renders():
    at = _start("Doctor")
    assert not at.exception
    text = _visible_text(at)
    assert "Results reported in the paper" in text
    assert "Table 4 · Building the framework one element at a time" in text
    assert not [e.value for e in at.error], [e.value for e in at.error]


# --- every failure path a user can hit (2026-11-23) ----------------------------
import sqlite3  # noqa: E402
from contextlib import ExitStack  # noqa: E402

from app.routing.schemas import DispatchResult  # noqa: E402


class _English(Translator):
    def detect_language(self, text):
        return "en"

    def translate(self, text, target_language="en"):
        return TranslationResult(original_text=text, translated_text=text,
                                 source_language="en", target_language=target_language)


_FITS_NO_AGE = {"symptoms": ["fits"], "danger_signs": {"convulsions": True}}       # EMERGENCY, age asked
_CHILD_CANNOT_DRINK = {"symptoms": ["fever"], "age_months": 24,
                       "danger_signs": {"not_able_to_drink_or_breastfeed": True}}


def _app(stack, canned, *extra, translator=None, role="Caller"):
    """Start the page with the model, matcher and translator patched."""
    import streamlit as st

    st.cache_data.clear()
    for p in (patch("app.integrations.language_gateway.get_translator", return_value=translator or _English()),
              patch("app.agent1_extraction.OllamaBackend.extract",
                    side_effect=canned if callable(canned) else (lambda *a, **k: dict(canned))),
              patch("app.agent1_extraction.OllamaBackend.generate_text", side_effect=BackendUnavailable("down")),
              patch("app.agent1_extraction._apply_disambiguation", side_effect=lambda case, *a, **k: case),
              *extra):
        stack.enter_context(p)
    return _start(role)


def _assess(at, text="message", village=None):
    if village:
        at.sidebar.selectbox[0].set_value(village).run()
    at.text_area[0].set_value(text)
    at.button[0].click().run()
    return at


def _send(at, reply):
    at.text_input(key="followup_reply").set_value(reply)
    [b for b in at.button if b.label == "Send"][0].click().run()
    return at


def test_a_failed_assess_never_leaves_the_previous_patient_on_screen():
    calls = iter([dict(_FITS_NO_AGE), BackendUnavailable("down")])

    def extract(*a, **k):
        nxt = next(calls)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    with ExitStack() as stack:
        at = _assess(_app(stack, extract), "had fits today")
        assert "This is an emergency" in _visible_text(at)
        _assess(at, "another patient")
    assert not at.exception
    assert at.session_state["current"] is None
    assert "This is an emergency" not in _visible_text(at)
    assert "not responding" in at.error[0].value


def test_a_case_log_failure_says_the_case_did_not_reach_the_queue():
    with ExitStack() as stack:
        at = _assess(_app(stack, _FITS_NO_AGE,
                          patch("app.case_store.CaseStore.record", side_effect=sqlite3.OperationalError("locked"))))
    assert not at.exception
    assert any("NOT reached the health worker's queue" in e.value for e in at.error)
    assert "Your case has been passed to your health worker" not in _visible_text(at)


def test_a_routing_crash_is_contained_and_gives_the_ambulance_number():
    with ExitStack() as stack:
        at = _assess(_app(stack, _FITS_NO_AGE,
                          patch("app.routing.router.required_services", side_effect=RuntimeError("bug"))),
                     village="Anchetty")
    assert not at.exception
    assert any("call the ambulance (108)" in w.value for w in at.warning)


def test_an_emergency_with_no_facility_gives_the_ambulance_number():
    none = DispatchResult(urgency="EMERGENCY", no_facility_found=True, reasoning=["nothing in range"])
    with ExitStack() as stack:
        at = _assess(_app(stack, _FITS_NO_AGE, patch("app.routing.router.route", return_value=none)),
                     village="Anchetty")
    assert not at.exception
    assert any("No hospital that can treat this was found nearby" in w.value and "108" in w.value
               for w in at.warning)


def test_a_follow_up_failure_hands_the_case_to_the_health_worker():
    with ExitStack() as stack:
        at = _assess(_app(stack, _FITS_NO_AGE,
                          patch("app.agent1_extraction.next_followup_question", side_effect=RuntimeError("bug"))))
    assert not at.exception
    result = at.session_state["current"]["result"]
    assert result.label.value == "EMERGENCY"            # never lowered
    assert result.deferred and result.deferral_reason == "FOLLOWUP_INTERRUPTED"


def test_a_reply_that_fails_is_not_recorded_twice():
    from app.rules_engine import classify as real

    calls = {"n": 0}

    def flaky(case):
        calls["n"] += 1
        if calls["n"] == 2:  # the first reply
            raise RuntimeError("bug")
        return real(case)

    with ExitStack() as stack:
        at = _assess(_app(stack, _FITS_NO_AGE, patch("app.rules_engine.classify", side_effect=flaky)))
        assert at.session_state["adaptive"]["pending_token"] == "age_months"
        _send(at, "40 years")
        assert any("We could not process your reply" in e.value for e in at.error)
        assert at.session_state["adaptive"]["trail"] == []
        _send(at, "40 years")
    adp = at.session_state["adaptive"]
    assert [t["token"] for t in adp["trail"]] == ["age_months"]
    assert [m for r, m in adp["chat"] if r == "user"] == ["40 years"]
    assert at.session_state["current"]["case"].age_months == 480


def test_the_age_answer_reroutes_the_same_case():
    with ExitStack() as stack:
        at = _assess(_app(stack, _FITS_NO_AGE), "had fits today", village="Anchetty")
        assert at.session_state["current"]["dispatch"].facility is not None  # EMERGENCY, routed
        _send(at, "3 weeks")
    cur = at.session_state["current"]
    assert cur["result"].condition == "YOUNG_INFANT_NO_VALIDATED_RULESET"   # paper §3
    assert cur["dispatch"] is None and cur["result"].deferred


def test_a_translation_failure_shows_english_and_says_so():
    class _Broken(_English):
        def detect_language(self, text):
            return "hi"

        def translate(self, text, target_language="en"):
            if target_language != "en":
                raise RuntimeError("translator down")
            return super().translate(text, target_language)

    with ExitStack() as stack:
        at = _assess(_app(stack, _FITS_NO_AGE, translator=_Broken()))
    assert not at.exception
    assert any("could not be translated" in c.value for c in at.caption)


def test_a_translation_outage_does_not_block_the_assessment():
    class _Down(_English):
        def detect_language(self, text):
            raise RuntimeError("translator down")

    with ExitStack() as stack:
        at = _assess(_app(stack, _FITS_NO_AGE, translator=_Down()))
    assert not at.exception and at.session_state["current"] is not None


def test_surveillance_failure_is_reported_once_and_not_rerun_on_every_update():
    with ExitStack() as stack:
        run = stack.enter_context(patch("app.surveillance.agent.SurveillanceAgent.run",
                                        side_effect=RuntimeError("bug")))
        at = _app(stack, _FITS_NO_AGE, role="Official")
        assert any("Surveillance could not be run" in e.value for e in at.error)
        at.run()
    assert not at.exception
    live_runs = [c for c in run.call_args_list if c.kwargs.get("is_demonstration") is False]
    assert len(live_runs) == 1  # the Official tab's live run (the Paper tab runs its own demo)
    assert any("could not be run last time" in w.value for w in at.warning)


def test_danger_signs_are_shown_the_right_way_round_and_child_cases_get_no_adult_guesses():
    with ExitStack() as stack:
        at = _as(_assess(_app(stack, _CHILD_CANNOT_DRINK), "my 2 year old cannot drink", village="Anchetty"),
                 "Health worker")
    assert not at.exception
    text = _visible_text(at)
    assert "Able to drink / breastfeed?" not in text
    html = next(m.value for m in at.markdown if "Unable to drink / breastfeed" in m.value)
    assert html.index("pill-yes") > html.index("Unable to drink / breastfeed")  # a child who cannot drink: Yes
    assert "Conditions considered" not in text                                   # adult model: context only
    at = _as(at, "Doctor")
    assert any(m.label == "Priority score" and m.value == "10 / 10" for m in at.metric)


def test_deprecated_use_container_width_is_not_used():
    src = Path(APP).read_text(encoding="utf-8")
    # No call site passes it: only the version-aware STRETCH helper names it
    # (as a dict key, plus one explanatory comment).
    assert "use_container_width=" not in src
    assert src.count('"use_container_width"') == 1


# --- sign-in (2026-11-24): a role + one shared test password ----------------------
def test_the_page_asks_for_sign_in_and_shows_nothing_else(monkeypatch):
    monkeypatch.setenv("APP_LOGIN_PASSWORD", "pw-test")
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert [b.label for b in at.button] == ["Sign in"]
    assert not at.text_area and not at.tabs


def test_a_wrong_password_is_refused_and_the_right_one_opens_only_that_role(monkeypatch):
    monkeypatch.setenv("APP_LOGIN_PASSWORD", "pw-test")
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.selectbox[0].set_value("Official")
    at.text_input[0].set_value("wrong")
    at.button[0].click().run()
    assert "role" not in at.session_state
    assert any("password is not right" in e.value for e in at.error)
    at.text_input[0].set_value("pw-test")
    at.button[0].click().run()
    assert at.session_state["role"] == "Official"
    assert [t.label for t in at.tabs][:3] == ["Official", "Paper results", "Evaluation"]
    assert not at.text_area  # only the caller sends a message


def test_sign_in_without_a_configured_password_says_how_to_set_it(monkeypatch):
    monkeypatch.setenv("APP_LOGIN_PASSWORD", "")
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert any("APP_LOGIN_PASSWORD" in e.value for e in at.error)
    assert not at.button


ROLE_VIEWS = {"Caller", "Health worker", "Doctor", "Official", "Paper results", "Evaluation"}


@pytest.mark.parametrize("role, tabs", [
    ("Caller", ["Caller"]),
    ("Health worker", ["Health worker", "Paper results", "Evaluation"]),
    ("Doctor", ["Doctor", "Paper results", "Evaluation"]),
])
def test_each_role_sees_only_its_own_views(role, tabs):
    at = _start(role)
    assert not at.exception
    labels = [t.label for t in at.tabs]  # includes each view's own sub-tabs
    assert [t for t in labels if t in ROLE_VIEWS] == tabs
    assert not ({"Caller", "Health worker", "Doctor", "Official"} - set(tabs)) & set(labels)
    assert bool(at.text_area) is (role == "Caller")


def test_switch_role_keeps_the_case_for_the_next_role():
    with ExitStack() as stack:
        at = _assess(_app(stack, _FITS_NO_AGE), "had fits today")
        [b for b in at.sidebar.button if b.label == "Switch role"][0].click().run()
        assert "role" not in at.session_state and "Sign in" in [b.label for b in at.button]
        at = _as(at, "Doctor")
    assert not at.exception
    assert at.session_state["current"]["result"].label.value == "EMERGENCY"
    assert "No case in this session yet" not in _visible_text(at)


# --- real routing and SMS: SERVICES_MODE=real and configured (2026-11-24/25) -----
@pytest.fixture
def real_mode(monkeypatch):
    monkeypatch.setenv("SERVICES_MODE", "real")


def _seen_provider(monkeypatch):
    import streamlit as st

    seen = {}

    def fake_route(*a, **k):
        seen["provider"] = k.get("routing_provider")
        return DispatchResult(urgency="EMERGENCY", no_facility_found=True, reasoning=["x"])

    st.cache_resource.clear()
    with ExitStack() as stack:
        at = _assess(_app(stack, _FITS_NO_AGE, patch("app.routing.router.route", side_effect=fake_route)),
                     village="Anchetty")
    st.cache_resource.clear()
    return seen["provider"], at


def test_demo_mode_never_uses_the_real_services_even_with_keys(monkeypatch, tmp_path):
    monkeypatch.setenv("SERVICES_MODE", "demo")
    for k in ("ORS_API_KEY", "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER"):
        monkeypatch.setenv(k, "fake")
    monkeypatch.setenv("SURVEILLANCE_ROSTER_FILE", str(tmp_path / "c.json"))
    provider, at = _seen_provider(monkeypatch)
    assert provider is None
    assert any("Services: <b>demo</b>" in m.value for m in at.sidebar.markdown)
    from app.integrations.messaging import MockProvider

    at = _start("Official")
    assert isinstance(at.session_state["surv_agent_live"].tools.messenger, MockProvider)
    assert any("(demo services)" in c.value for c in at.caption)


def test_real_mode_names_the_missing_settings(monkeypatch, real_mode):
    for k in ("ORS_API_KEY", "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER",
              "SURVEILLANCE_ROSTER_FILE"):
        monkeypatch.setenv(k, "")
    at = _start()
    assert not at.exception
    warn = [w.value for w in at.sidebar.warning]
    assert warn and "ORS_API_KEY" in warn[0] and "SURVEILLANCE_ROSTER_FILE" in warn[0]


def test_road_routing_is_used_when_its_key_is_set(monkeypatch, real_mode):
    from app.integrations.geo import ORSProvider

    monkeypatch.setenv("ORS_API_KEY", "fake-ors-key")
    provider, _ = _seen_provider(monkeypatch)
    assert isinstance(provider, ORSProvider)


def test_live_alerts_use_sms_only_with_the_keys_and_a_real_contact_list(monkeypatch, tmp_path, real_mode):
    import json

    from app.integrations.messaging import MockProvider, TwilioProvider

    for k in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER"):
        monkeypatch.setenv(k, "fake")
    monkeypatch.delenv("SURVEILLANCE_ROSTER_FILE", raising=False)
    at = _start("Official")
    assert isinstance(at.session_state["surv_agent_live"].tools.messenger, MockProvider)  # no contact list
    assert any("recorded here, not sent" in c.value for c in at.caption)

    f = tmp_path / "contacts.json"
    f.write_text(json.dumps({"villages": {"Anchetty": [{"name": "A", "role": "asha", "phone": "+15550001111"}]}}),
                 encoding="utf-8")
    monkeypatch.setenv("SURVEILLANCE_ROSTER_FILE", str(f))
    at = _start("Official")
    assert not at.exception
    assert isinstance(at.session_state["surv_agent_live"].tools.messenger, TwilioProvider)
    assert any("sent by SMS" in c.value for c in at.caption)
    if "surv_agent_demo" in at.session_state:  # never real texts from the demonstration stream
        assert isinstance(at.session_state["surv_agent_demo"].tools.messenger, MockProvider)


def test_a_bad_contact_list_falls_back_to_recording_and_says_so(monkeypatch, tmp_path, real_mode):
    for k in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER"):
        monkeypatch.setenv(k, "fake")
    monkeypatch.setenv("SURVEILLANCE_ROSTER_FILE", str(tmp_path / "missing.json"))
    at = _start("Official")
    assert not at.exception
    assert any("SMS could not be switched on" in w.value for w in at.warning)
    assert any("recorded here, not sent" in c.value for c in at.caption)
