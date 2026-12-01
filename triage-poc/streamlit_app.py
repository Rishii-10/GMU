"""Streamlit frontend for the triage pipeline.

Text in -> app.agent1_extraction.extract_case() -> rules classification out
-> (EMERGENCY/SEVERE only) app.routing.router.route() +
app.routing.report.generate_doctor_report() for a clinician handoff.
No new pipeline logic lives here; this is a display layer over the existing
modules (app/agent1_extraction.py, app/rules_engine.py, app/routing/).

The same case is shown the way each person in the workflow needs to see it
(caller, health worker, doctor, official), computed once and cached in
st.session_state so switching views never re-runs extraction or the LLM
report generator.

Run with:
    streamlit run streamlit_app.py
"""
import hmac
import html
import logging
import os
import re
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Load a local .env (repo root or triage-poc/) so opt-in provider keys like
# GOOGLE_TRANSLATE_API_KEY are picked up without exporting them by hand.
# Optional: if python-dotenv isn't installed, real env vars still work.
try:
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True) or None)
except ImportError:
    pass

import streamlit as st

if sys.platform == "win32":
    # On Windows, importing torch (pulled in by sentence-transformers for the
    # symptom matcher) AFTER the other scientific libraries are loaded can fail
    # with "WinError 1114 ... c10.dll". Loading it first avoids that. Best
    # effort: if it still fails, the first Assess reports it as an error.
    try:
        import sentence_transformers  # noqa: F401
    except Exception:  # noqa: BLE001
        pass

from app.agent1_extraction import (
    AGE_FOLLOWUP_TOKEN,
    BackendUnavailable,
    ExtractionValidationError,
    OllamaBackend,
    DEFERRAL_REASONS,
    _apply_disambiguation,
    apply_followup_reply,
    extract_case,
    finalize_after_followup,
    next_followup_question,
    question_for_incomplete_result,
)
from app.case_store import CaseStore
from app.rules_engine import classify as rules_classify
from app.integrations.language_gateway import LanguageGateway
from app.routing.demo_facilities import VILLAGES, build_demo_facility_db
from app.routing.report import generate_doctor_report
from app.routing.router import required_services, route, urgency_for_label
from app.routing.schemas import DispatchResult
from app.surveillance.agent import SurveillanceAgent
from app.surveillance.analytics import weekly_trend
from app.surveillance.demo_stream import generate_demo_stream
from app.surveillance.ingest import from_case_store
from app.surveillance.state import DEFAULT_STATE_PATH, SurveillanceState
from app.prioritization import priority_for
from app.schemas import AgeGroup, ClassificationLabel, ClassificationResult, ExtractedCase

import paper_results  # noqa: E402  (triage-poc/paper_results.py: the paper's numbers + their sources)

log = logging.getLogger("triage.ui")

st.set_page_config(page_title="Rural Health Triage", page_icon="🩺", layout="wide")

# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def _version_tuple(v: str) -> tuple:
    out = []
    for part in v.split(".")[:2]:
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


# Streamlit replaced the `use_container_width` argument with `width="stretch"` and is
# removing the old argument. Pick whichever the installed version understands
# so the app runs warning-free on both sides of that change.
STRETCH = (
    {"width": "stretch"} if _version_tuple(st.__version__) >= (1, 49) else {"use_container_width": True}
)


def esc(value) -> str:
    """HTML-escape anything that is interpolated into a raw-HTML block."""
    return html.escape("" if value is None else str(value))


_MD_SYNTAX = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$])")


def md_plain(value) -> str:
    """Backslash-escape Markdown syntax in untrusted text (what the caller
    typed, model output) shown through st.markdown, so it reads exactly as
    written: no links, images, formatting or maths."""
    return _MD_SYNTAX.sub(r"\\\1", "" if value is None else str(value))


def _t(gw: LanguageGateway | None, s):
    """Translate one outbound English string into the caregiver's language.

    No-op when gw is None or the language is English/undetected. Results are
    memoised on the gateway so a re-run (every click re-runs the page) never
    pays for the same translation twice, and a translation failure falls back
    to the English text instead of breaking the page."""
    if gw is None or not s:
        return s
    cache = gw.__dict__.setdefault("_ui_cache", {})
    if s not in cache:
        try:
            cache[s] = gw.from_english(s)
        except Exception as exc:  # noqa: BLE001 - never block the UI on translation
            log.warning("translation failed, showing English: %s", exc)
            gw.__dict__["_ui_translation_failed"] = True  # the caller view says so
            cache[s] = s
    return cache[s]


def _prefetch(gw: LanguageGateway | None, strings) -> None:
    """Translate every not-yet-cached string in ONE round trip."""
    if gw is None:
        return
    cache = gw.__dict__.setdefault("_ui_cache", {})
    todo = [s for s in dict.fromkeys(strings) if s and s not in cache]
    if not todo:
        return
    try:
        cache.update(zip(todo, gw.from_english_batch(todo)))
    except Exception as exc:  # noqa: BLE001 - _t() falls back per string
        log.warning("batch translation failed, translating one by one: %s", exc)


def _tb(gw: LanguageGateway | None, items):
    """Batch form of _t() for a list of strings."""
    items = list(items)
    _prefetch(gw, items)
    return [_t(gw, s) for s in items]


# ---------------------------------------------------------------------------
# Friendly errors
#
# Every failure a user can hit is turned into a short, calm message with a next
# step. The raw exception goes to the log and, collapsed, to a "technical
# details" expander for whoever is supporting the demo -- never into the
# headline.
# ---------------------------------------------------------------------------
_URGENT_HINT = "If the patient is seriously unwell, do not wait: go to the nearest health centre."


def friendly_error(exc: BaseException) -> tuple[str, str]:
    """(headline, what-to-do-next) for an exception."""
    if isinstance(exc, BackendUnavailable):
        return (
            "The assessment assistant is not responding",
            "This is usually temporary. Wait a few seconds and press Assess again. "
            "Your message has been kept. " + _URGENT_HINT,
        )
    if isinstance(exc, ExtractionValidationError):
        return (
            "We could not understand that message",
            "Please describe the symptoms again in a little more detail - who is unwell, "
            "their age, and what is wrong.",
        )
    name = type(exc).__name__
    if "Timeout" in name or "Connection" in name:
        return (
            "A connection problem interrupted the assessment",
            "Check the connection and try again. " + _URGENT_HINT,
        )
    if isinstance(exc, (ImportError, OSError)):
        # e.g. the symptom matcher's model files or libraries failed to load:
        # retrying cannot help until the app is fixed and restarted.
        return (
            "The assessment service could not start",
            "This needs the person who runs this app: it must be fixed and restarted, and pressing Assess "
            "again will not help. " + _URGENT_HINT,
        )
    return (
        "Something went wrong",
        "Please try again. If it keeps happening, ask your health worker for help. " + _URGENT_HINT,
    )


def show_error(exc: BaseException, *, headline: str | None = None, hint: str | None = None) -> None:
    """Render one exception as a friendly message (details collapsed)."""
    log.warning("UI error: %s: %s", type(exc).__name__, exc, exc_info=exc)
    h, tip = friendly_error(exc)
    st.error(f"**{headline or h}**\n\n{hint or tip}")
    with st.expander("Technical details"):
        st.code(f"{type(exc).__name__}: {exc}", language=None)


@contextmanager
def guarded(section: str):
    """Contain a failure to one section of the page. Streamlit's own control
    flow (st.rerun / st.stop) is BaseException-based and passes through."""
    try:
        yield
    except Exception as exc:  # noqa: BLE001
        show_error(
            exc,
            headline=f"{section} could not be displayed",
            hint="The rest of the page is unaffected. Press Assess again, or reload the page.",
        )


# ---------------------------------------------------------------------------
# Style
#
# One palette drives both the CSS below and the Python colour tables further
# down, so the two can't drift apart. Foregrounds sit on BG/SURFACE at >= 4.5:1
# and each severity foreground is paired with a dark tint of its own hue.
# ---------------------------------------------------------------------------
BG          = "#0E1117"   # app background
SURFACE     = "#151A21"   # cards, panels
SURFACE_2   = "#1B222B"   # nested / raised surfaces
BORDER      = "#2A323C"   # hairlines
BORDER_2    = "#3A4553"   # stronger dividers
TRACK       = "#3B4552"   # empty portion of a bar
TEXT        = "#E6EDF3"   # body text
TEXT_DIM    = "#9AA7B4"   # labels, captions
PRIMARY     = "#5AA9FF"   # accent (links, bars, buttons)
PRIMARY_HOV = "#7CBCFF"
PRIMARY_BG  = "#13222F"   # accent tint background
ON_ACCENT   = "#0B1017"   # text drawn on top of a bright accent fill

# Severity hues: (foreground, tinted background)
C_EMERGENCY = ("#FF7B72", "#2E1416")
C_SEVERE    = ("#FFA657", "#2E1E10")
C_MODERATE  = ("#E3C25F", "#2B2510")
C_MILD      = ("#56D364", "#10251A")
C_NEUTRAL   = ("#B4C0CC", "#20262E")

st.markdown(
    f"""
    <style>
    .stApp {{ background-color: {BG}; color: {TEXT}; }}
    html, body, [class*="css"] {{
        font-family: -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        font-size: 16px; color: {TEXT};
    }}
    .block-container {{ max-width: 1180px; padding: 2rem 2rem 4rem 2rem; }}
    h1, h2, h3, h4, h5, h6 {{ color: {TEXT}; font-weight: 600; letter-spacing: -0.005em; }}
    a, a:visited {{ color: {PRIMARY}; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    hr {{ border-color: {BORDER}; margin: 1.4rem 0; }}
    code {{ color: {PRIMARY}; background-color: {SURFACE_2}; }}

    /* Hide Streamlit's own toolbar/footer -- this is a product, not a notebook.
       The header stays (it carries the sidebar toggle). */
    #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
    [data-testid="stStatusWidget"] {{ display: none !important; visibility: hidden; }}
    header[data-testid="stHeader"] {{ background: transparent; }}

    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] * {{ color: {TEXT}; font-weight: 500; }}
    [data-testid="stJson"], pre {{ background-color: {SURFACE_2}; color: {TEXT}; }}

    /* Alerts: a dark tint per kind so light text never lands on a light fill. */
    [data-testid="stAlertContainer"] {{ color: {TEXT}; border-radius: 8px; border: 1px solid {BORDER}; }}
    [data-testid="stAlertContainer"] > div {{ background: transparent; }}
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{
        background-color: {PRIMARY_BG}; color: {TEXT};
    }}
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{
        background-color: {C_MILD[1]}; color: {C_MILD[0]}; border-color: {C_MILD[0]}55;
    }}
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{
        background-color: {C_MODERATE[1]}; color: {C_MODERATE[0]}; border-color: {C_MODERATE[0]}55;
    }}
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{
        background-color: {C_EMERGENCY[1]}; color: {C_EMERGENCY[0]}; border-color: {C_EMERGENCY[0]}55;
    }}
    [data-testid^="stAlertContent"] {{ background: transparent !important; }}

    section[data-testid="stSidebar"] {{
        background-color: {SURFACE}; border-right: 1px solid {BORDER};
    }}
    section[data-testid="stSidebar"] * {{ color: {TEXT}; }}
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{
        color: {TEXT_DIM} !important; font-size: 13.5px;
    }}
    [data-testid="stMetric"] {{
        background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 8px;
        padding: 0.7rem 0.9rem;
    }}
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {{ color: {TEXT_DIM}; font-size: 13px; }}
    [data-testid="stMetricValue"] {{ color: {TEXT}; font-size: 1.5rem; font-weight: 600; }}

    .stTextArea textarea, .stTextInput input, .stNumberInput input {{
        font-size: 16px; color: {TEXT}; background-color: {SURFACE};
        border: 1px solid {BORDER}; border-radius: 8px;
    }}
    .stTextArea textarea::placeholder, .stTextInput input::placeholder {{ color: {TEXT_DIM}; }}
    [data-baseweb="select"] > div {{
        background-color: {SURFACE}; border-color: {BORDER}; color: {TEXT}; border-radius: 8px;
    }}
    [data-baseweb="popover"] li {{ background-color: {SURFACE}; color: {TEXT}; }}

    .stButton button, .stFormSubmitButton button {{
        font-size: 15px; font-weight: 600; padding: 0.5rem 1.4rem;
        background-color: {PRIMARY}; color: {ON_ACCENT}; border: none; border-radius: 8px;
    }}
    .stButton button:hover, .stFormSubmitButton button:hover {{
        background-color: {PRIMARY_HOV}; color: {ON_ACCENT};
    }}

    .stTabs [data-baseweb="tab-list"] {{ gap: 0.4rem; border-bottom: 1px solid {BORDER}; }}
    .stTabs [data-baseweb="tab"] {{
        font-size: 15px; font-weight: 500; padding: 0.55rem 0.9rem; color: {TEXT_DIM};
    }}
    .stTabs [aria-selected="true"] {{ color: {PRIMARY}; }}

    [data-testid="stExpander"] {{
        border: 1px solid {BORDER}; border-radius: 8px; background-color: {SURFACE};
    }}
    [data-testid="stExpander"] summary {{ color: {TEXT}; font-weight: 500; }}
    [data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 10px; }}

    /* ---- app header ---- */
    .app-head {{ padding-bottom: 0.9rem; margin-bottom: 1rem; border-bottom: 1px solid {BORDER}; }}
    .app-title {{ font-size: 1.65rem; font-weight: 650; letter-spacing: -0.01em; }}
    .app-sub {{ color: {TEXT_DIM}; font-size: 15px; margin-top: 2px; }}

    /* ---- section headings ---- */
    .sec {{ font-size: 1.02rem; font-weight: 600; margin: 1.5rem 0 0.25rem 0; }}
    .sec-sub {{ color: {TEXT_DIM}; font-size: 13.5px; margin-bottom: 0.7rem; }}

    /* ---- triage status strip ---- */
    .status {{
        padding: 0.95rem 1.2rem; border-radius: 10px; margin: 0.4rem 0 1rem 0;
        border: 1px solid; border-left-width: 6px;
    }}
    .status .k {{ font-size: 11.5px; letter-spacing: 0.09em; text-transform: uppercase; opacity: 0.85; }}
    .status .v {{ font-size: 1.45rem; font-weight: 650; line-height: 1.25; }}
    .status .s {{ font-size: 15px; margin-top: 2px; opacity: 0.92; }}
    .status.lg {{ padding: 1.3rem 1.5rem; }}
    .status.lg .v {{ font-size: 1.85rem; }}
    .status.lg .s {{ font-size: 17px; }}

    /* ---- surfaces ---- */
    .card {{
        border: 1px solid {BORDER}; border-radius: 10px; padding: 0.85rem 1.1rem;
        margin-bottom: 0.6rem; background-color: {SURFACE};
    }}
    .card .t {{ font-weight: 600; }}
    .card .m {{ color: {TEXT_DIM}; font-size: 14px; }}
    .action {{
        border: 1px solid {BORDER}; border-left: 5px solid {PRIMARY}; border-radius: 8px;
        padding: 0.9rem 1.1rem; margin: 0 0 1rem 0; background-color: {PRIMARY_BG};
        font-size: 17px; font-weight: 500;
    }}
    .chip {{
        display: inline-block; padding: 0.1rem 0.65rem; margin: 0.15rem 0.35rem 0.15rem 0;
        border-radius: 999px; background-color: {SURFACE_2}; color: {TEXT};
        border: 1px solid {BORDER_2}; font-size: 13.5px; font-weight: 500;
    }}
    .pill-yes {{ color: {C_EMERGENCY[0]}; font-weight: 650; }}
    .pill-no {{ color: {C_MILD[0]}; font-weight: 600; }}
    .pill-na {{ color: {TEXT_DIM}; }}

    .kv-grid {{
        display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
        gap: 0.9rem 1.6rem; margin: 0.4rem 0 0.8rem 0;
    }}
    .kv-l {{ color: {TEXT_DIM}; font-size: 12px; letter-spacing: 0.05em; text-transform: uppercase; }}
    .kv-v {{ font-size: 16px; color: {TEXT}; margin-top: 1px; }}

    .facility {{
        border: 1px solid {BORDER}; border-radius: 10px; padding: 1rem 1.2rem;
        background-color: {SURFACE}; margin-bottom: 0.7rem;
    }}
    .facility .n {{ font-size: 1.15rem; font-weight: 600; }}
    .facility .ty {{ color: {TEXT_DIM}; font-size: 14px; margin-bottom: 0.5rem; }}
    .facility .row {{ display: flex; flex-wrap: wrap; gap: 0.4rem 1.6rem; font-size: 15px; }}
    .facility.lg .n {{ font-size: 1.35rem; }}
    .facility.lg .row {{ font-size: 17px; }}

    .report {{
        border: 1px solid {BORDER}; border-left: 5px solid {PRIMARY}; border-radius: 8px;
        padding: 1rem 1.2rem; background-color: {SURFACE_2}; line-height: 1.6;
    }}
    .step {{ padding: 0.4rem 0; border-bottom: 1px solid {BORDER}; font-size: 15px; }}
    .check {{
        padding: 0.5rem 0.9rem; margin-bottom: 0.4rem; border-radius: 6px;
        background-color: {SURFACE}; border: 1px solid {BORDER}; font-size: 15.5px;
    }}
    .hist {{ font-size: 13.5px; padding: 0.25rem 0; border-bottom: 1px solid {BORDER}; }}
    .hist .tm {{ color: {TEXT_DIM}; }}
    .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px; }}

    table {{ color: {TEXT}; }}
    .ptable {{ width: 100%; border-collapse: collapse; font-size: 14.5px; margin: 0.3rem 0 0.6rem 0; }}
    .ptable th {{ text-align: left; color: {TEXT_DIM}; font-weight: 500; border-bottom: 1px solid {BORDER_2};
                  padding: 6px 8px; }}
    .ptable td {{ border-bottom: 1px solid {BORDER}; padding: 6px 8px; vertical-align: top; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Display tables
# ---------------------------------------------------------------------------
LABEL_DISPLAY = {
    ClassificationLabel.EMERGENCY: ("Emergency", *C_EMERGENCY),
    ClassificationLabel.SEVERE: ("Severe", *C_SEVERE),
    ClassificationLabel.MODERATE: ("Moderate", *C_MODERATE),
    ClassificationLabel.MILD: ("Mild", *C_MILD),
    ClassificationLabel.INCOMPLETE_ASSESSMENT: ("More information needed", *C_NEUTRAL),
}

# Plain-language message for the caller/caregiver -- no clinical jargon.
CALLER_MESSAGE = {
    ClassificationLabel.EMERGENCY: ("This is an emergency", "Go to the hospital or health centre right now."),
    ClassificationLabel.SEVERE: ("Please see a doctor today", "This needs a doctor's attention soon."),
    ClassificationLabel.MODERATE: ("Please visit a health worker soon", "Not an emergency, but do not ignore it."),
    ClassificationLabel.MILD: ("You can care for this at home", "Follow the advice below and watch for changes."),
    ClassificationLabel.INCOMPLETE_ASSESSMENT: ("We need a little more information", "Please answer the question below."),
}

# Health worker's operational instruction per label -- phrasing only, derived
# directly from the label the rules engine already computed (no new
# clinical judgement invented here).
ASHA_ACTION = {
    ClassificationLabel.EMERGENCY: "Escort the patient or arrange immediate transport to the referral facility below. Do not wait.",
    ClassificationLabel.SEVERE: "Arrange transport to a facility today. This needs a doctor's assessment soon.",
    ClassificationLabel.MODERATE: "Advise home care using the precautions below. Follow up within 2-3 days, sooner if it worsens.",
    ClassificationLabel.MILD: "Home care is appropriate. Share the precautions below and explain when to come back.",
    ClassificationLabel.INCOMPLETE_ASSESSMENT: "Go back to the caregiver and ask the missing question below before deciding.",
}
# A deferred case has no question left for the caregiver: the health worker finishes it.
ASHA_ACTION_DEFERRED = "See the patient in person and finish the assessment yourself."

MISSING_FIELD_LABELS = {
    "not_able_to_drink_or_breastfeed": "Able to drink / breastfeed?",
    "vomits_everything": "Vomiting everything?",
    "convulsions": "Any convulsions / fits?",
    "lethargic_or_unconscious": "Unusually sleepy or unconscious?",
    "symptom_tokens": "What is the main symptom?",
    "cough": "Cough or difficult breathing?",
    "diarrhea": "Diarrhoea / loose motions?",
    "breaths_per_minute": "Breathing rate (count in person)",
    "chest_indrawing": "Chest indrawing (check in person)",
    "stridor_when_calm": "Stridor when calm (check in person)",
    "sunken_eyes": "Sunken eyes?",
    "drinks_poorly_or_not_able": "Drinks poorly?",
    "drinks_eagerly_thirsty": "Drinks eagerly / thirsty?",
    "restless_or_irritable": "Restless or irritable?",
    "skin_pinch_goes_back_slowly": "Skin pinch goes back slowly (check in person)",
    "skin_pinch_goes_back_very_slowly": "Skin pinch goes back very slowly (check in person)",
}

# Exam-only fields a health worker (unlike a remote caregiver) can actually
# check in person -- (block attribute, field attribute, human instruction).
EXAM_ONLY_CHECKS = [
    ("cough", "breaths_per_minute", "Count the breathing rate (breaths per minute)."),
    ("cough", "chest_indrawing", "Check for chest indrawing (skin pulling in with each breath)."),
    ("cough", "stridor_when_calm", "Listen for stridor (harsh noisy breathing) while the patient is calm."),
    ("diarrhea", "skin_pinch_goes_back_slowly", "Do a skin pinch test for dehydration."),
]

DANGER_SIGN_FIELDS = (
    ("Unable to drink / breastfeed", "not_able_to_drink_or_breastfeed"),  # Yes = the danger sign is present
    ("Vomits everything", "vomits_everything"),
    ("Convulsions", "convulsions"),
    ("Lethargic / unconscious", "lethargic_or_unconscious"),
)

_NO_CASE = "Enter a patient message above and press **Assess** to populate this view."

URGENCY_DISPLAY = {"EMERGENCY": "Emergency referral", "URGENT": "Urgent referral"}


def pill(value, gw=None) -> str:
    if value is True:
        return f'<span class="pill-yes">{esc(_t(gw, "Yes"))}</span>'
    if value is False:
        return f'<span class="pill-no">{esc(_t(gw, "No"))}</span>'
    return f'<span class="pill-na">{esc(_t(gw, "Not assessed"))}</span>'


def chips(items, empty: str = "none") -> str:
    items = list(items or [])
    if not items:
        return f'<span class="pill-na">{esc(empty)}</span>'
    return "".join(f'<span class="chip">{esc(i)}</span>' for i in items)


def kv_grid(pairs) -> None:
    """Label/value pairs as one responsive grid. Values are trusted HTML
    (callers escape user-derived text with esc())."""
    cells = "".join(
        f'<div><div class="kv-l">{esc(label)}</div><div class="kv-v">{value}</div></div>'
        for label, value in pairs
    )
    st.markdown(f'<div class="kv-grid">{cells}</div>', unsafe_allow_html=True)


def section(title: str, sub: str | None = None) -> None:
    st.markdown(
        f'<div class="sec">{esc(title)}</div>' + (f'<div class="sec-sub">{esc(sub)}</div>' if sub else ""),
        unsafe_allow_html=True,
    )


def numbered_steps(lines) -> None:
    st.markdown(
        "".join(f'<div class="step">{i}. {esc(line)}</div>' for i, line in enumerate(lines, start=1)),
        unsafe_allow_html=True,
    )


def exam_only_checklist(case: ExtractedCase) -> list[str]:
    """Exam-only fields still unassessed -- things only an in-person health
    worker can check (the reason these fields exist, per app/schemas.py)."""
    items = []
    for block_name, field_name, instruction in EXAM_ONLY_CHECKS:
        block = getattr(case, block_name, None)
        if block is not None and getattr(block, field_name) is None:
            items.append(instruction)
    return items


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
@st.cache_data(ttl=10, show_spinner=False)
def assistant_online() -> bool:
    """Cheap reachability probe for the local LLM, cached for 10 s so it never
    slows a re-run. Used only to show status and warn early -- the real
    request is still attempted (and handled) when the user presses Assess."""
    import requests

    try:
        return requests.get(f"{OllamaBackend().host}/api/tags", timeout=1.0).ok
    except Exception:  # noqa: BLE001
        return False


if "history" not in st.session_state:
    st.session_state.history = []
if "current" not in st.session_state:
    st.session_state.current = None
# Adaptive follow-up loop state (post-classification CP gate)
# Keys: case, trail, pending_question, pending_token, chat, unclear
if "adaptive" not in st.session_state:
    st.session_state.adaptive = None
# A failed/rejected Assess leaves a message here until the next Assess, so it
# survives the re-run a tab click causes.
if "notice" not in st.session_state:
    st.session_state.notice = None

# ---------------------------------------------------------------------------
# Sign-in (test only): pick a role; one password shared by every role,
# APP_LOGIN_PASSWORD in .env. Each role sees only its own view.
# ---------------------------------------------------------------------------
ROLE_TABS = {
    "Caller": ["Caller"],
    "Health worker": ["Health worker", "Paper results", "Evaluation"],
    "Doctor": ["Doctor", "Paper results", "Evaluation"],
    "Official": ["Official", "Paper results", "Evaluation"],
}


def real_services_on() -> bool:
    """SERVICES_MODE in .env: "demo" (default: offline road estimate, SMS recorded
    only) or "real" (OpenRouteService routing + Twilio SMS). Restart the app after
    changing it."""
    return os.environ.get("SERVICES_MODE", "demo").strip().lower() == "real"


def real_services_missing() -> list[str]:
    """In real mode, the settings still missing (each falls back to the demo version)."""
    if not real_services_on():
        return []
    need = ["ORS_API_KEY", "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER",
            "SURVEILLANCE_ROSTER_FILE"]
    return [n for n in need if not os.environ.get(n, "").strip()]


def render_login() -> None:
    st.markdown('<div class="app-head"><div class="app-title">Rural Health Triage</div>'
                '<div class="app-sub">Sign in to continue.</div></div>', unsafe_allow_html=True)
    expected = os.environ.get("APP_LOGIN_PASSWORD", "")
    if not expected:
        st.error("Sign-in is not set up yet: add APP_LOGIN_PASSWORD to the .env file, then reload the page.")
        return
    with st.form("login_form"):
        role = st.selectbox("Role", list(ROLE_TABS))
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        if hmac.compare_digest(password.encode("utf-8"), expected.encode("utf-8")):
            st.session_state.role = role
            st.rerun()
        st.error("That password is not right. Please try again.")


if st.session_state.get("role") not in ROLE_TABS:
    render_login()
    st.stop()
_role = st.session_state.role
if _role != "Caller":
    _NO_CASE = ("No case in this session yet. A case appears here after the caller sends a message "
                "(use Switch role to sign in as the caller); every saved case is in the health worker's queue.")

with st.sidebar:
    st.markdown('<div class="app-title" style="font-size:1.2rem;">Rural Health Triage</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-sub" style="margin-bottom:1rem;">Assessment and referral support</div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="hist" style="border:none;">Signed in as <b>{esc(_role)}</b></div>',
                unsafe_allow_html=True)
    if st.button("Switch role", key="switch_role",
                 help="Sign in as another role. The case from this session stays on screen for that role."):
        st.session_state.pop("role", None)
        st.rerun()

    village_choice = st.selectbox(
        "Patient village",
        ["Not specified"] + list(VILLAGES.keys()),
        index=0,
        help="Used when the case is an emergency or severe, to find and route to a nearby facility.",
    )

    _online = assistant_online()
    _dot = C_MILD[0] if _online else C_EMERGENCY[0]
    st.markdown(
        f'<div class="hist" style="border:none;"><span class="dot" style="background:{_dot};"></span>'
        f'Assessment assistant: <b>{"online" if _online else "offline"}</b></div>',
        unsafe_allow_html=True,
    )
    if not _online:
        st.caption("Assessments cannot run until the assistant is back online.")
    if real_services_on():
        st.markdown('<div class="hist" style="border:none;">Services: <b>real</b> (road routing, SMS)</div>',
                    unsafe_allow_html=True)
        if real_services_missing():
            st.warning("Real services are on, but these settings are missing from .env, so their demo "
                       "version is used: " + ", ".join(real_services_missing()))
    else:
        st.markdown('<div class="hist" style="border:none;">Services: <b>demo</b> '
                    "(travel times estimated, SMS recorded only)</div>", unsafe_allow_html=True)

    if st.session_state.history:
        with st.expander(f"Recent assessments ({len(st.session_state.history)})"):
            for h in reversed(st.session_state.history[-15:]):
                st.markdown(
                    f'<div class="hist"><span class="tm">{esc(h["time"])}</span> &nbsp;<b>{esc(h["label"])}</b>'
                    f' &nbsp;{esc(h["text"][:40])}</div>',
                    unsafe_allow_html=True,
                )

    with st.expander("Facility network"):
        st.caption("Sample facilities for demonstration (Denkanikottai / Hosur area).")
        try:
            for f in build_demo_facility_db().all_facilities():
                caps = []
                if f.has_emergency_care:
                    caps.append("emergency care")
                if f.has_doctor_24hr:
                    caps.append("24-hour doctor")
                if f.has_blood_bank:
                    caps.append("blood bank")
                st.markdown(
                    f'<div class="hist"><b>{esc(f.name)}</b> ({esc(f.facility_type.value)})'
                    f'<br><span class="tm">{esc(", ".join(caps) or "basic care")}</span></div>',
                    unsafe_allow_html=True,
                )
        except Exception:  # noqa: BLE001
            st.caption("The facility list is unavailable right now.")

# ---------------------------------------------------------------------------
# Header + input
# ---------------------------------------------------------------------------
_ROLE_SUB = {
    "Caller": "Describe the patient in plain language.",
    "Health worker": "The current case and your case queue.",
    "Doctor": "The handoff for the current case.",
    "Official": "Outbreak surveillance across the villages.",
}
st.markdown(
    '<div class="app-head"><div class="app-title">Rural Health Triage</div>'
    f'<div class="app-sub">{esc(_ROLE_SUB[_role])}</div></div>',
    unsafe_allow_html=True,
)

text, assess_clicked = "", False
if _role == "Caller":
    with st.container(border=True):
        text = st.text_area(
            "Patient or caregiver message",
            height=110,
            placeholder="e.g. My 8 month old baby has a fever and is coughing a lot, breathing fast, not able to drink",
        )
        st.caption("English, Hindi or Hinglish. Include the patient's age, the symptoms and how long they have lasted.")
        assess_clicked = st.button("Assess", type="primary")

if not _online and _role == "Caller":
    st.warning(
        "The assessment assistant is offline right now, so a new assessment may not work. "
        "You can still review earlier results below. If the patient is seriously unwell, go to the "
        "nearest health centre."
    )


def render_notice() -> None:
    """Show (and keep showing) the outcome of the last Assess when it failed."""
    n = st.session_state.notice
    if not n:
        return
    if n["kind"] == "warning":
        st.warning(n["message"])
        return
    st.error(f"**{n['headline']}**\n\n{n['hint']}")
    if n.get("detail"):
        with st.expander("Technical details"):
            st.code(n["detail"], language=None)


# ---------------------------------------------------------------------------
# Shared rendering helpers
# ---------------------------------------------------------------------------
def render_status(result: ClassificationResult, *, gw=None, caller: bool = False) -> None:
    """The triage-level strip. `caller=True` uses the plain-language wording."""
    label_text, fg, bg = LABEL_DISPLAY[result.label]
    if caller:
        headline, sub = CALLER_MESSAGE[result.label]
        if result.deferred and result.label == ClassificationLabel.INCOMPLETE_ASSESSMENT:
            sub = "Your health worker will contact you."  # no question is left to answer
        kicker, value, subline = _t(gw, "Your result"), _t(gw, headline), _t(gw, sub)
    else:
        kicker, value = _t(gw, "Triage level"), _t(gw, label_text)
        subline = result.condition.replace("_", " ").title() if result.condition else ""
        if result.emergency_result is not None and result.emergency_result.override_triggered:
            # the danger sign set the level; the condition is kept for context
            subline = "General danger sign" + (f" · {subline}" if subline and subline != "General Danger Sign" else "")
    st.markdown(
        f'<div class="status{" lg" if caller else ""}" style="color:{fg}; background-color:{bg}; border-color:{fg};">'
        f'<div class="k">{esc(kicker)}</div><div class="v">{esc(value)}</div>'
        + (f'<div class="s">{esc(subline)}</div>' if subline else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def render_facility_card(dispatch: DispatchResult, big: bool = False, gw=None) -> None:
    f, r = dispatch.facility, dispatch.route
    urgency = URGENCY_DISPLAY.get(dispatch.urgency, str(dispatch.urgency).title())
    st.markdown(
        f'<div class="facility{" lg" if big else ""}">'
        f'<span class="chip" style="background-color:{C_SEVERE[1]}; color:{C_SEVERE[0]}; border-color:{C_SEVERE[0]};">'
        f"{esc(_t(gw, urgency))}</span>"
        f'<div class="n">{esc(f.name)}</div><div class="ty">{esc(f.facility_type.value)}</div>'
        f'<div class="row"><span>{esc(_t(gw, "Phone"))}: {esc(f.phone or _t(gw, "not on file"))}</span>'
        f'<span>{esc(_t(gw, "Distance"))}: {esc(r.road_distance_km)} km</span>'
        f'<span>{esc(_t(gw, "Travel time"))}: {esc(r.eta_minutes)} min</span>'
        f'<a href="{esc(r.maps_link)}" target="_blank" rel="noopener">{esc(_t(gw, "Get directions"))}</a></div></div>',
        unsafe_allow_html=True,
    )
    if big:
        return
    if dispatch.unmet_services:
        st.warning(
            f"{_t(gw, 'No reachable facility offers')}: {', '.join(dispatch.unmet_services)}. "
            + _t(gw, "The patient is sent to the fastest facility that can take this urgency.")
        )
    if dispatch.alternatives:
        with st.expander(_t(gw, "Facilities compared (fastest first)")):
            if dispatch.required_services:
                st.caption(f"{_t(gw, 'Needed for this case')}: {', '.join(dispatch.required_services)}")
            st.dataframe(dispatch.alternatives, hide_index=True, **STRETCH)
            if r.provider == "mock_haversine":
                st.caption("Travel times are estimates from straight-line distance.")


def render_danger_signs(case: ExtractedCase, gw=None) -> None:
    ds = case.danger_signs
    kv_grid([(_t(gw, label), pill(getattr(ds, attr), gw)) for label, attr in DANGER_SIGN_FIELDS])


def render_reasoning(result: ClassificationResult, collapsed: bool = False) -> None:
    def _body():
        st.caption("One entry per rule that fired, in the order it was evaluated.")
        numbered_steps(result.reasoning)
        if result.label == ClassificationLabel.INCOMPLETE_ASSESSMENT and result.missing_fields:
            st.markdown("**Still need to know**")
            for field in result.missing_fields:
                st.markdown(f"- {MISSING_FIELD_LABELS.get(field, field.replace('_', ' '))}")
            next_q = question_for_incomplete_result(result)
            if next_q:
                st.info(f"**Still to ask the caregiver:** {next_q}")

    if collapsed:
        with st.expander("Why this result"):
            _body()
    else:
        section("Why this result")
        _body()


def render_candidates(result: ClassificationResult, full: bool = True, gw=None) -> None:
    if not result.candidates:
        return
    section(_t(gw, "Conditions considered"))
    if result.probable_disease:
        st.markdown(f"**{_t(gw, 'Most likely')}:** {result.probable_disease}")
    for c in result.candidates[: (5 if full else 3)]:
        st.markdown(
            f'<div class="card"><span class="t">{esc(c.name)}</span> '
            f'<span class="m">&nbsp;likelihood {c.score:.0%}</span></div>',
            unsafe_allow_html=True,
        )
        if full:
            left, right = st.columns(2)
            with left:
                st.caption("Matched symptoms")
                st.markdown(chips(c.matched_symptoms), unsafe_allow_html=True)
            with right:
                if c.precautions:
                    st.caption("Suggested precautions")
                    for p in c.precautions:
                        st.markdown(f"- {p}")


def adult_model_applies(case: ExtractedCase) -> bool:
    """The adult disease model sets the decision only from 5 years up (paper
    §4.2: children 2-59 months take the IMNCI path, not the classifier). Its
    guesses and precautions are not shown to the roles on a child's case."""
    if case.age_months is not None:
        return case.age_months >= 60
    return case.age_group not in (AgeGroup.INFANT, AgeGroup.CHILD)


def render_home_care(result: ClassificationResult, gw=None) -> None:
    if result.label not in (ClassificationLabel.MILD, ClassificationLabel.MODERATE):
        return
    if not result.candidates or not result.candidates[0].precautions:
        return
    section(_t(gw, "Home care guidance"), _t(gw, "No facility referral is needed. Advise the caregiver directly."))
    for p in _tb(gw, list(result.candidates[0].precautions)):
        st.markdown(f"- {p}")


def render_case_details(case: ExtractedCase) -> None:
    age = (
        f"{case.age_months} months"
        if case.age_months is not None
        else (case.age_group.value if case.age_group is not None else "not stated")
    )
    section("Patient report")
    kv_grid([
        ("Reported symptom", esc(case.symptom or "—")),
        ("Duration", esc(case.duration or "not stated")),
        ("Severity (as stated)", esc(case.severity.value)),
        ("Age", esc(age)),
        ("Location (as stated)", esc(case.location or "not stated")),
        ("Language", esc(case.language or "unknown")),
    ])
    if case.notes:
        kv_grid([("Notes", esc(case.notes))])

    if case.symptom_tokens:
        st.caption("Symptoms reported present")
        st.markdown(chips(case.symptom_tokens), unsafe_allow_html=True)
    if case.denied_symptoms or case.absent_symptom_tokens:
        st.caption("Symptoms explicitly denied")
        st.markdown(chips(case.absent_symptom_tokens or case.denied_symptoms), unsafe_allow_html=True)
        st.caption("Denied symptoms count as evidence against a condition. Symptoms never mentioned "
                   "are left unknown, not assumed absent.")

    with st.expander("Message as entered"):
        st.markdown(md_plain(case.raw_symptom_text))

    section("General danger signs")
    render_danger_signs(case)

    if case.cough is not None:
        c = case.cough
        section("Cough / difficult breathing")
        kv_grid([
            ("Present", pill(c.present)),
            ("Duration (days)", esc(c.duration_days if c.duration_days is not None else "—")),
            ("Chest indrawing", pill(c.chest_indrawing)),
            ("Stridor when calm", pill(c.stridor_when_calm)),
        ])

    if case.diarrhea is not None:
        d = case.diarrhea
        section("Diarrhea / dehydration")
        kv_grid([
            ("Present", pill(d.present)),
            ("Duration (days)", esc(d.duration_days if d.duration_days is not None else "—")),
            ("Blood in stool", pill(d.blood_in_stool)),
            ("Restless / irritable", pill(d.restless_or_irritable)),
            ("Sunken eyes", pill(d.sunken_eyes)),
            ("Drinks eagerly / thirsty", pill(d.drinks_eagerly_thirsty)),
        ])

    meta = [("Recorded at (UTC)", esc(case.extracted_at.strftime("%Y-%m-%d %H:%M:%S")))]
    if case.disambiguation_confidence is not None:
        meta.append(("Symptom-matching confidence", f"{case.disambiguation_confidence:.0%}"))
    section("Record")
    kv_grid(meta)
    with st.expander("Full record (JSON)"):
        st.json(case.model_dump(mode="json"))


# ---------------------------------------------------------------------------
# Adaptive follow-up helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _get_disambiguator():
    """Maps the caller's words onto dataset symptom tokens (FAISS). Built once."""
    from app.disambiguation import FAISSDisambiguator

    return FAISSDisambiguator()


def _get_case_store() -> CaseStore:
    """Persistent case log (SQLite): a fresh handle per call.

    Not cached: Streamlit runs each re-run on its own thread and a sqlite3
    connection may only be used on the thread that created it, so a process-wide
    cached store failed on every re-run after the first ("SQLite objects created
    in a thread can only be used in that same thread"), which silently emptied
    the case queue, the case log and the live surveillance feed. Opening the
    small local file again is cheap.

    PRIVACY: CaseStore stores the area, tokens, label and a SHA-256 hash of
    the message -- never the raw patient text. See app/case_store.py.
    """
    return CaseStore()


def _log_case(cur: dict, trail: list | None = None, final: bool = False) -> None:
    """Write (or update by case_id) this case in the case log, which is also
    the health worker's queue. Logging never breaks triage: a failure sets
    `log_failed`, the Caller and Health worker views say plainly that the case
    did NOT reach the queue, and the write is retried on the next page update."""
    try:
        case = cur["case"]
        if not case.location and village_choice != "Not specified":
            case = case.model_copy(update={"location": village_choice})
        cur["case_id"] = _get_case_store().record(
            case, cur["result"], trail=trail, case_id=cur.get("case_id"), final=final
        )
        cur["log_failed"] = False
        st.session_state.pop("surveillance_report", None)  # the Official view re-reads the case log
    except Exception as exc:  # noqa: BLE001
        log.warning("case log write failed: %s", exc, exc_info=exc)
        cur["log_failed"] = True


_LOG_FAILED = ("This case could not be saved, so it has NOT reached the health worker's queue. "
               "Contact the health worker directly. Saving is retried automatically.")


def _ask_next(adp: dict, backend, gw) -> None:
    """Pick the next follow-up question (if any) and add it to the chat. When
    there is none, the exchange has ended: finalize the result (DEFERRED when
    unresolved) and write the FINAL decision over the initial one in the case log."""
    cur = st.session_state.current
    nxt = next_followup_question(adp["case"], cur["result"], adp["trail"], backend)
    adp["unclear"] = 0
    if nxt is None:
        adp["pending_token"] = adp["pending_question"] = None
        cur["result"] = finalize_after_followup(adp["case"], cur["result"], adp["trail"])
        _log_case(cur, adp["trail"], final=True)
        return
    adp["pending_token"], adp["pending_question"] = nxt
    adp["chat"].append(("bot", _t(gw, nxt[1])))  # translated for the caller


def _ask_next_safely(adp: dict, backend, gw) -> None:
    """_ask_next() that degrades to 'your health worker will follow up' instead
    of leaving the caller on an error. The label already on screen stays (it is
    never lowered), and the case is finalized so it reaches the review queue."""
    try:
        _ask_next(adp, backend, gw)
    except Exception as exc:  # noqa: BLE001
        log.warning("follow-up question failed: %s", exc, exc_info=exc)
        adp["pending_token"] = adp["pending_question"] = None
        adp["chat"].append((
            "bot",
            _t(gw, "We could not load the next question just now. Your health worker will follow up with you. "
                   "If the patient gets worse, go to the nearest health centre."),
        ))
        try:
            cur = st.session_state.current
            result = finalize_after_followup(adp["case"], cur["result"], adp["trail"])
            if not result.deferred:  # the caller was just told the health worker will follow up
                result = result.model_copy(update={"deferred": True, "deferral_reason": "FOLLOWUP_INTERRUPTED"})
            cur["result"] = result
            _log_case(cur, adp["trail"], final=True)
        except Exception as exc2:  # noqa: BLE001
            log.warning("finalizing after a failed follow-up also failed: %s", exc2, exc_info=exc2)


def _start_adaptive(case, backend, gw) -> None:
    """Begin the follow-up conversation after the first classification."""
    adp = {"case": case, "trail": [], "pending_token": None, "pending_question": None,
           "chat": [], "unclear": 0}
    st.session_state.adaptive = adp
    _ask_next_safely(adp, backend, gw)


def _answer_adaptive(text: str, backend) -> None:
    """Handle ONE incoming reply (like one SMS). Only the reply text arrives;
    the earlier message, answers and state are kept here on our side. An
    unclear reply gets the SAME question again; a second unclear reply leaves
    that question unanswered (no evidence) and the exchange moves on."""
    adp = st.session_state.adaptive
    cur = st.session_state.current
    gw = cur.get("gw")
    # Work on a copy of the trail and commit only once the reply is fully
    # processed, so a failure (and the advised re-send) never records it twice.
    trail = list(adp["trail"])
    case, status = apply_followup_reply(
        adp["case"], trail, adp["pending_token"], adp["pending_question"], text, adp.get("unclear", 0), gw
    )
    result = rules_classify(case) if status != "reask" else None
    adp["chat"].append(("user", text))
    if status == "reask":
        adp["unclear"] = adp.get("unclear", 0) + 1
        sorry = ("Sorry, I did not understand. " if adp["pending_token"] == AGE_FOLLOWUP_TOKEN
                 else "Sorry, I did not understand. Please reply yes or no: ")
        adp["chat"].append(("bot", _t(gw, sorry) + _t(gw, adp["pending_question"])))
        return
    if status == "unanswered":
        adp["chat"].append(("bot", _t(gw, "Okay, we will leave that one for your health worker.")))
    adp["trail"], adp["case"] = trail, case
    cur.update(case=case, result=result)  # in place: keeps gw/dispatch
    _ask_next_safely(adp, backend, gw)


# ---------------------------------------------------------------------------
# Dispatch / report -- cached in session_state so switching views never
# re-runs routing or re-calls the LLM report generator.
# ---------------------------------------------------------------------------
def facility_state(cur: dict) -> str:
    """not_needed | no_village | error | pending | none_found | ok"""
    if urgency_for_label(cur["result"].label) is None:
        return "not_needed"
    if village_choice == "Not specified":
        return "no_village"
    if cur.get("routing_error"):
        return "error"
    dispatch = cur.get("dispatch")
    if dispatch is None:
        return "pending"
    return "none_found" if dispatch.no_facility_found else "ok"


@st.cache_resource(show_spinner=False)
def routing_provider():
    """OpenRouteService road routing in real mode (SERVICES_MODE=real) with
    ORS_API_KEY set, else None (the offline straight-line estimate). ORSProvider
    itself falls back to that estimate on any request failure, and says so in
    the route's provider."""
    if not real_services_on():
        return None
    try:
        from app.integrations.geo import ORSProvider

        return ORSProvider()
    except ValueError:
        return None


def ensure_dispatch_and_report(cur: dict, backend) -> None:
    result: ClassificationResult = cur["result"]
    case: ExtractedCase = cur["case"]
    urgency = urgency_for_label(result.label)

    if urgency is None or village_choice == "Not specified":
        cur.update(dispatch=None, report=None, dispatch_key=None, routing_error=False, report_error=False)
        return

    try:
        cache_key = (village_choice, result.label.value, result.condition,
                     tuple(required_services(case, result, result.label)))
        if cur.get("dispatch_key") == cache_key:
            return  # already computed for this village/label combo
        cur.update(dispatch=None, report=None, dispatch_key=cache_key, routing_error=False, report_error=False)
        dispatch = route(
            label=result.label,
            location=village_choice,
            facility_db=build_demo_facility_db(),
            routing_provider=routing_provider(),
            at=datetime.now(timezone.utc),
            case_id=cur.get("case_id") or case.case_id,
            case=case,
            result=result,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("routing failed: %s", exc, exc_info=exc)
        cur.update(routing_error=True, dispatch_key=None)  # retried on the next page update
        return
    cur["dispatch"] = dispatch
    if dispatch.no_facility_found:
        return
    try:
        with st.spinner("Preparing the handoff report..."):
            # Doctor-facing -- kept in English regardless of the caregiver's
            # language. generate_doctor_report() already falls back to a plain
            # deterministic summary when the LLM is unreachable.
            cur["report"] = generate_doctor_report(case, result, dispatch, backend)
    except Exception as exc:  # noqa: BLE001
        log.warning("report generation failed: %s", exc, exc_info=exc)
        cur["report_error"] = True


# ---------------------------------------------------------------------------
# Caller / caregiver view
# ---------------------------------------------------------------------------
def no_facility_message(label: ClassificationLabel, state: str) -> str:
    """What to do when routing failed ("error") or found nothing ("none_found").
    An emergency always gets the ambulance number."""
    if label == ClassificationLabel.EMERGENCY:
        first = ("We could not work out the right hospital just now." if state == "error"
                 else "No hospital that can treat this was found nearby.")
        return first + " This is an emergency: call the ambulance (108) now, or go to the nearest hospital."
    first = ("We could not work out the right health centre just now." if state == "error"
             else "No open health centre was found nearby.")
    return first + " Go to the nearest health centre today, or call your health worker. If the patient gets worse, call 108."


def render_caller_view(cur: dict) -> None:
    result: ClassificationResult = cur["result"]
    gw: LanguageGateway | None = cur.get("gw")
    _prefetch(gw, [t for pair in CALLER_MESSAGE.values() for t in pair] + [
        "Your result", "Where to go", "What you should do", "Please answer this", "A few more questions",
        "Phone", "Distance", "Travel time", "Get directions", "not on file", "Emergency referral",
        "Urgent referral", "Your reply", "Send",
    ])
    render_status(result, gw=gw, caller=True)
    if gw is not None and (gw.__dict__.get("_ui_translation_failed") or getattr(gw, "translation_failed", False)):
        st.caption("Some of this page could not be translated and is shown in English.")

    state = facility_state(cur)
    if state == "ok":
        section(_t(gw, "Where to go"))
        render_facility_card(cur["dispatch"], big=True, gw=gw)
    elif state == "no_village":
        st.info(_t(gw, "Pick the patient's village in the sidebar to see the nearest facility and directions."))
    elif state in ("error", "none_found"):
        st.warning(_t(gw, no_facility_message(result.label, state)))

    if cur.get("log_failed"):
        st.error(_t(gw, _LOG_FAILED))

    if (result.label in (ClassificationLabel.MILD, ClassificationLabel.MODERATE)
            and result.candidates and result.candidates[0].precautions and adult_model_applies(cur["case"])):
        section(_t(gw, "What you should do"))
        for p in _tb(gw, list(result.candidates[0].precautions)):
            st.markdown(f"- {p}")

    if result.deferred and not cur.get("log_failed"):
        st.info(_t(gw, "Your case has been passed to your health worker, who will contact you. "
                       "If the patient gets worse, go to the nearest health centre."))

    adp = st.session_state.adaptive
    if result.label == ClassificationLabel.INCOMPLETE_ASSESSMENT and not (adp or {}).get("pending_token"):
        next_q = question_for_incomplete_result(result)
        if next_q and not result.deferred:  # once handed to the health worker, nothing is asked here
            section(_t(gw, "Please answer this"))
            st.info(_t(gw, next_q))
            st.caption(_t(gw, "Add the answer to your message above and press Assess again."))

    if adp and adp["chat"]:
        section(_t(gw, "A few more questions"))
        for role, msg in adp["chat"]:
            with st.chat_message("assistant" if role == "bot" else "user"):
                st.markdown(md_plain(msg))
        if adp["pending_token"]:
            with st.form("followup_reply_form", clear_on_submit=True):
                reply = st.text_input(_t(gw, "Your reply"), key="followup_reply")
                sent = st.form_submit_button(_t(gw, "Send"))
            if sent and reply.strip():
                try:
                    _answer_adaptive(reply.strip(), OllamaBackend())
                except Exception as exc:  # noqa: BLE001
                    show_error(
                        exc,
                        headline=_t(gw, "We could not process your reply"),
                        hint=_t(gw, "Please send it again. If the patient is seriously unwell, go to the "
                                    "nearest health centre."),
                    )
                else:
                    st.rerun()


# ---------------------------------------------------------------------------
# Health worker view
# ---------------------------------------------------------------------------
def _asha_static_strings() -> list[str]:
    return (
        [v[0] for v in LABEL_DISPLAY.values()]
        + list(ASHA_ACTION.values())
        + [c[2] for c in EXAM_ONLY_CHECKS]
        + [label for label, _ in DANGER_SIGN_FIELDS]
        + ["Triage level", "Yes", "No", "Not assessed", "Checks to do in person",
           "These cannot be assessed by text: only a health worker on site can check them.",
           "Danger signs reported so far", "Referral facility", "Conditions considered", "Most likely",
           "Home care guidance", "No facility referral is needed. Advise the caregiver directly.",
           "Phone", "Distance", "Travel time", "Get directions", "not on file", "Emergency referral",
           "Urgent referral", "Facilities compared (fastest first)", "Needed for this case",
           "No reachable facility offers", "The patient is sent to the fastest facility that can take this urgency.",
           "Pick the patient's village in the sidebar to get a referral facility.",
           _LOG_FAILED,
           "Deferred to you: needs your assessment", "Label carried while you review",
           "Conditions still possible", "Still to check", "Questions already asked", ASHA_ACTION_DEFERRED,
           "none", "unanswered", "(never lowered by deferring)"]
        + list(DEFERRAL_REASONS.values())
        + list(MISSING_FIELD_LABELS.values())
    )


def render_deferred_handoff(cur: dict, gw=None) -> None:
    """What the health worker sees for a case the system deferred to them."""
    result: ClassificationResult = cur["result"]
    adp = st.session_state.adaptive or {}
    section(_t(gw, "Deferred to you: needs your assessment"))
    st.warning(_t(gw, DEFERRAL_REASONS.get(result.deferral_reason or "", "The system could not finish this assessment.")))
    left, right = st.columns(2)
    with left:
        pairs = [(_t(gw, "Label carried while you review"),
                  f'{esc(_t(gw, LABEL_DISPLAY[result.label][0]))} {esc(_t(gw, "(never lowered by deferring)"))}')]
        if result.prediction_set:
            pairs.append((_t(gw, "Conditions still possible"), chips(list(result.prediction_set))))
        if result.missing_fields:
            pairs.append((_t(gw, "Still to check"),
                          chips([_t(gw, MISSING_FIELD_LABELS.get(f, f)) for f in result.missing_fields])))
        kv_grid(pairs)
    with right:
        st.caption(_t(gw, "Questions already asked"))
        trail = adp.get("trail") or []
        if not trail:
            st.markdown(f'<span class="pill-na">{esc(_t(gw, "none"))}</span>', unsafe_allow_html=True)
        for t in trail:
            ans = _t(gw, "unanswered") if t.get("unanswered") else t.get("answer")
            st.markdown(f"- {md_plain(t['question'])} → **{md_plain(ans)}**")


def render_health_worker_queue(gw=None) -> None:
    """Open cases for the health worker, in priority order (app.prioritization)."""
    section(
        "Case queue",
        "Most urgent first: by level, then by priority score, then by waiting time. Cases the system could "
        "not assess are listed as needing review, above moderate: 'could not tell' is never treated as routine.",
    )
    try:
        store = _get_case_store()
        area = None if village_choice == "Not specified" else village_choice
        queue = store.health_worker_queue(area=area)
    except Exception as exc:  # noqa: BLE001
        log.warning("queue load failed: %s", exc, exc_info=exc)
        st.warning("The case queue could not be loaded right now. Reload the page or try again shortly.")
        return
    if not queue:
        st.info("No open cases" + (f" for {area}." if area else "."))
        return
    rows = [{
        "level": str(r["queue_tier"]).replace("_", " ").title(),
        "needs your review": (str(r.get("deferral_reason") or "yes").replace("_", " ").capitalize()
                              if r.get("deferred") else ""),
        "priority score": r.get("emergency_score"),
        "ESI": r.get("esi_level"),
        "village": r["area"],
        "condition": r.get("probable_disease") or r.get("condition") or "—",
        # paper §4.3: the health worker sees the conditions still possible and the questions already asked
        "conditions still possible": ", ".join(r.get("prediction_set") or []),
        "questions asked": "; ".join(
            f"{t.get('question')} → {'unanswered' if t.get('unanswered') else t.get('answer')}"
            for t in (r.get("followup_trail") or [])),
        "waiting since (UTC)": (r["recorded_at"] or "")[:19].replace("T", " "),
        "status": "complete" if r.get("is_final") else "in progress",
        "case ref": r["case_id"][:8],
    } for r in queue]
    st.dataframe(rows, hide_index=True, **STRETCH)
    ids = {r["case_id"][:8]: r["case_id"] for r in queue}
    with st.form("mark_reviewed_form", clear_on_submit=True):
        pick = st.selectbox("Mark a case as reviewed", list(ids), help="Pick the case reference from the table.")
        note = st.text_input("Note (optional)")
        submitted = st.form_submit_button("Mark reviewed")
    if submitted:
        try:
            store.mark_reviewed(ids[pick], note or None)
        except Exception as exc:  # noqa: BLE001
            show_error(exc, headline="The case could not be marked as reviewed", hint="Please try again.")
        else:
            st.rerun()


def render_asha_view(cur: dict | None) -> None:
    gw = cur.get("gw") if cur else None
    _prefetch(gw, _asha_static_strings())
    t_case, t_queue = st.tabs([_t(gw, "Current case"), _t(gw, "Case queue")])

    with t_case:
        with guarded("The case view"):
            if not cur:
                st.info(_NO_CASE)
            else:
                _render_asha_case(cur, gw)
    with t_queue:
        with guarded("The case queue"):
            render_health_worker_queue(gw)


def _render_asha_case(cur: dict, gw) -> None:
    case: ExtractedCase = cur["case"]
    result: ClassificationResult = cur["result"]

    render_status(result, gw=gw)
    if cur.get("log_failed"):
        st.error(_t(gw, _LOG_FAILED))
    if result.deferred:
        render_deferred_handoff(cur, gw)
    action = ASHA_ACTION_DEFERRED if result.deferred and result.label == ClassificationLabel.INCOMPLETE_ASSESSMENT \
        else ASHA_ACTION[result.label]
    st.markdown(f'<div class="action">{esc(_t(gw, action))}</div>', unsafe_allow_html=True)

    left, right = st.columns([3, 2], gap="large")
    with left:
        checklist = exam_only_checklist(case)
        if checklist:
            section(_t(gw, "Checks to do in person"),
                    _t(gw, "These cannot be assessed by text: only a health worker on site can check them."))
            st.markdown("".join(f'<div class="check">☐ &nbsp;{esc(_t(gw, i))}</div>' for i in checklist),
                        unsafe_allow_html=True)
        section(_t(gw, "Danger signs reported so far"))
        render_danger_signs(case, gw)
    with right:
        state = facility_state(cur)
        if state == "ok":
            dispatch = cur["dispatch"]
            section(_t(gw, "Referral facility"))
            render_facility_card(dispatch, gw=gw)
        elif state == "no_village":
            st.warning(_t(gw, "Pick the patient's village in the sidebar to get a referral facility."))
        elif state in ("error", "none_found"):
            st.warning(_t(gw, no_facility_message(result.label, state)))

    if adult_model_applies(case):
        render_home_care(result, gw)
        render_candidates(result, full=False, gw=gw)
    render_reasoning(result, collapsed=True)


# ---------------------------------------------------------------------------
# Doctor view
# ---------------------------------------------------------------------------
_ESI_LABEL = {1: "ESI 1: Resuscitation", 2: "ESI 2: Emergent", 3: "ESI 3: Urgent",
              4: "ESI 4: Less urgent", 5: "ESI 5: Non-urgent"}


def render_doctor_view(cur: dict | None) -> None:
    if not cur:
        st.info(_NO_CASE)
        return
    case: ExtractedCase = cur["case"]
    result: ClassificationResult = cur["result"]
    st.caption("Clinical views are shown in English.")
    render_status(result)
    t_hand, t_clin, t_rec = st.tabs(["Handoff", "Clinical assessment", "Case record"])

    with t_hand:
        with guarded("The handoff"):
            state = facility_state(cur)
            if state == "not_needed" and result.label == ClassificationLabel.INCOMPLETE_ASSESSMENT:
                st.info("No referral yet: the assessment is not complete, so the case is with the health worker.")
            elif state == "not_needed":
                st.info(f"No facility referral is needed for this case "
                        f"({LABEL_DISPLAY[result.label][0].lower()}). See the clinical assessment for home-care guidance.")
            elif state == "no_village":
                st.warning("Select the patient's village in the sidebar to generate the facility routing "
                           "and handoff report for this case.")
            elif state == "error":
                st.warning("The referral facility could not be worked out just now. It is retried "
                           "automatically on the next page update; reload the page to retry now. "
                           + no_facility_message(result.label, state))
            elif state == "pending":
                st.info("Working out the referral facility…")
            elif state == "none_found":
                st.error("No eligible facility was found to route this patient to.")
                with st.expander("How this was decided"):
                    numbered_steps(cur["dispatch"].reasoning)
            else:
                dispatch = cur["dispatch"]
                section("Referral facility")
                render_facility_card(dispatch)
                with st.expander("How the facility was chosen"):
                    numbered_steps(dispatch.reasoning)

                section("Handoff report for the receiving doctor")
                if cur.get("report"):
                    body = esc(cur["report"]).replace("\n", "<br>")
                    st.markdown(f'<div class="report">{body}</div>', unsafe_allow_html=True)
                    st.caption("Written by the assistant from the facts collected. When the assistant is "
                               "unavailable a plain summary of the same facts is used. Nothing is added "
                               "that was not reported.")
                else:
                    st.warning("The handoff report could not be generated. Use the clinical assessment and "
                               "case record tabs to brief the receiving doctor.")

    with t_clin:
        with guarded("The clinical assessment"):
            if adult_model_applies(case):
                render_home_care(result)
            er = priority_for(case, result)  # the same score the case queue orders by
            if er is not None:
                section("Priority within this level",
                        "Orders patients of the same level. It never changes the level itself.")
                p1, p2, p3 = st.columns(3)
                p1.metric("Priority score", f"{er.score} / 10")
                p2.metric("ESI level", _ESI_LABEL.get(er.esi_level, f"ESI {er.esi_level}"))
                p3.metric("Band", str(er.band.value).replace("_", " ").title())
                if er.override_triggered:
                    st.error("A WHO danger sign was reported, so the score is set to the maximum regardless "
                             "of the other factors.")
            if adult_model_applies(case):
                render_candidates(result, full=True)
            render_reasoning(result, collapsed=False)

    with t_rec:
        with guarded("The case record"):
            render_case_details(case)
            with st.expander("Full classification result (JSON)"):
                st.json(result.model_dump(mode="json"))


# ---------------------------------------------------------------------------
# Evaluation tab
# ---------------------------------------------------------------------------
_EVAL_FILES = {
    "oos": "eval_oos_results.json",
    "sensitivity": "eval_sensitivity_results.json",
    "followup": "eval_followup_results.json",
    "llm": "eval_llm_results.json",
    "end_to_end": "eval_end_to_end_results.json",
    "robustness": "eval_robustness_results.json",
    "prioritization_routing": "eval_prioritization_routing_results.json",
    "child": "eval_child_results.json",
}
_EVAL_TITLES = {
    "oos": "safety and ablations", "sensitivity": "parameter sensitivity",
    "followup": "adaptive follow-up", "llm": "LLM-only baseline",
    "end_to_end": "end-to-end", "robustness": "robustness",
    "prioritization_routing": "prioritization and routing", "child": "child path",
}


@st.cache_data(ttl=300, show_spinner=False)
def load_eval_results() -> dict:
    """Read every saved evaluation baseline. A missing or unreadable file is
    reported as such rather than faked, so the page can never show an
    invented number. Re-read every 5 minutes, so a regenerated file shows up
    without restarting the app."""
    import json as _json

    tests_dir = Path(__file__).resolve().parent / "tests"
    out, unreadable = {}, []
    for key, filename in _EVAL_FILES.items():
        try:
            out[key] = _json.loads((tests_dir / filename).read_text(encoding="utf-8"))
        except FileNotFoundError:
            out[key] = None
        except Exception as exc:  # noqa: BLE001
            log.warning("evaluation file %s could not be read: %s", filename, exc)
            out[key] = None
            unreadable.append(key)
    out["_unreadable"] = unreadable
    return out


def _pct(value) -> str:
    return "—" if value is None else f"{value:.1%}"


def _eval_safety(ev: dict) -> None:
    oos = ev.get("oos")
    if not oos:
        return
    section("1 · Triage safety, baseline and ablations (paper: Table 4)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Under-triage", _pct(oos["under_triage_rate_emergency_severe"]),
              help=f"{oos['under_triage_count']}/{oos['emergency_severe_n']} held-out emergency/severe "
                   "short messages surfaced below their true level.")
    c2.metric("Over-triage", _pct(oos["over_triage_rate_mild_moderate"]),
              help="The bounded cost of the safety guarantee.")
    c3.metric("Coverage", _pct(oos["cp_coverage_true_in_set"]))
    c4.metric("Selective risk", _pct(oos["selective_risk_on_confident"]),
              help="Error rate on cases answered confidently.")

    def _row(name, m):
        return {"system": name,
                "under-triage": _pct(m["under_triage_rate_emergency_severe"]),
                "over-triage": _pct(m["over_triage_rate_mild_moderate"]),
                "confident": _pct(m["coverage_confident_fraction"]),
                "mean set size": m.get("mean_set_size")}

    rows = [_row("full system (proposed)", oos)] + [
        _row(name, m) for name, m in sorted((oos.get("comparisons") or {}).items())
    ]
    st.dataframe(rows, hide_index=True, **STRETCH)
    no_wc = (oos.get("comparisons") or {}).get("ablation_no_worstcase", {})
    st.info(
        f"**The under-triage figure is a guarantee, not a measurement.** Labelling a conformal set with "
        f"its most severe level cannot land below the truth whenever the truth is in the set, so "
        f"P(under-triage) ≤ P(truth not in set) ≤ α = {oos.get('alpha')}. What is measured is the premise "
        f"(coverage) and the price (over-triage). Removing the worst-case labelling alone takes "
        f"under-triage to {_pct(no_wc.get('under_triage_rate_emergency_severe'))}."
    )
    fb = oos.get("lac_empty_fallback_rate")
    if fb is not None:
        st.caption(
            f"On {fb:.1%} of cases the conformal set is empty and every surviving candidate is returned "
            f"instead; those decisions rest on that fallback plus the worst-case rule. Subset robustness "
            f"{_pct(oos.get('subset_robustness_label_agreement'))} over "
            f"{oos.get('subset_robustness_pairs_compared')} profiles. Decisions: {oos.get('decision_counts')}."
        )


def _eval_followup(ev: dict) -> None:
    fu = ev.get("followup")
    if not fu:
        return
    section("2 · Adaptive follow-up questions (paper: Table 5, Figure 13)",
            "Answers come from each held-out patient's real recorded symptom profile (a lookup, not a "
            "simulation). The question is chosen from dataset statistics; the LLM only phrases it.")
    strategies = fu.get("strategies", {})
    rows = []
    for mode, label in (("present_only_production", "present-only"), ("with_negative_evidence", "absence-aware")):
        for policy in ("selector", "frequency", "random"):
            m = (strategies.get(policy) or {}).get(mode)
            if not m:
                continue
            rows.append({
                "scoring": label, "policy": policy,
                "resolved": _pct(m["resolution_rate_of_uncertain"]),
                "mean questions": m["mean_questions_on_uncertain"],
                "set size before → after": f"{m['mean_set_size_before']} → {m['mean_set_size_after']}",
                "correct": _pct(m["resolved_correctly_rate"]),
                "over-triage": _pct(m["over_triage_after"]),
            })
    st.dataframe(rows, hide_index=True, **STRETCH)
    sel_p = (strategies.get("selector") or {}).get("present_only_production", {})
    sel_a = (strategies.get("selector") or {}).get("with_negative_evidence", {})
    rnd_p = (strategies.get("random") or {}).get("present_only_production", {})
    if sel_p and sel_a and rnd_p:
        st.info(
            f"**Two-part finding.** Scored on present symptoms only, the information-gain selector "
            f"({_pct(sel_p['resolution_rate_of_uncertain'])}) does not beat asking a random relevant question "
            f"({_pct(rnd_p['resolution_rate_of_uncertain'])}), because its objective models absence while the "
            f"classifier discarded every \"no\". Counting denials as evidence raises resolution to "
            f"**{_pct(sel_a['resolution_rate_of_uncertain'])}**, and the selector then beats both baselines."
        )
    ch = fu.get("symptom_association_characterization")
    if ch:
        st.caption(
            f"The relevance-threshold sweep is flat because the dataset's symptom-disease relation is "
            f"effectively binary ({ch['n_disease_token_pairs']} pairs: {ch['frequency_distribution']}). Real "
            f"associations are probabilistic, which limits how far these numbers extrapolate."
        )


def _eval_llm(ev: dict) -> None:
    llm, oos = ev.get("llm"), ev.get("oos")
    if not llm:
        return
    section("3 · Is the framework necessary? LLM-only baseline (paper: Table 3, Figures 9–10)")
    b = llm["triage_baseline"]
    rows = [{"system": "Framework (proposed)",
             "under-triage": _pct(oos["under_triage_rate_emergency_severe"]) if oos else "—",
             "over-triage": _pct(oos["over_triage_rate_mild_moderate"]) if oos else "—",
             "exact level": "—"}]
    nb = ((oos or {}).get("comparisons") or {}).get("baseline_flat_nb_top1")
    if nb:
        rows.append({"system": "Naive Bayes top-1",
                     "under-triage": _pct(nb["under_triage_rate_emergency_severe"]),
                     "over-triage": _pct(nb["over_triage_rate_mild_moderate"]), "exact level": "—"})
    rows.append({"system": f"LLM only ({llm.get('model')})",
                 "under-triage": _pct(b["under_triage_rate_emergency_severe"]),
                 "over-triage": _pct(b["over_triage_rate_mild_moderate"]),
                 "exact level": _pct(b["exact_tier_accuracy"])})
    st.dataframe(rows, hide_index=True, **STRETCH)
    dist = b.get("label_distribution", {})
    top = max(dist, key=dist.get) if dist else None
    st.info(
        f"Given the same symptoms and an explicit safety instruction, the prompted model misses "
        f"{_pct(b['under_triage_rate_emergency_severe'])} of emergency/severe cases while over-calling "
        f"{_pct(b['over_triage_rate_mild_moderate'])} of mild ones; it collapses onto one answer"
        + (f" ({dist.get(top)}/{b['n_scored']} replies “{top}”)." if top else ".")
        + " Prompted instructions do not produce calibrated triage; the structural guarantee does."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Output validity", _pct(1 - b["invalid_response_rate"]))
    c2.metric("Determinism at temperature 0", _pct(llm["determinism"]["label_stability_rate"]))
    e = llm["extraction_reliability"]
    c3.metric("Extraction schema-valid", _pct(e["schema_valid_rate"]),
              help=f"Expected-token recall {_pct(e['expected_token_recall'])}; "
                   f"failure {_pct(e['extraction_failure_rate'])}.")


def _eval_end_to_end(ev: dict) -> None:
    e2e = ev.get("end_to_end")
    if not e2e:
        return
    section("4 · End to end: free text in, level out (paper: Table A2)")
    modes = e2e.get("modes") or {}
    rows = []
    for mode in ("canonical", "lay"):
        m = modes.get(mode)
        if not m or m.get("error"):
            continue
        rows.append({
            "rendering": mode + (" (ceiling)" if mode == "canonical" else " (real lay language)"),
            "n": m["n"], "token recall": _pct(m["token_recall"]),
            "exact match": _pct(m["exact_token_match_rate"]),
            "under-triage": _pct(m["end_to_end_under_triage"]),
            "over-triage": _pct(m["end_to_end_over_triage"]),
            "agrees with oracle": _pct(m["label_agreement_with_oracle"]),
        })
    if not rows:
        return
    st.dataframe(rows, hide_index=True, **STRETCH)
    st.caption(
        "The only figure covering the composed pipeline, extraction error included. The lay row is the one "
        "to quote for language robustness: every symptom is replaced by a real caregiver phrasing, rotated "
        "across English, Hindi and Hinglish. The canonical row feeds the vocabulary back near-verbatim and "
        "is a wiring ceiling only."
    )
    lay = modes.get("lay")
    if lay and not lay.get("error"):
        st.warning(
            f"**Read the difference, not the absolute rate.** The lay sample (n={lay['n']}) is chosen by "
            f"which diseases have labelled phrasings, so its absolute over-triage "
            f"({_pct(lay['end_to_end_over_triage'])}) is dominated by that selection: an oracle with perfect "
            f"extraction scores {_pct(lay['oracle_over_triage'])} on the same rows. The meaningful figures "
            f"are the cost of extraction ({_pct(lay.get('over_triage_cost_of_extraction'))} extra over-triage, "
            f"{_pct(lay['label_agreement_with_oracle'])} label agreement with the oracle) and under-triage "
            f"({_pct(lay['end_to_end_under_triage'])}): the guarantee survives real code-mixed language."
        )


def _eval_robustness(ev: dict) -> None:
    rb = ev.get("robustness")
    if not rb:
        return
    section("5 · Robustness and reply handling (paper: Section 6)")
    c, r = rb["decision_consistency"], rb["reply_coverage"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Repeat agreement", _pct(c["repeat_label_agreement"]),
              help=f"{c['repeat_cases']} cases × {c['repeats_per_case']} identical submissions: "
                   "isolates LLM nondeterminism.")
    c2.metric("Paraphrase agreement", _pct(c["paraphrase_label_agreement"]),
              help=f"{c['paraphrase_cases']} cases × {c['variants_per_case']} real lay renderings: "
                   "the language-robustness number.")
    c3.metric("Reply not understood", _pct(r["reply_not_understood_rate"]))
    c4.metric("Hedges coerced", _pct(r["hedge_coercion_rate"]),
              help="A hedge (\"maybe\", \"pata nahi\") must be re-asked, never guessed into a clinical answer.")
    st.caption(f"Reply list provenance: {r['provenance']}.")


def _eval_child(ev: dict) -> None:
    ch = ev.get("child")
    if not ch:
        return
    section("8 · Child path, 2-59 months (not reported in the paper)",
            "The paper evaluates the adult path only and names the child path as future work. "
            f"{ch['n_cases']} hand-labelled lay messages (English, Hinglish, Hindi), each labelled from the facts it "
            "states by the WHO IMNCI chart, run through the shipped reading, rules and danger-sign questions. A message "
            "that never states a sign which could raise the result (breathing rate, chest indrawing, the skin "
            "pinch) should end with the health worker checking the child in person (paper §3).")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Matches the reference", _pct(ch["condition_agreement"]))
    c2.metric("Under-call, urgent children", _pct(ch["under_call_rate_urgent"]),
              help=f"Of {ch['n_urgent']} children the chart sends urgently.")
    c3.metric("Urgent child routed to child care", _pct(ch["urgent_routed_with_child_care"]))
    c4.metric("Age read correctly (2-59 months)", _pct(ch["age_in_band_rate"]))
    st.caption(f"Danger signs: {ch['danger_signs_detected_after_followup']} of {ch['danger_signs_present']} "
               f"caught (message or follow-up answers); {ch['false_danger_sign_cases']} child(ren) flagged "
               "without one.")


def _eval_prioritization(ev: dict) -> None:
    pr = ev.get("prioritization_routing")
    if not pr:
        return
    section("6 · Urgency prioritization and routing (not reported in the paper)")
    a, rt = pr["ahp_prioritization"], pr["routing"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Within-level discrimination", _pct(a["within_tier_pair_discrimination"]),
              help="Share of same-level patient pairs the priority score orders strictly. A scorer that "
                   "ties everyone would add nothing to the level.")
    c2.metric("Danger sign → top priority", "yes" if a["danger_sign_always_forces_esi_1_and_score_10"] else "NO")
    c3.metric("Routing optimality", _pct(rt["optimality_vs_brute_force"]),
              help="Dispatched facility vs an exhaustive brute-force search.")
    c4.metric("Eligibility respected", _pct(rt["emergency_eligibility_respected"]))
    st.caption(f"Priority score role: {a['role']}; clinical claim: {a['clinical_claim']}. "
               f"Routing network: {rt['network']}.")


def _eval_sensitivity(ev: dict) -> None:
    sn = ev.get("sensitivity")
    if not sn:
        return
    section("7 · Parameter sensitivity (paper: Table A1)",
            "Every constant that materially affects safety is reported as a curve rather than defended as a "
            "value. α is the knob the guarantee is stated in.")
    st.dataframe(
        [{
            "α": r["alpha"], "q̂": r["q_hat"], "coverage": _pct(r["cp_coverage_true_in_set"]),
            "under-triage": _pct(r["under_triage_rate_emergency_severe"]),
            "over-triage": _pct(r["over_triage_rate_mild_moderate"]),
            "confident": _pct(r["coverage_confident_fraction"]),
            "fallback": _pct(r["lac_empty_fallback_rate"]),
            "bound holds": "yes" if r["bound_holds_under_triage_le_alpha"] else "NO",
        } for r in sn["alpha_sweep"]],
        hide_index=True, **STRETCH,
    )
    st.success(
        f"**Under-triage ≤ α at every α tested: {'yes' if sn['bound_holds_at_every_alpha'] else 'NO'}.** "
        "The guarantee is verified across the whole grid, not only at the shipped setting."
    )
    if not sn.get("emergency_boost_improves_under_triage", True):
        st.caption(
            "Negative result, reported as such: swept 1.0 to 10.0 with the conformal gate re-calibrated at "
            "each value, the emergency safety factor never reduces under-triage and at higher values slightly "
            "increases over-triage. It is not load-bearing."
        )
    with st.expander("Why α = 0.10 is retained though α = 0.01 wins the operational columns"):
        st.write(sn.get("alpha_choice_rationale", "—"))


def _eval_case_log() -> None:
    section("9 · Case log (audit trail)")
    store = _get_case_store()
    recent = []
    for area in ["unknown"] + list(VILLAGES):
        for rec in store.recent_by_area(area, limit=5):
            recent.append({
                "recorded at": rec["recorded_at"][:19].replace("T", " "),
                "village": rec["area"], "level": rec["label"],
                "probable disease": rec["probable_disease"] or "—",
                "symptoms": ", ".join(rec["symptom_tokens"]) or "—",
                "message hash": rec["raw_text_hash"][:12] + "…",
            })
    recent.sort(key=lambda r: r["recorded at"], reverse=True)
    if recent:
        st.dataframe(recent[:20], hide_index=True, **STRETCH)
    else:
        st.caption("No cases logged yet. Run an assessment.")
    st.caption("Privacy: only the village, symptom codes, level and a one-way hash of the message are stored. "
               "The patient's own words never are.")


def render_results_view() -> None:
    """Every number the evaluation reports, read from the saved baselines."""
    ev = load_eval_results()
    section("Evaluation results",
            "Read from the saved evaluation runs. All figures are out-of-sample (leave-profiles-out 5-fold) "
            "on short messages (2-4 symptoms), the realistic caller condition.")
    unreadable = ev.get("_unreadable", [])
    missing = [_EVAL_TITLES.get(k, k) for k, v in ev.items() if v is None and k not in unreadable]
    if missing:
        st.warning("Some results have not been generated yet: " + ", ".join(missing) + ".")
    if unreadable:
        st.error("Some saved results could not be read (the file is damaged): "
                 + ", ".join(_EVAL_TITLES.get(k, k) for k in unreadable) + ". Regenerate them.")
    for name, fn in (("Safety results", _eval_safety), ("Follow-up results", _eval_followup),
                     ("LLM baseline", _eval_llm), ("End-to-end results", _eval_end_to_end),
                     ("Robustness results", _eval_robustness), ("Prioritization results", _eval_prioritization),
                     ("Sensitivity results", _eval_sensitivity), ("Child path results", _eval_child)):
        with guarded(name):
            fn(ev)
    with guarded("The case log"):
        try:
            _eval_case_log()
        except OSError:
            st.warning("The case log could not be read right now.")


# ---------------------------------------------------------------------------
# Decision details (how the current case was decided) -- for reviewers
# ---------------------------------------------------------------------------
_BAND_STYLE = {
    "NON_URGENT": (*C_MILD, "Non-urgent"),
    "URGENT":     (*C_MODERATE, "Urgent"),
    "EMERGENCY":  (*C_EMERGENCY, "Emergency"),
}


def render_rule_engine_view(cur: dict | None) -> None:
    if not cur:
        st.info(_NO_CASE)
        return
    result: ClassificationResult = cur["result"]

    section("Decision details for the current case",
            "How the triage level was reached: Stage 1 narrows the possible diseases, Stage 2 prioritizes "
            "within the level.")

    # --- Stage 1 ---
    section("Stage 1 · Probabilistic diagnosis",
            "A conformal prediction set (α = 0.10) over the emergency-weighted Naive Bayes posterior. A disease is "
            "in the set when 1 − posterior ≤ q̂. One disease means confident; two or three means ask a follow-up; "
            "four or more means abstain.")
    if result.calibrated_confidence is None:
        if result.prediction_set:
            st.info(
                f"Stage 1 did not reach a single confident disease: the prediction set has "
                f"{len(result.prediction_set)} members "
                f"({'abstain' if result.abstention_triggered else 'uncertain'}). The level shown is the most "
                "serious across the set, so it is never under-triaged while the diagnosis is open; the follow-up "
                "questions narrow it."
            )
        elif not adult_model_applies(cur["case"]):
            st.info("Stage 1 ran as supplementary context on this case (child IMNCI path). The conformal "
                    "gate applies on the adult route.")
        else:
            st.info("Stage 1 did not set this level: no symptom could be classified, the age is not known, "
                    "or a danger sign decided it.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Top-1 posterior", f"{result.calibrated_confidence:.1%}")
        m2.metric("Decision", "Confident")
        m3.metric("Prediction-set size", "1")
        st.success("The prediction set collapsed to a single disease at α = 0.10.")

    if result.candidates:
        st.caption("Ranked candidates (score = emergency-weighted posterior)")
        for i, c in enumerate(result.candidates[:5]):
            bar_pct = int(c.score * 100)
            badge = " · selected" if i == 0 and not result.abstention_triggered else ""
            st.markdown(
                f'<div class="card"><span class="t">#{i + 1} {esc(c.name)}</span>'
                f'<span class="m"> &nbsp;score {c.score:.1%}{badge}</span>'
                f'<div style="background:{TRACK};border-radius:4px;height:8px;margin:6px 0;">'
                f'<div style="background:{PRIMARY};width:{bar_pct}%;height:8px;border-radius:4px;"></div></div>'
                f'<span class="m">Matched: {esc(", ".join(c.matched_symptoms) or "none")}</span></div>',
                unsafe_allow_html=True,
            )

    # --- Stage 2 ---
    er = priority_for(cur["case"], result)  # the same score the case queue orders by
    section("Stage 2 · Priority score")
    if er is None:
        st.info("The priority score was not computed. The score only prioritizes within a level and never "
                "sets it.")
    else:
        fg, bg, label_text = _BAND_STYLE.get(er.band.value, (*C_NEUTRAL, er.band.value))
        extra = " · WHO danger-sign override" if er.override_triggered else ""
        st.markdown(
            f'<div class="status" style="color:{fg}; background-color:{bg}; border-color:{fg};">'
            f'<div class="k">Priority score</div><div class="v">{er.score} / 10</div>'
            f'<div class="s">{esc(label_text)} · {esc(_ESI_LABEL.get(er.esi_level, f"ESI {er.esi_level}"))}{extra}</div></div>',
            unsafe_allow_html=True,
        )
        if er.override_triggered:
            st.error("A WHO danger sign forced the score to the maximum regardless of the weighted total. "
                     "This is the unconditional safety net against a missed emergency.")

        attr_display = {
            "complication_probability": "Complication / deterioration probability",
            "time_to_treatment": "Time-to-treatment sensitivity",
            "disease_severity": "Disease intrinsic severity",
            "age_vulnerability": "Patient age vulnerability",
            "onset_acuity": "Onset acuity",
            "transmissibility": "Transmissibility (WHO IHR)",
        }
        rows_html = ""
        for key, display_name in attr_display.items():
            attr_s = er.attribute_scores.get(key, 0.0)
            weight = er.attribute_weights.get(key, 0.0)
            bar_w = int(attr_s * 100)
            rows_html += (
                f"<tr><td style='padding:6px 8px;'>{esc(display_name)}</td>"
                f"<td style='padding:6px 8px;text-align:center;'>{weight:.3f}</td>"
                f"<td style='padding:6px 8px;'><div style='display:flex;align-items:center;gap:6px;'>"
                f"<div style='background:{TRACK};border-radius:3px;height:8px;width:80px;flex-shrink:0;'>"
                f"<div style='background:{PRIMARY};width:{bar_w}%;height:8px;border-radius:3px;'></div></div>"
                f"<span>{attr_s:.2f}</span></div></td>"
                f"<td style='padding:6px 8px;text-align:center;'>{attr_s * weight:.4f}</td></tr>"
            )
        total = sum(er.attribute_scores.get(k, 0) * er.attribute_weights.get(k, 0) for k in er.attribute_weights)
        st.caption("Weights come from a pairwise-comparison matrix (AHP, consistency ratio < 0.10).")
        st.markdown(
            f'<table style="width:100%;border-collapse:collapse;font-size:14.5px;">'
            f'<thead><tr style="border-bottom:1px solid {BORDER_2};color:{TEXT_DIM};">'
            f'<th style="text-align:left;padding:6px 8px;">Factor</th>'
            f'<th style="text-align:center;padding:6px 8px;">Weight</th>'
            f'<th style="text-align:left;padding:6px 8px;">Score (0-1)</th>'
            f'<th style="text-align:center;padding:6px 8px;">Contribution</th></tr></thead>'
            f"<tbody>{rows_html}</tbody>"
            f'<tfoot><tr style="border-top:1px solid {BORDER_2};font-weight:650;">'
            f'<td colspan="3" style="padding:6px 8px;">Weighted total → priority score</td>'
            f'<td style="text-align:center;padding:6px 8px;">{total:.4f} → {er.score}/10</td></tr></tfoot></table>',
            unsafe_allow_html=True,
        )
        with st.expander("Stage 2 reasoning"):
            numbered_steps(er.reasoning)

    render_reasoning(result, collapsed=True)


# ---------------------------------------------------------------------------
# Paper results -- the paper's tables next to what this code measured
# ---------------------------------------------------------------------------
_PAPER_ROW_HEADER = {"table1": "Property", "table3": "System", "table4": "Configuration",
                     "table5": "Question policy", "tableA1": "Error level", "tableA2": "Input"}
_STATUS_MARK = {paper_results.MATCH: "✓", paper_results.DIFFERS: "✗",
                paper_results.MISSING: "?", paper_results.TEXT: "–"}


@st.cache_data(ttl=300, show_spinner=False)
def _paper_sources() -> dict:
    """The saved runs behind the paper's numbers, plus the few facts measured
    on the spot (surveillance demo, import check). Re-read every 5 minutes."""
    src = paper_results.load_sources()
    try:
        src["live"] = paper_results.live_facts()
    except Exception as exc:  # noqa: BLE001
        log.warning("paper live facts failed: %s", exc, exc_info=exc)
        src["live"] = None
    return src


def _paper_table(table: "paper_results.PaperTable", src: dict) -> list:
    rows, results = [], []
    for row in table.rows:
        res = [paper_results.compare(c, src) for c in row.cells]
        results += res
        out = {_PAPER_ROW_HEADER.get(table.key, "Row"): row.label}
        if table.key == "table1":
            out["Paper"] = res[0].paper
            out["This code"] = res[0].observed
            out[""] = _STATUS_MARK[res[0].status]
        else:
            out.update({col: r.paper for col, r in zip(table.columns, res)})
            bad = [f"{col} {r.observed}" for col, r in zip(table.columns, res)
                   if r.status != paper_results.MATCH]
            out["This code"] = "✓ same" if not bad else "✗ " + "; ".join(bad)
        rows.append(out)
    if table.key == "table1":
        # Long statements: a wrapping table reads better than a grid that truncates.
        head = "".join(f"<th>{esc(h)}</th>" for h in rows[0])
        body = "".join("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in r.values()) + "</tr>" for r in rows)
        st.markdown(f'<table class="ptable"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>',
                    unsafe_allow_html=True)
    else:
        st.dataframe(rows, hide_index=True, **STRETCH)
    return results


def render_paper_view() -> None:
    src = _paper_sources()
    section("Results reported in the paper",
            "Every number in the paper's tables and text, next to the same number from this code's saved "
            "evaluation runs. ✓ the code reproduces the paper's figure as printed, ✗ it does not, "
            "– a statement this page cannot measure, ? the run has not been generated.")

    every = [paper_results.compare(c, src) for _, _, c in paper_results.all_cells()]
    counts = {s: sum(r.status == s for r in every) for s in _STATUS_MARK}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Figures checked", len(every))
    c2.metric("Reproduced", counts[paper_results.MATCH])
    c3.metric("Different", counts[paper_results.DIFFERS])
    c4.metric("Not measured",counts[paper_results.TEXT] + counts[paper_results.MISSING])

    by_key = {t.key: t for t in paper_results.TABLES}
    with guarded("Table 3"):
        t = by_key["table3"]
        section(t.title, t.caption)
        _paper_table(t, src)

    for key in ("table4", "table5"):
        with guarded(by_key[key].title):
            t = by_key[key]
            section(t.title, t.caption)
            _paper_table(t, src)

    with guarded("Table 1"):
        t = by_key["table1"]
        section(t.title, t.caption)
        _paper_table(t, src)
        if t.note:
            st.caption(t.note)

    section("Table 2 · What each approach provides",
            "A comparison of design properties, not a measurement (✓ yes, ✗ no).")
    st.dataframe([dict(zip(["Property"] + paper_results.TABLE_2_COLUMNS, r)) for r in paper_results.TABLE_2],
                 hide_index=True, **STRETCH)

    with guarded("Numbers in the text"):
        section("Numbers stated in the text", "Abstract, Sections 4 and 6, and the appendices.")
        rows = []
        for cl in paper_results.CLAIMS:
            r = paper_results.compare(cl.cell, src)
            rows.append({"Where": cl.where, "Claim": cl.claim, "Paper": r.paper,
                         "This code": r.observed, "": _STATUS_MARK[r.status]})
        st.dataframe(rows, hide_index=True, **STRETCH)

    for key in ("tableA1", "tableA2"):
        with guarded(by_key[key].title):
            t = by_key[key]
            section(t.title, t.caption)
            _paper_table(t, src)

    st.caption("Figures 9 and 10 plot Table 3, Figures 11 and 12 plot Table 4, and Figure 13 plots Table 5. "
               "Follow-up answers are simulated from each held-out case's full symptom list, as in the paper.")

    with guarded("Beyond the paper"):
        section("Beyond the paper · how precise these numbers are",
                "Not printed in the paper. Each headline rate with its exact count from the same saved run and "
                "a 95% interval (Wilson): the range the true rate plausibly lies in, given how few cases there are.")
        st.dataframe(paper_results.interval_rows(src), hide_index=True, **STRETCH)
        rows = paper_results.baseline_comparison_rows(src, paper_results.load_stronger_baseline())
        section("Beyond the paper · a stronger prompted model",
                "The paper's baseline asks llama3.2:3b for the urgency directly. The same 304 held-out cases, the "
                f"same prompt, with the larger {paper_results.STRONGER_MODEL}; 95% intervals in brackets.")
        if rows:
            st.dataframe(rows, hide_index=True, **STRETCH)
        else:
            st.info(f"The stronger-model run has not been generated yet ({paper_results.STRONGER_MODEL}).")
        section("Beyond the paper · messages people wrote",
                "The paper's messages are built from the benchmark's symptom lists. Here the shipped pipeline reads "
                "212 English symptom descriptions that people wrote for a public dataset (symptom_to_diagnosis, "
                "Apache-2.0), single pass, no follow-up. Not caregiver messages: English only and no age.")
        pub = paper_results.public_message_rows(paper_results.load_public_messages())
        if pub:
            st.dataframe(pub, hide_index=True, **STRETCH)
        else:
            st.info("The public-messages run has not been generated yet.")
    with st.expander("Which saved run each figure comes from"):
        used = sorted({c.source for _, _, c in paper_results.all_cells()})
        st.dataframe([{"Run": paper_results.SOURCE_TITLES.get(k, k),
                       "Available": "yes" if src.get(k) is not None else "no"} for k in used],
                     hide_index=True, **STRETCH)


def render_evaluation_view(cur: dict | None) -> None:
    t_results, t_details = st.tabs(["Results", "Decision details"])
    with t_results:
        with guarded("The evaluation results"):
            render_results_view()
    with t_details:
        with guarded("The decision details"):
            render_rule_engine_view(cur)


# ---------------------------------------------------------------------------
# Official / surveillance view
# ---------------------------------------------------------------------------
def live_surveillance_tools(state: SurveillanceState):
    """Real SMS (Twilio) for the live case log's alerts, only in real mode
    (SERVICES_MODE=real) with the three TWILIO_* keys AND a real contact list
    (SURVEILLANCE_ROSTER_FILE): the built-in roster holds placeholder numbers
    that must never be texted. Otherwise None: the offline mock records the
    messages instead."""
    if not real_services_on():
        return None
    roster_file = os.environ.get("SURVEILLANCE_ROSTER_FILE")
    try:
        if not roster_file:
            raise ValueError("SURVEILLANCE_ROSTER_FILE is not set")
        from app.integrations.messaging import TwilioProvider
        from app.surveillance.roster import load_contacts_file
        from app.surveillance.tools import SurveillanceTools

        return SurveillanceTools(state, messenger=TwilioProvider(), contacts=load_contacts_file(roster_file))
    except ValueError as exc:  # missing Twilio keys or an unreadable contact list
        log.warning("real SMS not enabled: %s", exc)
        st.session_state["sms_setup_error"] = str(exc)
        return None


def _get_surveillance_agent(is_demo: bool, backend=None) -> SurveillanceAgent:
    """One agent per data source, kept for the session. The live agent's memory
    (watchlist, alert history, escalations) is file-backed so it survives
    restarts; the demonstration agent's memory is in-memory so synthetic alerts
    never mix into the live record."""
    key = "surv_agent_demo" if is_demo else "surv_agent_live"
    agent = st.session_state.get(key)
    if agent is None:
        state = SurveillanceState(":memory:" if is_demo else DEFAULT_STATE_PATH)
        # The demonstration stream never sends a real text message.
        agent = SurveillanceAgent(state=state, tools=None if is_demo else live_surveillance_tools(state))
        st.session_state[key] = agent
    agent.backend = backend
    return agent


def render_surveillance_view() -> None:
    """The public-health official's outbreak-surveillance view. Reads the SAME
    case stream the triage pipeline records and surfaces only areas that are
    out of hand, with a situational brief and a recommended action."""
    section("Outbreak surveillance",
            "Watches the region-wide stream of triaged cases, flags unusual disease clusters by village, and "
            "alerts the official only when something is out of hand, with a situational brief and a "
            "recommended public-health action.")
    from app.integrations.messaging import MockProvider

    if isinstance(_get_surveillance_agent(False).tools.messenger, MockProvider):
        st.caption("Alert messages from the live case log are recorded here, not sent "
                   + ("(SMS is not set up)." if real_services_on() else "(demo services)."))
    else:
        st.caption("Alert messages from the live case log are sent by SMS. The demonstration stream never sends any.")
    if st.session_state.get("sms_setup_error"):
        st.warning(f"SMS could not be switched on ({st.session_state['sms_setup_error']}), so alert messages "
                   "are recorded here instead. Check the SMS settings in the .env file.")

    col_a, col_b = st.columns(2)
    source = col_a.radio(
        "Data source", ["Live case log", "Demonstration stream"], horizontal=True, key="surv_source",
        help="Live: every case this app has triaged (final decision after follow-up). "
             "Demonstration: a synthetic stream with one injected outbreak.",
    )
    use_llm = col_b.checkbox("Write an AI situational brief for alerts", value=False, key="surv_llm",
                             help="Uses the local assistant. Without it, a plain template brief is used.")

    run_clicked = st.button("Run surveillance", key="surv_run")
    if not run_clicked and "surveillance_report" not in st.session_state and st.session_state.get("surveillance_failed"):
        st.warning("Surveillance could not be run last time. Press **Run surveillance** to try again.")
        return
    if run_clicked or "surveillance_report" not in st.session_state:
        st.session_state["surveillance_failed"] = False
        try:
            with st.spinner("Analysing the case stream…"):
                if source.startswith("Demonstration"):
                    cases, is_demo = generate_demo_stream(weeks=8), True
                else:
                    cases, is_demo = from_case_store(_get_case_store()), False
                backend = OllamaBackend() if use_llm else None
                rep = _get_surveillance_agent(is_demo, backend).run(cases, is_demonstration=is_demo)
                st.session_state["surveillance_report"] = rep
                st.session_state["surveillance_trend"] = weekly_trend(cases, rep.generated_at) if cases else {}
        except Exception as exc:  # noqa: BLE001
            st.session_state["surveillance_failed"] = True  # no automatic re-run on every page update
            show_error(
                exc,
                headline="Surveillance could not be run",
                hint="Try again, or switch the data source. If the AI brief is switched on, turn it off to "
                     "run without the assistant.",
            )
            return

    rep = st.session_state.get("surveillance_report")
    if rep is None or rep.n_cases == 0:
        st.info("No cases to analyse yet. Record some cases with Assess, or switch to the demonstration stream.")
        return

    if rep.is_demonstration:
        st.warning("Demonstration data: a synthetic multi-village stream with one injected outbreak, to show "
                   "how the agent behaves. This is not real surveillance.")
    st.caption(" · ".join(rep.notes))

    if rep.alerts:
        section("Active alerts")
        for a in rep.alerts:
            with st.container(border=True):
                st.markdown(f"**{a.level.value}: {md_plain(a.area)}, {md_plain(a.disease)}**")
                s = a.signal
                m1, m2, m3 = st.columns(3)
                m1.metric("Cases this week", s.observed)
                m2.metric("Recent baseline", f"{s.baseline_mean:g}")
                m3.metric("Most affected", s.dominant_age_band or "all ages")
                st.markdown(f"**Situational brief.** {md_plain(a.brief)}")
                st.markdown(f"**Recommended action.** {md_plain(a.recommended_action)}")
                st.markdown(f"**Notification.** {'Sent' if a.notified else 'Not sent'}: {a.notify_decision}")
                with st.expander(f"Actions the agent took ({len(a.actions)})"):
                    st.dataframe(
                        [{"action": c.tool, "ok": "yes" if c.ok else "no", "result": c.summary} for c in a.actions],
                        hide_index=True, **STRETCH,
                    )
                    cap = next((c for c in a.actions if c.tool == "check_facility_capacity"), None)
                    if cap and cap.output.get("facilities"):
                        st.caption("Facility capacity for " + ", ".join(cap.output["needed_services"]))
                        st.dataframe(cap.output["facilities"], hide_index=True, **STRETCH)
                    note = next((c for c in a.actions if c.tool == "notify_health_workers"), None)
                    if note:
                        st.caption("Message text (this setup uses a mock provider: nothing is actually delivered)")
                        st.code(note.output.get("message", ""), language=None)
    else:
        st.success("No area is out of hand this period. Nothing to surface.")

    section("Village risk table")
    st.dataframe(
        [{
            "village": v.area, "total cases": v.total_cases, "severe / emergency": v.severe_or_emergency,
            "this week": v.cases_current_window, "previous week": v.cases_prev_window,
            "top disease": v.top_disease, "risk score": v.risk_score,
        } for v in rep.village_table],
        hide_index=True, **STRETCH,
    )

    trend = st.session_state.get("surveillance_trend") or {}
    trend = {area: series for area, series in trend.items() if any(series)}
    if trend:
        section("Weekly case trend by village")
        st.line_chart(trend)

    if rep.watchlist:
        st.caption(f"Areas under active watch: {', '.join(rep.watchlist)}")
    history = _get_surveillance_agent(rep.is_demonstration).state.alert_history(limit=20)
    if history:
        with st.expander(f"Alert history ({'this session' if rep.is_demonstration else 'saved'})"):
            st.dataframe(history, hide_index=True, **STRETCH)


# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------
if assess_clicked:
    if not text.strip():
        st.session_state.notice = {"kind": "warning", "message": "Please describe the patient's symptoms first."}
    else:
        backend = OllamaBackend()
        gw = LanguageGateway()
        try:
            with st.spinner("Reading the message and assessing…"):
                english_text = gw.to_english(text)
                case = _apply_disambiguation(
                    extract_case(english_text, backend, language=gw.language), _get_disambiguator()
                )
                result = rules_classify(case)
                # Keep the caregiver's original words on the audit field --
                # extract_case() stores the (English) text it was handed.
                if english_text != text:
                    case = case.model_copy(update={"raw_symptom_text": text})
        except Exception as exc:  # noqa: BLE001
            log.warning("assessment failed: %s: %s", type(exc).__name__, exc, exc_info=exc)
            headline, hint = friendly_error(exc)
            st.session_state.notice = {"kind": "error", "headline": headline, "hint": hint,
                                       "detail": f"{type(exc).__name__}: {exc}"}
            # never leave the previous patient's result on screen under this error
            st.session_state.current = st.session_state.adaptive = None
        else:
            st.session_state.notice = None
            st.session_state.history.append(
                {"time": datetime.now().strftime("%H:%M:%S"), "label": result.label.value, "text": text}
            )
            st.session_state.current = {"case": case, "result": result, "gw": gw}
            # Persist the INITIAL classification to the case log (under the
            # chosen village when one is selected). _ask_next() overwrites the
            # same row with the FINAL decision once follow-up ends.
            _log_case(st.session_state.current)
            _start_adaptive(case, backend, gw)

render_notice()

if st.session_state.current is not None:
    _cur_now = st.session_state.current
    if _cur_now.get("log_failed"):  # retry a case-log write that failed earlier
        _adp = st.session_state.adaptive or {}
        _log_case(_cur_now, _adp.get("trail"), final=not _adp.get("pending_token"))
    try:
        ensure_dispatch_and_report(_cur_now, OllamaBackend())
    except Exception as exc:  # noqa: BLE001 - must never take the whole page down
        log.warning("dispatch step failed: %s", exc, exc_info=exc)
        _cur_now.update(routing_error=True, dispatch_key=None)

# The role views need a case; Evaluation (results) and Official do not, so the
# tab strip is always rendered and reachable without running a triage.
_cur = st.session_state.current


def _render_caller_tab() -> None:
    with guarded("The caller view"):
        if _cur:
            render_caller_view(_cur)
        else:
            st.info(_NO_CASE)


def _render_doctor_tab() -> None:
    with guarded("The doctor view"):
        render_doctor_view(_cur)


def _render_official_tab() -> None:
    with guarded("The surveillance view"):
        render_surveillance_view()


def _render_paper_tab() -> None:
    with guarded("The paper results"):
        render_paper_view()


_TAB_RENDER = {
    "Caller": _render_caller_tab,
    "Health worker": lambda: render_asha_view(_cur),
    "Doctor": _render_doctor_tab,
    "Official": _render_official_tab,
    "Paper results": _render_paper_tab,
    "Evaluation": lambda: render_evaluation_view(_cur),
}
for _name, _tab in zip(ROLE_TABS[_role], st.tabs(ROLE_TABS[_role])):
    with _tab:
        _TAB_RENDER[_name]()
