"""The numbers reported in the paper ("An Agentic AI Framework for Health
Triage in Low-Resource Settings"), each tied to the saved evaluation run in
tests/ that produces it, so the UI can show the paper's tables next to what
this code measured -- and a test can fail the build if the two drift apart.

Nothing here computes a metric. Every "paper" string is copied from the
paper as written; every getter only reads a value out of a tracked
tests/eval_*_results.json (or out of `live`, a few facts the UI computes on
the spot, e.g. how many alerts the surveillance demo raises).

`compare(paper, value)` formats the measured value the way the paper prints
it (same decimals, % or plain, half-up rounding) and reports whether the two
agree.

Beyond the paper (2026-11-25, never mixed into the paper's figures): 95% Wilson
intervals for the headline proportions, rebuilt from the exact counts in the
same saved runs, and the same baseline with a stronger prompted model
(tests/evaluate_llm.py with BASELINE_MODEL).
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Callable, Optional

TESTS_DIR = Path(__file__).resolve().parent / "tests"

# Saved evaluation runs the paper's numbers come from (key -> file in tests/).
SOURCES = {
    "llm": "eval_llm_results.json",
    "oos": "eval_oos_results.json",
    "composed": "eval_composed_results.json",
    "followup": "eval_followup_results.json",
    "followup_production": "eval_followup_production_results.json",
    "nb_vs_lr": "eval_nb_vs_lr_results.json",
    "threshold_cv": "eval_threshold_cv_results.json",
    "sensitivity": "eval_sensitivity_results.json",
    "end_to_end": "eval_end_to_end_results.json",
    "robustness": "eval_robustness_results.json",
    "surveillance": "eval_surveillance_results.json",
}

SOURCE_TITLES = {
    "llm": "prompted-model baseline",
    "oos": "out-of-sample safety run",
    "composed": "build-up run",
    "followup": "follow-up policy comparison",
    "followup_production": "follow-up through the shipped code",
    "nb_vs_lr": "Naive Bayes vs logistic regression",
    "threshold_cv": "symptom-matching threshold, cross-validated",
    "sensitivity": "error-level sweep",
    "end_to_end": "end-to-end from messages",
    "robustness": "repeat / paraphrase / reply handling",
    "surveillance": "surveillance over synthetic streams",
    "live": "computed when this page loads",
}


def load_sources(tests_dir: Path = TESTS_DIR) -> dict[str, Any]:
    """Read every source JSON; a missing or unreadable file becomes None."""
    out: dict[str, Any] = {}
    for key, name in SOURCES.items():
        try:
            out[key] = json.loads((tests_dir / name).read_text(encoding="utf-8"))
        except FileNotFoundError:
            out[key] = None
        except Exception as exc:  # noqa: BLE001 - shown as "not available", never as a number
            logging.getLogger("triage.paper").warning("could not read %s: %s", name, exc)
            out[key] = None
    return out


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
MATCH, DIFFERS, MISSING, TEXT = "match", "differs", "not available", "described"


def _decimals(s: str) -> int:
    s = s.rstrip("%")
    return len(s.split(".", 1)[1]) if "." in s else 0


def format_like(paper: str, value: float) -> str:
    """Format `value` the way the paper prints `paper`: '4.9%' for 0.0493,
    '0.169' for 0.16901, '251' for 251. Half-up rounding, like a person."""
    dec = _decimals(paper)
    q = Decimal(1).scaleb(-dec)
    if paper.strip().endswith("%"):
        return f"{(Decimal(str(value)) * 100).quantize(q, rounding=ROUND_HALF_UP)}%"
    return f"{Decimal(str(value)).quantize(q, rounding=ROUND_HALF_UP)}"


@dataclass(frozen=True)
class Cell:
    """One number (or short statement) the paper reports."""

    paper: str
    source: str  # key of SOURCES, or "live"
    get: Callable[[dict], Any]
    # For statements that are not a single number: turn the source value into
    # (observed text, agrees?) instead of formatting it like the paper.
    judge: Optional[Callable[[Any], tuple[str, Optional[bool]]]] = None


@dataclass(frozen=True)
class Result:
    paper: str
    observed: str
    status: str  # MATCH | DIFFERS | MISSING | TEXT (shown, not measured)
    source: str


def compare(cell: Cell, sources: dict[str, Any]) -> Result:
    data = sources.get(cell.source)
    if data is None:
        return Result(cell.paper, "—", MISSING, cell.source)
    try:
        value = cell.get(data)
    except (KeyError, IndexError, TypeError, StopIteration):
        return Result(cell.paper, "—", MISSING, cell.source)
    if value is None:
        return Result(cell.paper, "—", MISSING, cell.source)
    if cell.judge is not None:
        observed, ok = cell.judge(value)
        status = TEXT if ok is None else (MATCH if ok else DIFFERS)
        return Result(cell.paper, observed, status, cell.source)
    observed = format_like(cell.paper, float(value))
    return Result(cell.paper, observed, MATCH if observed == cell.paper.strip() else DIFFERS, cell.source)


@dataclass(frozen=True)
class Row:
    label: str
    cells: list[Cell]


@dataclass(frozen=True)
class PaperTable:
    key: str
    title: str
    caption: str
    columns: list[str]
    rows: list[Row]
    note: str = ""


@dataclass(frozen=True)
class Claim:
    where: str
    claim: str
    cell: Cell


# ---------------------------------------------------------------------------
# Getters
# ---------------------------------------------------------------------------
def _stage(stage: str, metric: str) -> Callable[[dict], Any]:
    return lambda d: next(s for s in d["stages"] if s["stage"] == stage)[metric]


def _policy(policy: str, metric: str) -> Callable[[dict], Any]:
    return lambda d: d["strategies"][policy]["with_negative_evidence"][metric]


def _alpha(alpha: float, metric: str) -> Callable[[dict], Any]:
    return lambda d: next(r for r in d["alpha_sweep"] if abs(r["alpha"] - alpha) < 1e-9)[metric]


def _mode(mode: str, metric: str) -> Callable[[dict], Any]:
    return lambda d: d["modes"][mode][metric]


def _false_alarms(noise: str) -> Callable[[dict], Any]:
    return lambda d: next(r for r in d["detection"]
                          if r["noise"] == noise and r["outbreak_extra_cases"] == 0)["false_alarms_per_area_week"]


def _min_detection_at_8_plus(d: dict) -> float:
    rates = [r["detection_rate"] for r in d["detection"] if r["outbreak_extra_cases"] >= 8]
    return min(rates) if rates else None


def _judge_every_cluster(v: float) -> tuple[str, bool]:
    return f"detected in {v:.0%} of runs with 8+ extra cases", v == 1.0


# Surveillance tool -> the wording the paper uses for it (Table 1).
_TOOL_NAMES = {"query_cases": "case list", "check_facility_capacity": "facility capacity",
               "notify_health_workers": "message to health workers", "log_escalation": "escalation record"}


def _judge_dependence(v: str) -> tuple[str, bool]:
    if v == "none":
        return "none (no import of the decision rules, direct or indirect)", True
    if v.startswith("no direct import"):
        return ("no direct import (the automated check passes), but the decision rules are loaded "
                "indirectly through the shared language-model module"), False
    return v, False


def _described(v: Any) -> tuple[str, None]:
    """A statement the page shows but cannot measure."""
    return str(v), None


# ---------------------------------------------------------------------------
# The paper's tables
# ---------------------------------------------------------------------------
TABLE_1 = PaperTable(
    key="table1",
    title="Table 1 · Adding a capability without touching the decision path",
    caption="Outbreak surveillance added through the shared case record (Section 4.5).",
    columns=["Observed"],
    rows=[
        Row("Changes to the urgency-decision path", [Cell("none", "live", lambda d: "a code-history fact; not measurable on this page", _described)]),
        Row("How it reads data", [Cell("through the shared case record only", "live",
                                       lambda d: "the recorded case stream (plus the facility directory and messaging interface)", _described)]),
        Row("Dependence on the decision logic", [Cell("none (checked automatically)", "live", lambda d: d["decision_core_dependence"],
                                                      _judge_dependence)]),
        Row("Alert on a stream containing one injected outbreak", [Cell("raised, for the right cluster", "live", lambda d: d["outbreak_alerts"],
                                                                        lambda v: (v, v == "1 alert: Anchetty / Gastroenteritis"))]),
        Row("Alert on a stream with no outbreak", [Cell("none", "live", lambda d: d["flat_alerts"], lambda v: ("none" if v == 0 else f"{v} alert(s)", v == 0))]),
        Row("Actions on an alert", [Cell("case list, facility capacity, message to health workers, escalation record", "live",
                                         lambda d: d["alert_tools"],
                                         lambda v: (", ".join(_TOOL_NAMES.get(t, t) for t in v),
                                                    v == ["query_cases", "check_facility_capacity", "notify_health_workers", "log_escalation"]))]),
        Row("Detection over 540 synthetic streams", [Cell("540", "surveillance", lambda d: sum(r["runs"] for r in d["detection"]))]),
        Row("· every cluster of 8+ extra cases", [Cell("every cluster", "surveillance", _min_detection_at_8_plus, _judge_every_cluster)]),
        Row("· false alarms per village-week, lowest noise", [Cell("0.7%", "surveillance", _false_alarms("low"))]),
        Row("· false alarms per village-week, highest noise", [Cell("30.0%", "surveillance", _false_alarms("high"))]),
    ],
    note="The paper's single row 'every cluster of 8+ extra cases; false alarms 0.7%–30.0% per village-week as "
         "background noise rises' is split into its three numbers here. False alarms are read from the streams "
         "with no injected outbreak.",
)

TABLE_3 = PaperTable(
    key="table3",
    title="Table 3 · A prompted model alone versus the full framework",
    caption="Same 304 cases. Figure 10 plots the same four numbers.",
    columns=["under-call ↓", "over-call ↓"],
    rows=[
        Row("Prompted model alone (with a safety instruction)", [
            Cell("0.169", "llm", lambda d: d["triage_baseline"]["under_triage_rate_emergency_severe"]),
            Cell("0.827", "llm", lambda d: d["triage_baseline"]["over_triage_rate_mild_moderate"])]),
        Row("The framework (shipped, with follow-up)", [
            Cell("0.049", "followup_production", lambda d: d["under_triage_after"]),
            Cell("0.049", "followup_production", lambda d: d["over_triage_after"])]),
    ],
)

TABLE_4 = PaperTable(
    key="table4",
    title="Table 4 · Building the framework one element at a time",
    caption="Each row adds one element to the row above; the last row is the shipped code with its threshold "
            "fitted on training folds only. Figures 11 and 12 plot the same rows (C0–C6).",
    columns=["under-call ↓", "over-call ↓"],
    rows=[
        Row("Prompted model alone", [Cell("0.169", "composed", _stage("C0", "misses_urgent")), Cell("0.827", "composed", _stage("C0", "over_calls"))]),
        Row("+ structured decision", [Cell("0.092", "composed", _stage("C1", "misses_urgent")), Cell("0.068", "composed", _stage("C1", "over_calls"))]),
        Row("+ ability to abstain", [Cell("0.092", "composed", _stage("C2a", "misses_urgent")), Cell("0.068", "composed", _stage("C2a", "over_calls"))]),
        Row("+ weighting of emergencies within the set", [Cell("0.063", "composed", _stage("C2", "misses_urgent")), Cell("0.068", "composed", _stage("C2", "over_calls"))]),
        Row("+ cautious labelling of uncertain cases", [Cell("0.000", "composed", _stage("C3", "misses_urgent")), Cell("0.216", "composed", _stage("C3", "over_calls"))]),
        Row("+ active follow-up (full framework)", [Cell("0.021", "composed", _stage("C4", "misses_urgent")), Cell("0.056", "composed", _stage("C4", "over_calls"))]),
        Row("shipped code, threshold fitted on training folds only", [Cell("0.049", "composed", _stage("C5", "misses_urgent")), Cell("0.049", "composed", _stage("C5", "over_calls"))]),
    ],
)

TABLE_5 = PaperTable(
    key="table5",
    title="Table 5 · Active follow-up",
    caption="“Resolved” is the fraction of initially uncertain cases ending at a single condition. The first three "
            "rows compare policies under one protocol; the last row is the shipped code. Figure 13 plots the same rows.",
    columns=["Resolved", "Mean questions", "over-call ↓"],
    rows=[
        Row("Most-frequent symptom", [Cell("0.427", "followup", _policy("frequency", "resolution_rate_of_uncertain")),
                                      Cell("2.62", "followup", _policy("frequency", "mean_questions_on_uncertain")),
                                      Cell("0.105", "followup", _policy("frequency", "over_triage_after"))]),
        Row("Random useful symptom", [Cell("0.583", "followup", _policy("random", "resolution_rate_of_uncertain")),
                                      Cell("2.45", "followup", _policy("random", "mean_questions_on_uncertain")),
                                      Cell("0.086", "followup", _policy("random", "over_triage_after"))]),
        Row("Most-informative symptom (ours)", [Cell("0.748", "followup", _policy("selector", "resolution_rate_of_uncertain")),
                                                Cell("2.15", "followup", _policy("selector", "mean_questions_on_uncertain")),
                                                Cell("0.056", "followup", _policy("selector", "over_triage_after"))]),
        Row("Most-informative, as shipped (held-out threshold)", [
            Cell("0.831", "followup_production", lambda d: d["resolution_rate_of_uncertain"]),
            Cell("1.93", "followup_production", lambda d: d["mean_questions_on_uncertain"]),
            Cell("0.049", "followup_production", lambda d: d["over_triage_after"])]),
    ],
)

TABLE_A1 = PaperTable(
    key="tableA1",
    title="Table A1 · Varying the gate's error level, before follow-up",
    caption="Under-call stays within the chosen level throughout; “falls back” is the fraction of cases where no "
            "condition cleared the threshold.",
    columns=["under-call", "over-call", "commits", "falls back"],
    rows=[
        Row(label, [Cell(u, "sensitivity", _alpha(a, "under_triage_rate_emergency_severe")),
                    Cell(o, "sensitivity", _alpha(a, "over_triage_rate_mild_moderate")),
                    Cell(c, "sensitivity", _alpha(a, "coverage_confident_fraction")),
                    Cell(f, "sensitivity", _alpha(a, "lac_empty_fallback_rate"))])
        for label, a, u, o, c, f in (
            ("0.01", 0.01, "0.000", "0.173", "0.69", "0.00"),
            ("0.02", 0.02, "0.007", "0.142", "0.74", "0.00"),
            ("0.05", 0.05, "0.028", "0.124", "0.81", "0.13"),
            ("0.10 (shipped)", 0.10, "0.000", "0.216", "0.66", "0.34"),
            ("0.20", 0.20, "0.000", "0.265", "0.58", "0.42"),
        )
    ],
)

TABLE_A2 = PaperTable(
    key="tableA2",
    title="Table A2 · The framework run end to end from messages",
    caption="Simulated follow-up answers, thresholds fitted on training folds.",
    columns=["symptoms read correctly", "under-call", "over-call"],
    rows=[
        Row("clean English, n=304", [Cell("0.99", "end_to_end", _mode("canonical", "token_recall")),
                                     Cell("0.000", "end_to_end", _mode("canonical", "end_to_end_under_triage")),
                                     Cell("0.210", "end_to_end", _mode("canonical", "end_to_end_over_triage"))]),
        Row("clean English, with follow-up", [Cell("0.99", "end_to_end", _mode("canonical", "token_recall")),
                                              Cell("0.035", "end_to_end", _mode("canonical", "end_to_end_with_followup_under_triage")),
                                              Cell("0.086", "end_to_end", _mode("canonical", "end_to_end_with_followup_over_triage"))]),
        Row("lay, code-mixed, n=83", [Cell("0.95", "end_to_end", _mode("lay", "token_recall")),
                                      Cell("0.000", "end_to_end", _mode("lay", "end_to_end_under_triage")),
                                      Cell("0.790", "end_to_end", _mode("lay", "end_to_end_over_triage"))]),
        Row("lay, code-mixed, with follow-up", [Cell("0.95", "end_to_end", _mode("lay", "token_recall")),
                                                Cell("0.078", "end_to_end", _mode("lay", "end_to_end_with_followup_under_triage")),
                                                Cell("0.368", "end_to_end", _mode("lay", "end_to_end_with_followup_over_triage"))]),
    ],
)

TABLES = [TABLE_1, TABLE_3, TABLE_4, TABLE_5, TABLE_A1, TABLE_A2]  # paper order

# Numbers the paper states in its text (abstract, Sections 4 and 6, appendices).
CLAIMS = [
    Claim("Abstract, §6", "benchmark cases", Cell("304", "oos", lambda d: d["n"])),
    Claim("§6", "urgent cases in the benchmark", Cell("142", "oos", lambda d: d["emergency_severe_n"])),
    Claim("§6", "routine cases in the benchmark", Cell("162", "oos", lambda d: d["mild_moderate_n"])),
    Claim("Abstract", "prompted model: urgent cases under-called", Cell("16.9%", "llm", lambda d: d["triage_baseline"]["under_triage_rate_emergency_severe"])),
    Claim("Abstract", "prompted model: routine cases over-called", Cell("82.7%", "llm", lambda d: d["triage_baseline"]["over_triage_rate_mild_moderate"])),
    Claim("Abstract", "framework as shipped: under-call", Cell("4.9%", "followup_production", lambda d: d["under_triage_after"])),
    Claim("Abstract", "framework as shipped: over-call", Cell("4.9%", "followup_production", lambda d: d["over_triage_after"])),
    Claim("Abstract, §4.3", "uncertain cases settled by follow-up (shipped)", Cell("83%", "followup_production", lambda d: d["resolution_rate_of_uncertain"])),
    Claim("Abstract, §4.3", "questions on average (shipped)", Cell("1.9", "followup_production", lambda d: d["mean_questions_on_uncertain"])),
    Claim("§4.1", "labelled phrases used to calibrate the match threshold", Cell("80", "threshold_cv", lambda d: d["sample_size"])),
    Claim("§4.1", "symptom-matching accuracy under cross-validation", Cell("96.3%", "threshold_cv", lambda d: d["kfold"]["accuracy"])),
    Claim("§4.2", "Naive Bayes expected calibration error, short messages", Cell("0.03", "nb_vs_lr", lambda d: d["models"]["naive_bayes"]["ece"])),
    Claim("§4.2", "Naive Bayes accuracy", Cell("0.81", "nb_vs_lr", lambda d: d["models"]["naive_bayes"]["top1_accuracy"])),
    Claim("§4.2", "logistic regression (short subsets) accuracy, at similar calibration (C=10)",
          Cell("0.90", "nb_vs_lr", lambda d: d["models"]["logreg_short_C=10"]["top1_accuracy"])),
    Claim("§4.2", "conformal error level", Cell("10%", "oos", lambda d: d["alpha"])),
    Claim("§4.2", "cases where the set falls back to every candidate", Cell("34%", "oos", lambda d: d["lac_empty_fallback_rate"])),
    Claim("Appendix A", "same fallback, stated precisely", Cell("33.9%", "sensitivity", _alpha(0.10, "lac_empty_fallback_rate"))),
    Claim("§6", "prompted model labels 'severe'", Cell("251", "llm", lambda d: d["triage_baseline"]["label_distribution"]["SEVERE"])),
    Claim("§6", "prompted model responses that were malformed", Cell("0.0%", "llm", lambda d: d["triage_baseline"]["invalid_response_rate"])),
    Claim("§6", "shipped code under-call before follow-up", Cell("2.1%", "followup_production", lambda d: d["under_triage_before"])),
    Claim("§6", "shipped code under-call after follow-up", Cell("4.9%", "followup_production", lambda d: d["under_triage_after"])),
    Claim("§6", "selector resolves (denials counted)", Cell("74.8%", "followup", _policy("selector", "resolution_rate_of_uncertain"))),
    Claim("§6", "selector mean questions", Cell("2.15", "followup", _policy("selector", "mean_questions_on_uncertain"))),
    Claim("§6", "selector ends at the correct condition", Cell("67.0%", "followup", _policy("selector", "resolved_correctly_rate"))),
    Claim("§6", "shipped: resolves", Cell("83.1%", "followup_production", lambda d: d["resolution_rate_of_uncertain"])),
    Claim("§6", "shipped: ends at the correct condition", Cell("67.5%", "followup_production", lambda d: d["resolved_correctly_rate"])),
    Claim("§6", "shipped: over-call before follow-up", Cell("17.9%", "followup_production", lambda d: d["over_triage_before"])),
    Claim("§6", "shipped: over-call after follow-up", Cell("4.9%", "followup_production", lambda d: d["over_triage_after"])),
    Claim("§6", "selector with only 'yes' counted: resolves", Cell("19.4%", "followup",
          lambda d: d["strategies"]["selector"]["present_only_production"]["resolution_rate_of_uncertain"])),
    Claim("§6", "random question with only 'yes' counted: resolves", Cell("29.1%", "followup",
          lambda d: d["strategies"]["random"]["present_only_production"]["resolution_rate_of_uncertain"])),
    Claim("§6", "end to end with follow-up: under-call, clean messages", Cell("3.5%", "end_to_end", _mode("canonical", "end_to_end_with_followup_under_triage"))),
    Claim("§6", "end to end with follow-up: under-call, lay code-mixed", Cell("7.8%", "end_to_end", _mode("lay", "end_to_end_with_followup_under_triage"))),
    Claim("§6", "same message sent repeatedly gets the same decision", Cell("100%", "robustness", lambda d: d["decision_consistency"]["repeat_label_agreement"])),
    Claim("§6", "different phrasings get the same decision", Cell("70%", "robustness", lambda d: d["decision_consistency"]["paraphrase_label_agreement"])),
    Claim("§6", "hedged replies taken as an answer", Cell("0%", "robustness", lambda d: d["reply_coverage"]["hedge_coercion_rate"])),
    Claim("§6", "replies read as their opposite", Cell("0%", "robustness", lambda d: d["reply_coverage"]["misread_rate"])),
    Claim("Appendix B", "lay messages", Cell("83", "end_to_end", _mode("lay", "n"))),
    Claim("Appendix B", "lay messages that are routine", Cell("19", "end_to_end", _mode("lay", "mild_moderate_n"))),
]

# Table 2 is a comparison of design properties, not of measurements.
TABLE_2_COLUMNS = ["Prompted model", "Plain classifier", "Framework"]
TABLE_2 = [
    ("Reads code-mixed free text", "✓", "✗", "✓"),
    ("Holds uncertainty as a set", "✗", "✗", "✓"),
    ("Can decline to decide (abstain or defer)", "✗", "✗", "✓"),
    ("Asks a targeted follow-up question", "✗", "✗", "✓"),
    ("Keeps under-calls within a stated bound", "✗", "✗", "✓"),
    ("Decision is deterministic and auditable", "✗", "✓", "✓"),
    ("Takes new capabilities without core changes", "✗", "✗", "✓"),
]


def all_cells() -> list[tuple[str, str, Cell]]:
    """(where, label, cell) for every number on the page, tables and text."""
    out = []
    for t in TABLES:
        for r in t.rows:
            for col, c in zip(t.columns, r.cells):
                out.append((t.title.split(" · ")[0], f"{r.label} — {col}", c))
    for cl in CLAIMS:
        out.append((cl.where, cl.claim, cl.cell))
    return out


# ---------------------------------------------------------------------------
# Facts computed on the spot (Table 1)
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent / "app"
DECISION_CORE = "app.rules_engine"


def _module_file(module: str) -> Optional[Path]:
    base = APP_DIR.parent / Path(*module.split("."))
    for p in (base.with_suffix(".py"), base / "__init__.py"):
        if p.exists():
            return p
    return None


def _app_imports_of(module: str, path: Path) -> set[str]:
    """Every app.* module `path` imports, at module level or inside functions."""
    import ast

    pkg = module.split(".")[:-1] if path.name != "__init__.py" else module.split(".")
    out: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                parts = pkg[: len(pkg) - node.level + 1] + (node.module.split(".") if node.module else [])
                name = ".".join(parts)
            else:
                name = node.module or ""
            if name.startswith("app"):
                out.add(name)
                for alias in node.names:  # "from app.x import y" where y is a module
                    if _module_file(f"{name}.{alias.name}"):
                        out.add(f"{name}.{alias.name}")
        elif isinstance(node, ast.Import):
            out.update(a.name for a in node.names if a.name.startswith("app"))
    return out


def surveillance_decision_dependence() -> str:
    """'none', or how the surveillance package reaches the urgency rules engine
    (directly, or through which chain of imports)."""
    surv = {f"app.surveillance.{p.stem}" if p.stem != "__init__" else "app.surveillance"
            for p in (APP_DIR / "surveillance").glob("*.py")}
    parent: dict[str, Optional[str]] = {m: None for m in surv}
    stack = list(surv)
    while stack:
        m = stack.pop()
        f = _module_file(m)
        if f is None:
            continue
        for dep in _app_imports_of(m, f):
            if dep not in parent:
                parent[dep] = m
                stack.append(dep)
    if DECISION_CORE not in parent:
        return "none"
    chain, m = [], DECISION_CORE
    while m is not None:
        chain.append(m)
        m = parent[m]
    chain.reverse()
    if len(chain) == 2:
        return f"direct import ({chain[0]})"
    return "no direct import (the automated check passes), but loaded indirectly: " + " → ".join(chain)


def surveillance_demo_facts() -> dict[str, Any]:
    """Run the surveillance agent on the demonstration stream with and without
    its injected outbreak, in memory (nothing is saved or sent)."""
    from app.surveillance.agent import SurveillanceAgent
    from app.surveillance.demo_stream import generate_demo_stream
    from app.surveillance.state import SurveillanceState

    def run(outbreak: bool):
        agent = SurveillanceAgent(state=SurveillanceState(":memory:"))
        return agent.run(generate_demo_stream(weeks=8, outbreak=outbreak), is_demonstration=True)

    with_ob, flat = run(True), run(False)
    alerts = [a for a in with_ob.alerts if a.level.value == "ALERT"]
    described = "; ".join(f"{a.area} / {a.disease}" for a in alerts) or "none"
    return {
        "outbreak_alerts": f"{len(alerts)} alert{'s' if len(alerts) != 1 else ''}: {described}",
        "flat_alerts": len([a for a in flat.alerts if a.level.value == "ALERT"]),
        "alert_tools": [c.tool for c in alerts[0].actions] if alerts else [],
    }


def live_facts() -> dict[str, Any]:
    facts = {"decision_core_dependence": surveillance_decision_dependence()}
    facts.update(surveillance_demo_facts())
    return facts


# ---------------------------------------------------------------------------
# Beyond the paper: how precise the headline numbers are, and a stronger
# prompted model. Not printed in the paper; shown in their own section.
# ---------------------------------------------------------------------------
STRONGER_MODEL = "llama3.1:8b"
STRONGER_BASELINE_FILE = "eval_llm_results_llama3_1_8b.json"


def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n and n > 0, got k={k}, n={n}")
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class Proportion:
    """A headline rate and its denominator, each read from a saved run."""

    label: str
    paper: str
    rate: tuple[str, Callable[[dict], Any]]  # (source key, getter)
    n: tuple[str, Callable[[dict], Any]]


_TB = lambda d: d["triage_baseline"]  # noqa: E731
INTERVALS = [
    Proportion("Prompted model: urgent cases under-called", "16.9%",
               ("llm", lambda d: _TB(d)["under_triage_rate_emergency_severe"]), ("oos", lambda d: d["emergency_severe_n"])),
    Proportion("Prompted model: routine cases over-called", "82.7%",
               ("llm", lambda d: _TB(d)["over_triage_rate_mild_moderate"]),
               ("llm", lambda d: _TB(d)["n_scored"] - _TB(d)["emergency_severe_n"])),
    Proportion("Framework as shipped: urgent cases under-called", "4.9%",
               ("followup_production", lambda d: d["under_triage_after"]), ("oos", lambda d: d["emergency_severe_n"])),
    Proportion("Framework as shipped: routine cases over-called", "4.9%",
               ("followup_production", lambda d: d["over_triage_after"]), ("oos", lambda d: d["mild_moderate_n"])),
    Proportion("Uncertain cases settled by follow-up (shipped)", "83%",
               ("followup_production", lambda d: d["resolution_rate_of_uncertain"]),
               ("followup_production", lambda d: d["n_started_uncertain"])),
    Proportion("Symptom matching, cross-validated", "96.3%",
               ("threshold_cv", lambda d: d["kfold"]["accuracy"]), ("threshold_cv", lambda d: d["sample_size"])),
    Proportion("End to end with follow-up: under-call, clean messages", "3.5%",
               ("end_to_end", _mode("canonical", "end_to_end_with_followup_under_triage")),
               ("end_to_end", _mode("canonical", "emergency_severe_n"))),
    Proportion("End to end with follow-up: under-call, lay code-mixed", "7.8%",
               ("end_to_end", _mode("lay", "end_to_end_with_followup_under_triage")),
               ("end_to_end", _mode("lay", "emergency_severe_n"))),
    Proportion("Same message sent repeatedly gets the same decision", "100%",
               ("robustness", lambda d: d["decision_consistency"]["repeat_label_agreement"]),
               ("robustness", lambda d: d["decision_consistency"]["repeat_cases"])),
    Proportion("Different phrasings get the same decision", "70%",
               ("robustness", lambda d: d["decision_consistency"]["paraphrase_label_agreement"]),
               ("robustness", lambda d: d["decision_consistency"]["paraphrase_cases"])),
]


def _pct(x: float) -> str:
    return f"{Decimal(str(x * 100)).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"


def count_and_interval(p: Proportion, sources: dict[str, Any]) -> Optional[dict]:
    """{k, n, rate, low, high} rebuilt from the saved runs, or None when a run is
    missing or its rate is not an exact count over that denominator."""
    try:
        rate = float(p.rate[1](sources[p.rate[0]]))
        n = int(p.n[1](sources[p.n[0]]))
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    k = round(rate * n)
    if n <= 0 or abs(k / n - rate) > 0.00051:  # saved rates are rounded to 4 decimals
        return None
    low, high = wilson_interval(k, n)
    return {"k": k, "n": n, "rate": k / n, "low": low, "high": high}


def interval_rows(sources: dict[str, Any]) -> list[dict]:
    rows = []
    for p in INTERVALS:
        c = count_and_interval(p, sources)
        rows.append({"Figure": p.label, "Paper": p.paper,
                     "Count": f"{c['k']} of {c['n']}" if c else "—",
                     "95% interval": f"{_pct(c['low'])} – {_pct(c['high'])}" if c else "not available"})
    return rows


def load_stronger_baseline(tests_dir: Path = TESTS_DIR) -> Optional[dict]:
    try:
        return json.loads((tests_dir / STRONGER_BASELINE_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except Exception as exc:  # noqa: BLE001
        logging.getLogger("triage.paper").warning("could not read %s: %s", STRONGER_BASELINE_FILE, exc)
        return None


def baseline_comparison_rows(sources: dict[str, Any], stronger: Optional[dict]) -> list[dict]:
    """The paper's prompted model, the stronger one, and the shipped framework, on
    the same 304 held-out cases, each rate with its 95% interval."""
    if not stronger or sources.get("oos") is None:
        return []

    def cell(rate, n):
        k = round(rate * n)
        lo, hi = wilson_interval(k, n)
        return f"{_pct(k / n)} ({_pct(lo)} – {_pct(hi)})"

    out = []
    for name, d in ((sources.get("llm") or {}).get("model", "prompted model (paper)"), sources.get("llm")), \
                   (stronger.get("model", STRONGER_MODEL), stronger):
        if not d:
            continue
        tb = d["triage_baseline"]
        n_urgent = tb["emergency_severe_n"]  # each model's own scored cases (a dropped reply leaves one out)
        out.append({"Approach": f"Prompted model alone: {name}",
                    "Urgent under-called": cell(tb["under_triage_rate_emergency_severe"], n_urgent),
                    "Routine over-called": cell(tb["over_triage_rate_mild_moderate"], tb["n_scored"] - n_urgent),
                    "Malformed replies": _pct(tb["invalid_response_rate"])})
    fp = sources.get("followup_production")
    n_urgent, n_routine = sources["oos"]["emergency_severe_n"], sources["oos"]["mild_moderate_n"]
    if fp:
        out.append({"Approach": "Framework as shipped (llama3.2:3b reads the message only)",
                    "Urgent under-called": cell(fp["under_triage_after"], n_urgent),
                    "Routine over-called": cell(fp["over_triage_after"], n_routine),
                    "Malformed replies": "n/a"})
    return out


PUBLIC_MESSAGES_FILE = "eval_public_messages_results.json"


def load_public_messages(tests_dir: Path = TESTS_DIR) -> Optional[dict]:
    try:
        return json.loads((tests_dir / PUBLIC_MESSAGES_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except Exception as exc:  # noqa: BLE001
        logging.getLogger("triage.paper").warning("could not read %s: %s", PUBLIC_MESSAGES_FILE, exc)
        return None


def public_message_rows(ev: Optional[dict]) -> list[dict]:
    """The shipped pipeline on messages people wrote (tests/evaluate_public_messages.py)."""
    if not ev:
        return []

    def with_ci(rate, n):
        if rate is None or not n:
            return "—"
        k = round(rate * n)
        lo, hi = wilson_interval(k, n)
        return f"{_pct(k / n)} ({_pct(lo)} – {_pct(hi)}), {k} of {n}"

    return [
        {"Measure": "Urgent cases under-called ('need more information' counted as a miss)",
         "Result": with_ci(ev["under_call_rate_urgent"], ev["n_urgent"])},
        {"Measure": "Urgent cases under-called ('need more information' = handed to a health worker)",
         "Result": with_ci(ev["under_call_rate_urgent_handover_ok"], ev["n_urgent"])},
        {"Measure": "Routine cases over-called", "Result": with_ci(ev["over_call_rate_routine"], ev["n_routine"])},
        {"Measure": "Exact urgency level", "Result": with_ci(ev["exact_level_rate"], ev["n"])},
        {"Measure": "True disease among the possible conditions", "Result": with_ci(ev["true_disease_in_set_rate"], ev["n"])},
        {"Measure": "'Need more information'", "Result": with_ci(ev["need_more_information_rate"], ev["n"])},
        {"Measure": "Messages the model could not read", "Result": f"{ev['extraction_failures']} of {ev['n']}"},
    ]
