"""
IMNCI Rules Engine -- deterministic, auditable, no LLM anywhere in this file.

Three routes, selected by age (see classify()):
  - Young infant (age_months < 2): no validated WHO IMCI young-infant
    ruleset is implemented yet -- escalated to human review
    (INCOMPLETE_ASSESSMENT / condition="YOUNG_INFANT_NO_VALIDATED_RULESET")
    rather than guessed at or misapplied with child/adult logic. Never
    routed to the dataset classifier under any circumstance -- see the
    branch itself, at the top of classify(), for why.
  - Pediatric IMNCI (age 2mo-5yr): the original fixed clinical rules below.
    Malnutrition/anaemia charts are explicitly NOT yet implemented -- see
    Step 2 of the build order.
  - Adult/elderly/out-of-band (age >=60mo, or age_group ADULT/ELDERLY with
    no exact age): routed to app.disease_classifier.classify_via_dataset(),
    the dataset-driven disease classifier built from the user-supplied
    disease/symptom CSVs. See classify_via_dataset()'s docstring below.

Implements (for the 2-month-to-5-year child age band; young infant 0-<2mo
and malnutrition/anaemia charts are explicitly NOT yet implemented -- see
Step 2 of the build order):
  - Danger-sign completeness check (Step 3): a hard gate that runs before
    any clinical classification and produces INCOMPLETE_ASSESSMENT as a
    distinct state, never silently defaulting missing signs to "absent".
  - General danger-sign classification -> EMERGENCY.
  - Cough / difficult breathing classification (fast-breathing cutoffs,
    chest indrawing, stridor).
  - Diarrhea / dehydration classification (two-of-the-following logic).
  - most_severe_wins: explicit, testable multi-condition conflict
    resolution (Step 2) -- this is a real function, not classification
    order/whichever-check-happens-to-run-last.

Every classification function returns a ClassificationResult carrying a
`reasoning` list (one entry per rule that fired) so the decision is
traceable end to end, per the "no black-box scoring outside the two LLM
agents" constraint.
"""
from __future__ import annotations

from typing import Optional

from app.disease_classifier import get_default_classifier, severity_for_disease
from app.emergency_scorer import score_emergency
from app.schemas import (
    AgeGroup,
    ClassificationLabel,
    ClassificationResult,
    ExtractedCase,
    SEVERITY_RANK,
)

# WHO IMCI fast-breathing cutoffs (breaths/minute), child 2mo-<5yr band.
FAST_BREATHING_CUTOFF_2_TO_12_MONTHS = 50
FAST_BREATHING_CUTOFF_12_MONTHS_TO_5_YEARS = 40

# Age band this module implements. Cases outside it are out of scope and
# must be flagged, not silently misclassified with adult/young-infant logic.
MODULE_AGE_MIN_MONTHS = 2
MODULE_AGE_MAX_MONTHS = 60


def check_danger_sign_completeness(case: ExtractedCase) -> Optional[ClassificationResult]:
    """Hard gate (Step 3). Returns an INCOMPLETE_ASSESSMENT result if any of
    the four general danger-sign fields is None ("not assessed"). Returns
    None (i.e. "proceed") only if all four are explicitly True/False.

    IMPORTANT ordering note: this gate exists to protect the case where we
    might be about to conclude "no danger signs" without having actually
    checked all four -- it is NOT meant to delay an EMERGENCY call when one
    danger sign is already confirmed True. classify() below calls
    classify_danger_signs() first for exactly that reason: one confirmed
    danger sign is sufficient to act on immediately, regardless of whether
    the other three were ever asked about. Only when no danger sign has
    been confirmed True does completeness become the safety-relevant
    question ("are we sure there really isn't one?").
    """
    missing = case.danger_signs.missing_fields()
    if missing:
        return ClassificationResult(
            label=ClassificationLabel.INCOMPLETE_ASSESSMENT,
            condition="DANGER_SIGNS_NOT_FULLY_ASSESSED",
            reasoning=[
                f"danger sign field(s) not assessed (None, not False): {missing}",
                "IMCI requires all four general danger signs to be explicitly "
                "checked before any classification is considered safe; "
                "returning INCOMPLETE_ASSESSMENT rather than assuming absence.",
            ],
            missing_fields=missing,
            case_id=case.case_id,
        )
    return None


def classify_danger_signs(case: ExtractedCase) -> Optional[ClassificationResult]:
    """Assumes completeness already checked. Returns EMERGENCY if any
    danger sign is present, else None (this axis contributes nothing)."""
    ds = case.danger_signs
    if ds.any_true():
        fired = [
            name
            for name, v in (
                ("not_able_to_drink_or_breastfeed", ds.not_able_to_drink_or_breastfeed),
                ("vomits_everything", ds.vomits_everything),
                ("convulsions", ds.convulsions),
                ("lethargic_or_unconscious", ds.lethargic_or_unconscious),
            )
            if v is True
        ]
        return ClassificationResult(
            label=ClassificationLabel.EMERGENCY,
            condition="GENERAL_DANGER_SIGN",
            reasoning=[f"danger sign(s) present: {fired}", "any true danger sign -> EMERGENCY"],
            case_id=case.case_id,
        )
    return None


def _fast_breathing_cutoff_for_age(age_months: int) -> int:
    if age_months < 12:
        return FAST_BREATHING_CUTOFF_2_TO_12_MONTHS
    return FAST_BREATHING_CUTOFF_12_MONTHS_TO_5_YEARS


def classify_cough_or_difficult_breathing(case: ExtractedCase) -> Optional[ClassificationResult]:
    """Returns None if cough/difficult breathing was not reported/assessed
    at all (present is None or False) -- this axis is not applicable."""
    cough = case.cough
    if cough is None or cough.present is not True:
        return None

    reasoning: list[str] = ["cough/difficult breathing present"]

    if cough.chest_indrawing is True or cough.stridor_when_calm is True:
        signs = [
            n
            for n, v in (("chest_indrawing", cough.chest_indrawing), ("stridor_when_calm", cough.stridor_when_calm))
            if v is True
        ]
        reasoning.append(f"exam-only severe sign(s) present: {signs} -> SEVERE")
        return ClassificationResult(
            label=ClassificationLabel.SEVERE,
            condition="SEVERE_PNEUMONIA_OR_SEVERE_DISEASE",
            reasoning=reasoning,
            case_id=case.case_id,
        )

    if cough.breaths_per_minute is not None and case.age_months is not None:
        if MODULE_AGE_MIN_MONTHS <= case.age_months < MODULE_AGE_MAX_MONTHS:
            cutoff = _fast_breathing_cutoff_for_age(case.age_months)
            reasoning.append(
                f"breaths_per_minute={cough.breaths_per_minute}, age_months={case.age_months}, cutoff={cutoff}"
            )
            if cough.breaths_per_minute >= cutoff:
                reasoning.append("breathing rate >= age-appropriate cutoff -> MODERATE (pneumonia)")
                return ClassificationResult(
                    label=ClassificationLabel.MODERATE,
                    condition="PNEUMONIA",
                    reasoning=reasoning,
                    case_id=case.case_id,
                )

    reasoning.append(
        "no chest indrawing/stridor, and breathing rate either not fast or not assessable -> MILD"
    )
    return ClassificationResult(
        label=ClassificationLabel.MILD,
        condition="COUGH_OR_COLD",
        reasoning=reasoning,
        case_id=case.case_id,
    )


def _dehydration_signs(case: ExtractedCase) -> tuple[dict, dict]:
    """The WHO IMCI 'severe' and 'some' dehydration sign tiers (field -> value)."""
    d = case.diarrhea
    severe = {
        "lethargic_or_unconscious": case.danger_signs.lethargic_or_unconscious,  # shared sign, not duplicated
        "sunken_eyes": d.sunken_eyes,
        "drinks_poorly_or_not_able": d.drinks_poorly_or_not_able,
        "skin_pinch_goes_back_very_slowly": d.skin_pinch_goes_back_very_slowly,
    }
    some = {
        "restless_or_irritable": d.restless_or_irritable,
        "sunken_eyes": d.sunken_eyes,
        "drinks_eagerly_thirsty": d.drinks_eagerly_thirsty,
        "skin_pinch_goes_back_slowly": d.skin_pinch_goes_back_slowly,
    }
    return severe, some


def unassessed_signs_that_could_raise(case: ExtractedCase, label: ClassificationLabel) -> list[str]:
    """Child path: fields still unassessed (None) that could make `label` more
    urgent. Paper §3: "not mentioned" is never "absent", so a child's result
    stands only when this is empty. SEVERE is the most either axis can give
    (EMERGENCY comes only from the danger signs, already all answered here).
    "cough" / "diarrhea" mean the symptom itself was never reported either way."""
    if SEVERITY_RANK[label] <= SEVERITY_RANK[ClassificationLabel.SEVERE]:
        return []
    missing: list[str] = []
    c = case.cough
    if c is None or c.present is None:
        missing.append("cough")
    elif c.present:
        missing += [f for f in ("chest_indrawing", "stridor_when_calm") if getattr(c, f) is None]
        if label == ClassificationLabel.MILD and c.breaths_per_minute is None:
            missing.append("breaths_per_minute")
    d = case.diarrhea
    if d is None or d.present is None:
        missing.append("diarrhea")
    elif d.present:
        severe, some = _dehydration_signs(case)
        for tier, signs in ((ClassificationLabel.SEVERE, severe), (ClassificationLabel.MODERATE, some)):
            # the tier is still reachable if its signs present or unassessed number 2 or more
            if SEVERITY_RANK[tier] < SEVERITY_RANK[label] and sum(v is not False for v in signs.values()) >= 2:
                missing += [k for k, v in signs.items() if v is None and k not in missing]
    return missing


def classify_diarrhea_dehydration(case: ExtractedCase) -> Optional[ClassificationResult]:
    """Two-of-the-following logic per WHO IMCI. Returns None if diarrhea
    was not reported/assessed at all."""
    d = case.diarrhea
    if d is None or d.present is not True:
        return None

    severe_signs, some_signs = _dehydration_signs(case)
    severe_present = [k for k, v in severe_signs.items() if v is True]
    if len(severe_present) >= 2:
        return ClassificationResult(
            label=ClassificationLabel.SEVERE,
            condition="SEVERE_DEHYDRATION",
            reasoning=[f">=2 severe dehydration signs present: {severe_present}"],
            case_id=case.case_id,
        )

    some_present = [k for k, v in some_signs.items() if v is True]
    if len(some_present) >= 2:
        return ClassificationResult(
            label=ClassificationLabel.MODERATE,
            condition="SOME_DEHYDRATION",
            reasoning=[f">=2 'some dehydration' signs present: {some_present}"],
            case_id=case.case_id,
        )

    return ClassificationResult(
        label=ClassificationLabel.MILD,
        condition="NO_DEHYDRATION",
        reasoning=["fewer than 2 signs in either dehydration tier -> NO_DEHYDRATION"],
        case_id=case.case_id,
    )


def most_severe_wins(results: list[ClassificationResult]) -> ClassificationResult:
    """Explicit, testable conflict resolution (Step 2). Given classification
    results from multiple axes (danger signs, cough, diarrhea, ...), returns
    the single most severe one, ranked by SEVERITY_RANK. Ties keep the
    first-seen result. Reasoning trails from ALL inputs are preserved on the
    winner so the audit trail shows what else was considered, not just the
    winning axis.

    Raises ValueError on an empty list -- callers must supply at least a
    default MILD/no-finding result rather than relying on this function to
    invent one.
    """
    if not results:
        raise ValueError("most_severe_wins requires at least one ClassificationResult")

    winner = min(results, key=lambda r: SEVERITY_RANK[r.label])
    if len(results) > 1:
        other_summaries = [
            f"{r.condition or r.label.value} ({r.label.value})" for r in results if r is not winner
        ]
        winner = winner.model_copy(
            update={
                "reasoning": winner.reasoning
                + [f"most_severe_wins: also considered and overridden: {other_summaries}"]
            }
        )
    return winner


def _attach_dataset_context(result: ClassificationResult, case: ExtractedCase) -> ClassificationResult:
    """Attaches dataset-classifier candidate diseases + precautions onto an
    IMNCI result as SUPPLEMENTARY context -- never overrides `label`. Used
    only on the in-band pediatric path (age 2-60mo), where IMNCI stays
    authoritative per the reconciliation decision: severity tier comes from
    IMNCI's deterministic rules, `probable_disease` is just "which disease
    the reported symptom tokens most resemble," attached for the doctor
    report / audit trail, not as a competing classification.

    No-op (returns result unchanged) when the case has no recognized
    symptom_tokens yet -- e.g. FAISS disambiguation hasn't populated them,
    or the reported symptoms are all pediatric-IMNCI-specific
    (cough/diarrhea/danger-signs) with nothing in the disease-CSV
    vocabulary. An empty `candidates` list on the result honestly reflects
    "no supplementary signal," not a forced guess.
    """
    if not case.symptom_tokens:
        return result
    candidates = get_default_classifier().classify_diseases(
        case.symptom_tokens, absent_tokens=case.absent_symptom_tokens
    )
    if not candidates:
        return result
    return result.model_copy(
        update={"candidates": candidates, "probable_disease": candidates[0].name}
    )


def _apply_danger_sign_override(
    result: ClassificationResult, case: ExtractedCase
) -> ClassificationResult:
    """One coherent danger-sign safety layer for the adult/dataset path.

    A confirmed WHO IMCI general danger sign (any of the four set True) is a
    hard EMERGENCY and must not be gated behind CP uncertainty or a specific
    disease. The CONFIDENT path already applies this via the AHP override
    inside classify_via_dataset(); this helper applies the SAME rule to the
    UNCERTAIN and ABSTAIN adult outcomes, so a confirmed danger sign can never
    be left as a sub-EMERGENCY label or a silent INCOMPLETE just because CP
    could not name one disease. Together these form one override layer across
    all adult CP decisions.

    (Pediatric 2-59mo does the equivalent via classify_danger_signs(); young
    infants <2mo are the documented refusal in classify(), reached before the
    dataset path -- a deliberate scope choice, not covered by this helper.)

    No-op when no danger sign is confirmed True, or when the label is already
    EMERGENCY. None (not assessed) never fires it.
    """
    if not case.danger_signs.any_true() or result.label == ClassificationLabel.EMERGENCY:
        return result
    emergency = score_emergency(case, result.probable_disease or "unknown", ClassificationLabel.EMERGENCY)
    reasoning = list(result.reasoning) + [
        "Danger-sign hard override (Stage 2): a confirmed WHO general danger sign "
        f"escalates the label {result.label.value} → EMERGENCY, regardless of the CP "
        "decision — a true danger sign is a hard emergency even when the differential "
        "is still open.",
        f"Stage 2 — AHP emergency score: {emergency.score}/10  band: {emergency.band.value}  "
        f"ESI: {emergency.esi_level}  override: {emergency.override_triggered}.",
    ]
    return result.model_copy(
        update={
            "label": ClassificationLabel.EMERGENCY,
            "emergency_result": emergency,
            "reasoning": reasoning,
        }
    )


def classify_via_dataset(case: ExtractedCase) -> ClassificationResult:
    """Primary classification path for adult/elderly/out-of-band-age cases.

    Implements the two-stage rule engine:

    Stage 1 — Split Conformal Prediction gate (Vovk 2005; Angelopoulos & Bates 2021):
      - Bernoulli Naive Bayes posteriors over 41 diseases, isotonic-calibrated
        (Niculescu-Mizil & Caruana, ICML 2005).
      - Nonconformity score s(d) = 1 − P̂_calibrated(d | symptoms).
      - CP prediction set at α=0.10 carries a formal ≥90% coverage guarantee
        (true disease is in the set) under exchangeability.
      - set_size=1 → CONFIDENT; 2-3 → UNCERTAIN (adaptive follow-up); ≥4 → ABSTAIN.
      - UNCERTAIN path uses worst-case (maximum) severity across the prediction
        set so the CHW never under-triages while the diagnosis is still open.

    Stage 2 — AHP-weighted emergency scoring (CONFIDENT path only):
      - Six-attribute acuity score (Saaty 1980 AHP, CR derived at import, 0.0198).
      - WHO IMCI danger-sign hard override.
      - ESI-aligned band mapping (AHRQ ESI Handbook v5).

    No LLM call happens in this function.
    """
    clf = get_default_classifier()

    # CP gives a formal ≥ (1 − α) coverage guarantee: the true disease is in
    # the returned prediction_set with probability ≥ 0.90 at the shipped
    # DEFAULT_CP_ALPHA = 0.10, under exchangeability of calibration and test
    # samples. (An earlier comment here said "≥95% / ≥ 0.95", left over from
    # the pre-Stage-3 α = 0.05 gate — the number must track α, not be
    # restated.) `absent_symptom_tokens` carries the caller's explicit "no"
    # answers from the Flow C loop; it is empty on the first pass, so the
    # initial classification is unchanged, and it makes denials real evidence
    # on every subsequent turn. See classify_with_cp's exchangeability caveat.
    cp = clf.classify_with_cp(
        case.symptom_tokens, absent_tokens=case.absent_symptom_tokens
    )

    # --- Stage 1: full abstention — prediction set ≥ 4, CHW cannot resolve ---
    if cp.decision == "ABSTAIN":
        # SAFETY (Stage 2): a wide prediction set is NOT a licence to
        # under-triage. If the set still contains an EMERGENCY- or SEVERE-tier
        # disease, we must surface the worst-case severity and keep asking,
        # rather than returning a silent INCOMPLETE that hides the emergency
        # (the signature heart-attack failure: chest_pain alone gives a 6-way
        # set including Heart attack -> previously INCOMPLETE "need more info").
        # Worst-case severity is only extended to ABSTAIN when an EMERGENCY/
        # SEVERE disease is actually present; a wide set of only MILD/MODERATE
        # diseases still returns INCOMPLETE (ask for more info is safe there).
        set_severity = {d: severity_for_disease(d) for d in cp.prediction_set}
        emergency_or_severe = [
            d for d, s in set_severity.items()
            if SEVERITY_RANK[s] <= SEVERITY_RANK[ClassificationLabel.SEVERE]
        ]
        if emergency_or_severe:
            worst_label = min(set_severity.values(), key=lambda s: SEVERITY_RANK[s])
            worst_disease = next(d for d, s in set_severity.items() if s == worst_label)
            severity_range = sorted(
                {s.value for s in set_severity.values()},
                key=lambda v: SEVERITY_RANK[ClassificationLabel(v)],
            )
            result = ClassificationResult(
                label=worst_label,
                condition="EMERGENCY_IN_WIDE_DIFFERENTIAL",
                reasoning=[
                    "Stage 1 CP gate abstained — prediction set size "
                    f"{cp.set_size} ≥ 4 (too wide to name one disease).",
                    f"CP q̂ = {cp.q_hat:.4f}  α = {cp.alpha}.",
                    f"Severity range across prediction set: {severity_range}.",
                    "SAFETY (Stage 2): the wide differential still contains "
                    f"EMERGENCY/SEVERE-tier disease(s) {emergency_or_severe}; surfacing "
                    f"worst-case label {worst_label.value!r} (from {worst_disease!r}) "
                    "instead of a silent INCOMPLETE. A wide set that contains an "
                    "emergency must not under-triage.",
                    "Adaptive follow-up will keep narrowing; route/refer meanwhile.",
                ],
                abstention_triggered=True,  # still uncertain on the exact disease
                candidates=cp.candidates[:5],
                prediction_set=cp.prediction_set,  # lets the follow-up loop keep narrowing
                probable_disease=None,              # not committed to one disease
                case_id=case.case_id,
            )
            return _apply_danger_sign_override(result, case)

        # No emergency/severe in the (wide) set: the original INCOMPLETE
        # behavior is safe. Two distinct failure modes: no recognised symptom
        # tokens is a missing-input problem (INSUFFICIENT_SYMPTOM_DATA); a
        # too-wide set despite real evidence is diagnostic uncertainty
        # (UNCERTAIN_DIAGNOSIS).
        no_symptom_evidence = not cp.candidates
        missing = ["symptom_tokens"] if no_symptom_evidence else []
        condition = "INSUFFICIENT_SYMPTOM_DATA" if no_symptom_evidence else "UNCERTAIN_DIAGNOSIS"
        result = ClassificationResult(
            label=ClassificationLabel.INCOMPLETE_ASSESSMENT,
            condition=condition,
            reasoning=[
                "Stage 1 CP gate abstained — prediction set size "
                f"{cp.set_size} ≥ 4 (symptom picture too ambiguous to commit).",
                f"CP q̂ = {cp.q_hat:.4f}  α = {cp.alpha}.",
                "Differential is too wide for a CHW to resolve safely in the field; "
                "refer to a higher-level facility for clinical workup.",
            ],
            missing_fields=missing,
            abstention_triggered=True,
            candidates=cp.candidates[:5] if cp.candidates else [],
            prediction_set=cp.prediction_set,  # lets the follow-up loop keep narrowing
            case_id=case.case_id,
        )
        # A confirmed danger sign is still a hard EMERGENCY even here.
        return _apply_danger_sign_override(result, case)

    # --- Stage 1: uncertain — prediction set 2-3, trigger adaptive follow-up ---
    if cp.decision == "UNCERTAIN":
        top = cp.candidates[0]

        # Worst-case severity: use the most severe disease in the prediction set,
        # not just the top-ranked candidate. SEVERITY_RANK is ascending (0=EMERGENCY,
        # 3=MILD), so min() picks the most dangerous label. If Heart attack and
        # Tuberculosis are both in the set, we surface EMERGENCY — never under-triage
        # while the diagnosis is still open. The follow-up loop will narrow it down.
        worst_label = min(
            (severity_for_disease(d) for d in cp.prediction_set),
            key=lambda s: SEVERITY_RANK[s],
        )
        worst_disease = next(
            d for d in cp.prediction_set
            if severity_for_disease(d) == worst_label
        )

        severity_range = sorted(
            {severity_for_disease(d).value for d in cp.prediction_set},
            key=lambda v: SEVERITY_RANK[ClassificationLabel(v)],
        )
        reasoning = [
            "Stage 1 CP gate returned UNCERTAIN — prediction set has "
            f"{cp.set_size} candidates: {cp.prediction_set}.",
            f"CP q̂ = {cp.q_hat:.4f}  α = {cp.alpha}.",
            f"Severity range across prediction set: {severity_range}.",
            f"Worst-case label surfaced to CHW: {worst_label.value!r} "
            f"(from {worst_disease!r}) — conservative triage until diagnosis resolves.",
            "Adaptive follow-up loop will ask a discriminating question "
            "(emergency-first when tiers differ, information-gain otherwise).",
            f"Top probabilistic candidate: {top.name!r} "
            f"(calibrated posterior = {cp.posteriors.get(top.name, 0.0):.3f}).",
        ]
        result = ClassificationResult(
            label=worst_label,
            condition=top.name,
            reasoning=reasoning,
            candidates=cp.candidates,
            probable_disease=top.name,
            abstention_triggered=False,
            prediction_set=cp.prediction_set,
            case_id=case.case_id,
        )
        # A confirmed danger sign is a hard EMERGENCY regardless of the
        # worst-case disease label (Stage 2 — one coherent override layer).
        return _apply_danger_sign_override(result, case)

    # --- Stage 1: confident — prediction set size 1 ---
    # Use the disease CP actually chose: after the red-flag override it can
    # differ from the top-ranked candidate.
    top = next(c for c in cp.candidates if c.name == cp.prediction_set[0])
    label = severity_for_disease(top.name)

    reasoning = [
        "Stage 1 — CP gate CONFIDENT (prediction set size = 1).",
        f"Top diagnosis: {top.name!r}  "
        f"calibrated_posterior={cp.posteriors.get(top.name, 0.0):.3f}.",
        f"CP q̂ = {cp.q_hat:.4f}  α = {cp.alpha}.",
        f"Matched symptoms: {top.matched_symptoms}.",
        f"Severity lookup (disease_severity.csv): {top.name!r} → {label.value}.",
    ]
    if len(cp.candidates) > 1:
        others = [f"{c.name} ({c.score:.3f})" for c in cp.candidates if c.name != top.name][:3]
        reasoning.append(f"Other candidates considered: {others}.")

    # --- Stage 2: AHP emergency scoring ---
    emergency = score_emergency(case, top.name, label)
    reasoning.append(
        f"Stage 2 — AHP emergency score: {emergency.score}/10  "
        f"band: {emergency.band.value}  ESI: {emergency.esi_level}  "
        f"override: {emergency.override_triggered}."
    )

    # Danger-sign hard override must reach the LABEL, not just the attached
    # EmergencyResult. Everything downstream (Routing Agent dispatch, the
    # Streamlit banner, home-care vs. referral guidance) keys off
    # result.label; before this, an adult with a confirmed danger sign
    # (e.g. convulsions=True) and a MODERATE disease got label=MODERATE, no
    # facility routing, while emergency_result said score 10 / EMERGENCY.
    # The design doc's rule is "any confirmed WHO IMCI danger sign triggers
    # a hard override directly to EMERGENCY, bypassing the score"; apply it
    # to the label. The disease name stays as `condition` for the report.
    # Only confirmed-True signs fire (None never does, see
    # emergency_scorer._danger_sign_override), and a label already at
    # EMERGENCY is left alone.
    if emergency.override_triggered and SEVERITY_RANK[label] > SEVERITY_RANK[ClassificationLabel.EMERGENCY]:
        reasoning.append(
            f"Danger-sign hard override: label escalated {label.value} -> EMERGENCY "
            f"(disease-tier severity for {top.name!r} was {label.value}; a confirmed "
            "general danger sign outranks it)."
        )
        label = ClassificationLabel.EMERGENCY

    return ClassificationResult(
        label=label,
        condition=top.name,
        reasoning=reasoning,
        candidates=cp.candidates,
        probable_disease=top.name,
        calibrated_confidence=cp.posteriors.get(top.name),
        abstention_triggered=False,
        prediction_set=[],
        emergency_result=emergency,
        case_id=case.case_id,
    )


def classify(case: ExtractedCase) -> ClassificationResult:
    """Top-level orchestrator: age routing -> (pediatric: completeness gate
    -> per-axis classification -> most-severe-wins) OR (adult/out-of-band:
    dataset-driven disease classification). This is the only function
    Agent 1's pipeline should call.

    Age routing:
      - age_months < 2 (young infant): no validated WHO IMCI young-infant
        ruleset is implemented (Step 2 territory) -- returns
        INCOMPLETE_ASSESSMENT with condition="YOUNG_INFANT_NO_VALIDATED_RULESET",
        deliberately distinct from the pediatric/adult scope guard's
        "AGE_OUT_OF_MODULE_SCOPE" (see ClassificationLabel.INCOMPLETE_ASSESSMENT's
        docstring comment in app/schemas.py for why the two are kept
        separate). Honestly escalates to human review rather than guessing
        or misapplying adult/child logic. NOT rerouted to the dataset
        classifier under any circumstance: that path is validated against
        adult-disease data (data/disease_symptoms.csv has zero neonatal
        conditions), not neonatal presentations -- and this check runs
        first in classify(), before the dataset-routing check even
        executes, so a young infant can never reach it.
      - age_months is None AND age_group is None or UNKNOWN (age fully
        unresolved): returns INCOMPLETE_ASSESSMENT with
        condition="AGE_UNKNOWN_CANNOT_ROUTE". Every route depends on age;
        with none available the engine will not assume one. Distinct from
        both YOUNG_INFANT_NO_VALIDATED_RULESET (we have an age, no rules)
        and AGE_OUT_OF_MODULE_SCOPE. Runs before any route below.
      - age_months >= 60, OR age_months is None with age_group explicitly
        ADULT/ELDERLY: routed to classify_via_dataset() as the PRIMARY path
        (see that function's docstring for what "primary" means here).
      - Otherwise (age_months in [2, 60), or age_months is None with
        age_group INFANT/CHILD): the existing pediatric IMNCI path, with
        dataset-classifier candidates attached as supplementary context
        (_attach_dataset_context) -- never overriding the IMNCI label.
        A child's MILD/MODERATE result stands only when no unassessed sign
        could raise it (unassessed_signs_that_could_raise); otherwise
        INCOMPLETE_ASSESSMENT / "SIGNS_NOT_ASSESSED" for the health worker.
    """

    # Young infant (<2mo): a real, tracked clinical gap, not a generic
    # out-of-scope input -- kept as a DISTINCT condition string from
    # AGE_OUT_OF_MODULE_SCOPE below (see ClassificationLabel.INCOMPLETE_ASSESSMENT's
    # docstring comment in app/schemas.py) so downstream handling (e.g.
    # routing to a facility with neonatal capability) can tell "we have no
    # inputs" apart from "we have inputs but no validated rules exist yet".
    # This check runs FIRST, before `routes_to_dataset` below is even
    # computed, so a young infant can never reach classify_via_dataset() --
    # that path is validated against data/disease_symptoms.csv, an
    # adult-disease dataset with zero neonatal conditions, and applying it
    # to a young infant would be exactly the "misapplying adult logic"
    # failure mode this branch exists to prevent.
    if case.age_months is not None and case.age_months < MODULE_AGE_MIN_MONTHS:
        return ClassificationResult(
            label=ClassificationLabel.INCOMPLETE_ASSESSMENT,
            condition="YOUNG_INFANT_NO_VALIDATED_RULESET",
            reasoning=[
                f"young infant (age_months={case.age_months}), no validated WHO "
                "IMCI young-infant ruleset implemented -- escalating to human "
                "review rather than guessing or misapplying adult/child logic.",
                "Deliberately NOT routed to classify_via_dataset(): that path "
                "is validated against the adult-disease CSV "
                "(data/disease_symptoms.csv), which has zero neonatal "
                "conditions -- routing a young infant there would misapply "
                "adult logic, the exact failure mode this branch exists to "
                "avoid.",
            ],
            case_id=case.case_id,
        )

    # Age fully unresolved: no exact age AND no usable lay age band. This is
    # the same "don't conflate states" principle as the young-infant branch
    # above and classify_via_dataset()'s INSUFFICIENT_SYMPTOM_DATA -- an
    # unknown age is a missing INPUT, not a licence to assume the pediatric
    # band. Falling through to the pediatric IMNCI path here (the old
    # behavior, when age_group defaulted to UNKNOWN) silently applied
    # child-2mo-to-5yr fast-breathing/dehydration logic to a patient who
    # could be an 80-year-old. Kept as its own condition string so the
    # coordination layer can ask an age-clarifying follow-up (see
    # app/followup_policy.py) rather than treating it like an unassessed
    # danger sign. Runs before every route below -- an unrouteable case
    # must never reach a classifier.
    # An "infant" with no age in months may be under 2 months (paper §3: only a
    # KNOWN young infant is handed straight over), so its age is asked too.
    age_unresolved = case.age_months is None and case.age_group in (None, AgeGroup.UNKNOWN, AgeGroup.INFANT)
    if age_unresolved and case.danger_signs.any_true():
        # Paper §4.2: the danger-sign override sits above everything; its only
        # exception (§3) is a KNOWN infant under 2 months. Ask the age so the
        # case can be re-classified (and re-routed) once it is known.
        hit = classify_danger_signs(case)
        return hit.model_copy(update={
            "reasoning": hit.reasoning + ["age unknown: the danger-sign override applies; the age is still asked."],
            "missing_fields": ["age_months"],
        })
    if age_unresolved:
        return ClassificationResult(
            label=ClassificationLabel.INCOMPLETE_ASSESSMENT,
            condition="AGE_UNKNOWN_CANNOT_ROUTE",
            reasoning=[
                "age is fully unresolved: age_months is None and age_group is "
                f"{case.age_group.value if case.age_group is not None else 'None'} "
                "(no usable lay age band).",
                "IMNCI vs. adult/dataset routing both depend on age; with none "
                "available the engine cannot pick a route without assuming one. "
                "Returning INCOMPLETE_ASSESSMENT / AGE_UNKNOWN_CANNOT_ROUTE so an "
                "age-clarifying follow-up can be asked, rather than silently "
                "defaulting to the pediatric age band.",
            ],
            missing_fields=["age_months"],
            case_id=case.case_id,
        )

    routes_to_dataset = (
        case.age_months is not None and case.age_months >= MODULE_AGE_MAX_MONTHS
    ) or (case.age_months is None and case.age_group in (AgeGroup.ADULT, AgeGroup.ELDERLY))
    if routes_to_dataset:
        return classify_via_dataset(case)

    # Check for a confirmed danger sign FIRST: one True danger sign is
    # sufficient to act on immediately and must not be delayed by asking
    # whether the other three were ever assessed (see docstring above).
    danger_sign_hit = classify_danger_signs(case)
    if danger_sign_hit is not None:
        return _attach_dataset_context(danger_sign_hit, case)

    # No danger sign confirmed True yet -- now completeness matters, because
    # we're about to reason as if there are none, and an unassessed field
    # could still be hiding one.
    incomplete = check_danger_sign_completeness(case)
    if incomplete is not None:
        return _attach_dataset_context(incomplete, case)

    axis_results: list[ClassificationResult] = []
    for fn in (classify_cough_or_difficult_breathing, classify_diarrhea_dehydration):
        r = fn(case)
        if r is not None:
            axis_results.append(r)

    if not axis_results:
        result = ClassificationResult(
            label=ClassificationLabel.MILD,
            condition="NO_DANGER_SIGNS_NO_SPECIFIC_ILLNESS_CLASSIFIED",
            reasoning=[
                "no danger signs present, and no cough/diarrhea axis was "
                "applicable (both reported absent) -- default to MILD.",
                "NOTE: this is an absence-of-evidence result, not a clean "
                "bill of health; it means no implemented classification "
                "axis matched, not that no illness exists.",
            ],
            case_id=case.case_id,
        )
    else:
        result = most_severe_wins(axis_results)

    # Paper §3 (owner decision 2026-11-24, M6): an unassessed sign is not an
    # absent one. If any could still raise the level, the child goes to the
    # health worker for the in-person checks instead of a lower label.
    unassessed = unassessed_signs_that_could_raise(case, result.label)
    if unassessed:
        result = ClassificationResult(
            label=ClassificationLabel.INCOMPLETE_ASSESSMENT,
            condition="SIGNS_NOT_ASSESSED",
            reasoning=result.reasoning + [
                f"from the signs reported: {result.condition} ({result.label.value}); "
                f"not assessed and could make it more urgent: {unassessed}",
                "an unassessed sign is not treated as absent (paper §3) -> "
                "INCOMPLETE_ASSESSMENT; a health worker must check the child in person.",
            ],
            missing_fields=unassessed,
            case_id=case.case_id,
        )
    return _attach_dataset_context(result, case)
