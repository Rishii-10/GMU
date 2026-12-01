# Paper vs code audit

**Paper:** "An Agentic AI Framework for Health Triage in Low-Resource Settings" (`Health Triage Research Paper.docx`, received 2026-11-18). The paper is the source of truth; nothing in it was changed.
**Code:** `main` @ `b532757`, plus the uncommitted UI work from 2026-11-18. Nothing under `triage-poc/app/` was changed for this audit.
**Date:** 2026-11-22.
**Status (2026-11-24):**
- **Fixed:** C1–C4, H3, M1 and M5. The Paper results tab now shows H3 as ✓.
- **Not changed, because each moved a printed figure when tried:** H2, M4 and L2.
- **Kept by owner decision:** M2.
- **Fixed by owner decision (2026-11-24):** M6. On the child path a sign nobody checked is no longer treated as absent; the child goes to the health worker instead.
- Fix details: CODEBASE_CONTEXT.md §14 and §18 (the working list docs/OPEN_ITEMS.md was removed on 2026-11-30 once every item was done; it is in git history up to commit 9c1eb55). The findings below are kept as found.

## 1. Bottom line

- **Results: the code reproduces the paper.** All 104 numeric figures in the paper's tables and text match the saved evaluation runs at the precision the paper prints. The 3 surveillance-demo statements in Table 1 also match when run live. I re-ran the 7 deterministic harnesses from the current code and got identical output (0 differing values across 720 values).
- **Implementation: mostly faithful, with real gaps.** The architecture, the decision method, active follow-up, AHP, routing filters, surveillance tools and the §5 walkthrough all exist and behave as described. But **four statements in the paper are contradicted by the code on inputs the benchmark never exercises** (§3 below, "Critical"). None of them lowers an urgent case's label on the benchmark. That is why the numbers still hold.
- **One method claim is overstated, and the code cannot be changed to match it without changing every result.** At the shipped 10% error level, the conformal set can never hold more than one condition. Every "set of plausible conditions" that triggers a question or a deferral is the fallback list, not a conformal set (§3, H1).

## 2. How this was checked

| Check | Method | Result |
|---|---|---|
| Every number in Tables 1, 3, 4, 5, A1, A2 and the text | `triage-poc/paper_results.py` maps each printed figure to the JSON key that produces it and formats it like the paper (same decimals, half-up rounding). It is guarded by `tests/test_paper_results.py`. | 104/104 numeric figures match; of Table 1's 6 statements, 3 match live, 1 differs (H3) and 2 can't be measured |
| Saved runs are what the current code produces | Re-ran `evaluate_{oos, sensitivity, followup, followup_production, nb_vs_lr, surveillance, threshold_cv}.py` to a scratch directory and diffed them leaf-by-leaf against the tracked JSONs | 0 differences |
| LLM-backed runs | `evaluate_llm`, `evaluate_end_to_end`, `evaluate_robustness` | **Not re-run** (hundreds of live model calls). Their saved JSONs match the paper. |
| Implementation claims, §1–§4.2 and Figs 1–6 | Independent read-only audit agent: code reading plus scripted runs and 8 live llama3.2:3b calls | Per-claim verdicts below |
| Implementation claims, §4.3–§5, §7 and Figs 7–8 | Second independent audit agent: code reading plus runs, including a reproduction of the §5 walkthrough | Per-claim verdicts below |
| The most serious findings | Re-run by me with my own script | All 6 confirmed (outputs quoted below) |

## 3. Where the code does not match the paper

Ranked by severity. "Moves paper numbers?" estimates whether a code fix would change a figure the paper prints. The paper cannot change, so this matters.

### Critical: the paper makes an explicit statement that the code breaks

**C1. A short denial is recorded as a present symptom.** Paper §4.1: a denied symptom is "recorded as reported absent, never as present".
- **Confirmed:**
  - Scripted extractor output plus real FAISS: `"no chest pain"` → present `['chest_pain']`, absent `[]` → **EMERGENCY**.
  - `"bukhar nahi"` → present `['high_fever']` → **SEVERE**.
- **Cause:** the terse-message raw-text fallback (`app/agent1_extraction.py` ~1043–1051) re-embeds the whole raw message when it is 4 words or fewer and no present symptom survived. It does not look at `denied_symptoms`. Then "present wins" (~960–970) deletes the absent token.
- **Effect:** over-call (it never lowers a label), but it directly contradicts the paper.
- **Fix:** skip the fallback, or strip negated spans, when the negation scan found a denial. Small.
- **Moves paper numbers?** Unlikely. The benchmark feeds canonical tokens, and the end-to-end set has no denial-only short messages. Re-run `evaluate_end_to_end` to confirm.

**C2. An urgent case can be left unrouted.** Paper §4.4: "an urgent case is never left unrouted".
- **Confirmed:** EMERGENCY at (12.0, 77.75) at 01:30 IST → `no_facility_found`, "no eligible facility found within radius". A 24-hour facility with an ER is about 66 km away, inside the 120 km widening radius.
- **Cause:** the search only widens when a required service is missing, not when no facility within 60 km passes the urgency filter (`app/routing/router.py` ~326–358). An unresolvable location is also left unrouted.
- **Effect:** the demo never shows this, because every demo village is within 60 km.
- **Fix:** apply the same widening (120, then 200 km) when the urgency filter leaves nothing, and fall back to the nearest facility with emergency care. Small.
- **Moves paper numbers?** No. Routing is not in the paper's tables.

**C3. Hedges are turned into answers.** Paper §4.3: "It never invents an answer: a hedge or an unclear reply gets asked again"; §6: "No hedged reply … was ever taken as an answer, and no reply was read as its opposite".
- **Confirmed** (`parse_yes_no`):

  | Reply | Meaning | Parsed as |
  |---|---|---|
  | "no idea" | don't know | **no** |
  | "nahi pata" | Hindi "don't know" | **no** |
  | "ji nahi" | polite Hindi "no" | **yes** (read as its opposite) |
  | "yes maybe" | hedge | yes |
  | "1 week" | not a yes/no | yes |
  | "illai" | Tamil "no" | not understood |

  "pata nahi", "maybe" and "not sure" are handled correctly.
- **Cause:** the parser reads only the first word against small word lists (`app/agent1_extraction.py` ~1286–1301). The §6 figure comes from a fixed list of 48 replies that does not contain these forms.
- **Fix:** check hedge phrases before the first-word rule, treat "ji" as a politeness prefix, and add Tamil yes/no. Small.
- **Moves paper numbers?** The §6 robustness numbers (0% coerced, 0% misread) should stay at 0 for the existing list. Re-run `evaluate_robustness` to confirm.

**C4. A danger sign does not override when the age is unknown.** Paper §3 and §4.2: the override "sits above everything", and the only exception named is infants under 2 months.
- **Confirmed:** convulsions=True with no age → INCOMPLETE_ASSESSMENT / AGE_UNKNOWN_CANNOT_ROUTE. The case is deferred with no follow-up question and no routing.
- **Cause:** age routing runs before any override (`app/rules_engine.py` ~613–630).
- **Fix:** if any danger sign is True, label EMERGENCY before age routing, keeping the under-2-month handoff. Small.
- **Moves paper numbers?** No. Every benchmark case has an age.

### High: a method or architecture claim is overstated

**H1. The "plausible-condition set" is almost never a conformal set.** Paper §4.2 describes conformal prediction with a coverage guarantee, and says the set falls back to every candidate in 34% of cases.
- **Confirmed:**
  - At α = 0.10, q̂ = 0.0216, so a condition must score at least 0.978 to enter the set. Scores are renormalised to sum to 1, so **at most one condition can qualify**.
  - In the saved run, `abstain_or_ask_rate` = `lac_empty_fallback_rate` = 0.3388 exactly. Every case that asked or abstained used the fallback list.
  - Calibration uses full held-out profiles, while inference uses 2–4-symptom messages, so the formal guarantee does not carry over. Nominal coverage measurably fails at α = 0.01 and 0.02 (`eval_sensitivity_results.json`).
- **The paper is not false:** it states the 34% fallback, and Appendix A reports the cost. But the reader is led to think multi-condition sets come from the conformal method.
- **Moves paper numbers?** Yes, all of them. Any fix (calibrating on short messages, or changing the score) changes Tables 3, 4, 5 and A1. **Recommendation: leave the code as is.** It is what produced the paper's results. Treat this as a known limitation to raise with the authors if a revision is ever possible.

**H2. A "no" can widen the set.** Paper §4.3: "a 'no' can narrow the set or reorder it and can never widen it".
- **Confirmed:** adult `nausea + yellowing_of_eyes`, answering no to fatigue, then mild_fever, then itching → set sizes **5 → 5 → 4 → 5** (hepatitis A comes back). The audit found 4 widenings in 1,281 "no" steps; the label never rose.
- **Cause:** the guarantee holds for the candidate pool (a denial only re-weights diseases that the present symptoms already support). It does not hold for the set derived from it after re-weighting (fallback / boost).
- **Fix:** after a denial, intersect the new set with the previous set. Small.
- **Moves paper numbers?** Possibly a little: 83.1%, 1.93, 74.8% and 2.15 could shift in the last digit. Re-run `evaluate_followup` and `evaluate_followup_production` before keeping the change. If they move, the paper wins and the fix should not ship.

**H3. Surveillance does load the decision logic, indirectly.** Paper §4.5, Fig 8 and Table 1: "depends on none of the decision logic (checked automatically)".
- **Confirmed:** `app/surveillance/agent.py` and `brief.py` import `LLMBackend` / `BackendUnavailable` from `app.agent1_extraction`, which imports `app.rules_engine`. `demo_stream.py` imports `app.disease_classifier`. The automated check (`tests/test_extensibility.py`) only looks for a *direct* import of `app.rules_engine`, so it passes.
- **Fix:** move `LLMBackend` and `BackendUnavailable` to a small module (e.g. `app/llm_backend.py`), re-export them from `agent1_extraction` so nothing else changes, and make the test follow imports transitively. Small, and no behaviour change.
- **Moves paper numbers?** No. The Paper results tab currently shows this row as ✗.

### Medium: the paper says more than the code delivers

| # | Paper says | Code does | Moves numbers? |
|---|---|---|---|
| M1 | Questions are asked "in the sender's language" (§4.3) | The LLM always writes English. Translation happens only when `GOOGLE_TRANSLATE_API_KEY` is set (it is in this machine's `.env`). Replies are parsed untranslated, with Hindi/English word lists only. | No |
| M2 | A local model "keeps patient data on the device" (§4.1) | With the translation key set, every message is sent to Google Translate before the local model reads it, and the model then reads the machine translation. | No |
| M3 | The question is the symptom "whose presence or absence would shrink the set most" (§4.3) | Mixed-severity sets (including the §5 case) use an "emergency-first" frequency rule; only same-severity sets use information gain. It is deterministic and LLM-free, as claimed. | Yes if changed |
| M4 | "When the set holds more than one condition, the case is labelled with the most serious urgency level found in it" (§4.2) | Sets of 4 or more with only MILD/MODERATE conditions get INCOMPLETE_ASSESSMENT instead (184 of 7,561 token pairs). The harness behind Table 4 / A1 applies the paper's rule, so the shipped code and the harness differ on these cases. It never under-calls urgent cases. | Harness: no; shipped label: yes |
| M5 | The deferred case's health worker "sees the conditions still possible and the questions already asked" (§4.3) | True on the live case card in the same session. The persistent case queue does not show them, although the database stores them. | No |
| M6 | "Nothing downstream may treat 'not mentioned' as 'absent'" (§3) | True on the adult path. On the child IMNCI path, unassessed exam signs (chest indrawing, dehydration signs) count as absent → MILD. The paper evaluates only the adult path (§5). | No |
| M7 | §5: "cough and fever since yesterday" walks through follow-up | Reproduced **exactly** when the age is stated (rusty sputum → blood in sputum → breathlessness, all "no" → {Common Cold, Bronchial Asthma}, MODERATE, deferred). The message as written has no age, so the real pipeline stops at "age unknown". The audit also saw the live model read "30 years old" as 30 months once. | No |

### Low: looser than stated, or not mentioned

- **L1.** The "one shared typed record" is three typed objects: case, classification and dispatch. Follow-up reads a private classifier field (`clf._rows_by_disease`), and reading and follow-up share one module that imports the decision module.
- **L2.** A red-flag rule (altered sensorium / one-sided weakness) collapses an uncertain set to one emergency condition without asking. The paper's Fig 6 says the set size alone picks the action.
- **L3.** The emergency weighting is applied to all candidates before the set is built, not "within the set" (Table 4 wording).
- **L4.** Ages 5–17 go through the "adult" classifier. An "infant" with no numeric age goes down the 2–59-month IMNCI path instead of being handed to the health worker.
- **L5.** Surveillance runs when the Official tab loads or its button is pressed, not as a continuous loop over incoming cases.
- **L6.** The LR-vs-NB sentence: logistic regression's C is chosen on the test folds (an optimistic bound). The best C gives 0.91, and C=1 or C=10 gives the paper's 0.90. ECE 0.03 is the raw Naive Bayes posterior; the gate actually scores the emergency-weighted posterior.
- **L7.** In the demo network, the child-care routing filter never removes a facility (every facility is given paediatrics). A repeated alert writes a second escalation record. The phrased follow-up question is never checked against the chosen symptom.

## 4. What matches the paper

**Results:**
- **Every figure reproduced:**
  - Abstract: 16.9% / 82.7% → 4.9% / 4.9%; 83% in 1.9 questions.
  - Table 3; all 7 rows of Table 4; all 4 rows of Table 5; all 20 values of Table A1; all 12 values of Table A2.
  - Table 1's 540 streams, detection of every cluster of 8+ extra cases, and false alarms of 0.7%–30.0% (read from the no-outbreak streams).
  - §4: 80 phrases, 96.3%, ECE 0.03, 0.81 vs 0.90, 34% and 33.9%.
  - §6 text: 251/304 "severe", 74.8% / 2.15 / 67.0%, 83.1% / 67.5%, 17.9% → 4.9%, 19.4% vs 29.1%, 2.1% → 4.9%, 3.5% and 7.8%, 100% repeat agreement, 70% paraphrase agreement, n = 83 with 19 routine.
- **The surveillance demo, live:** one alert for the injected Anchetty / Gastroenteritis outbreak, none on the flat stream, and all four tools used (case list, facility capacity, message to health workers, escalation record).
- **Note on denominators:** the shipped 83.1% is over 83 initially-uncertain cases; the policy comparison's 74.8% is over 103. The paper keeps the two on separate rows, which is correct.

**Implementation (MATCH):**
- **Language model role:**
  - A local small model (llama3.2:3b) reads the message into a validated, typed record. It also phrases the follow-up questions, the handoff report and the optional surveillance brief.
  - No model output sets an urgency, priority or route.
  - Denials the model invents but the message doesn't contain are discarded (seen live).
- **Reading:**
  - Three-state facts (present / denied / not mentioned) in the schema.
  - The adult classifier uses denials only as explicit evidence.
  - Multilingual embedding model `paraphrase-multilingual-MiniLM-L12-v2` with FAISS nearest-neighbour search; threshold 0.45 calibrated on 80 phrases (96.3% cross-validated).
  - Deterministic negation in English, Hindi and code-mixed text (also Tamil). Inabilities such as "not able to drink" are correctly not treated as denials.
- **Decision:**
  - Naive Bayes over 41 conditions, LAC split-conformal at α = 0.10, empty set → all candidates.
  - Set size picks commit / ask / defer; uncertain sets get the worst-case label (see M4 for the exception).
  - Danger-sign override on the adult and child paths (see C4); under-2-month infants handed to the health worker; ages 2–59 months on IMNCI rules with the classifier as context only.
- **Follow-up:**
  - Deterministic question choice; the model only phrases it.
  - Yes / no / unclear, with one re-ask, then "unanswered" with no evidence.
  - Denials re-weight only the supported conditions.
  - Stops at a single condition, after 3 questions, or when no question is left. Unresolved cases are deferred without lowering the label. A child's danger signs are asked first.
- **Prioritising:** AHP weights from the pairwise matrix's principal eigenvector, with a consistency check. The score never changes the level. "Could not assess" sits above MODERATE in the queue.
- **Routing:**
  - 24-hour doctor and emergency care for emergencies; open in local time for urgent cases; child / newborn / cardiac / stroke service filters.
  - Ranked by travel time through a provider interface (offline estimate, or the OpenRouteService adapter).
  - A handoff summary with a deterministic fallback.
- **Surveillance:**
  - Reads the case store.
  - Added in `925c176` without touching `rules_engine`, `disease_classifier` or `agent1_extraction`.
  - Tools, memory (no repeat notification) and an automated import check run in CI (see H3 for its limit).
- **§7 statements are accurate:** the code can send but not receive SMS; a road-routing adapter exists but isn't used; there is no automatic fallback when the local model is down.

## 5. What was not checked

- Live re-runs of the three LLM-backed harnesses (prompted model, end to end, robustness). Their saved JSONs match the paper.
- Clinical validity of the danger-sign lists and the IMNCI adaptation.
- How often the live model invents danger signs or ages: only a handful of live calls were made.
- Whether the configured Google Translate key works (no network call was made).
- The CI run status on GitHub.

## 6. Added to the app

A **Paper results** tab next to Evaluation. It shows Tables 1, 2, 3, 4, 5, A1 and A2 and every number stated in the text, labelled with the paper's own table numbers. Next to each figure it shows the value from this code's saved runs, with ✓ / ✗:
- Current tally: 110 figures (104 from saved runs + 6 Table 1 statements); 107 ✓; 1 ✗ (Table 1 "dependence on the decision logic", H3); 2 not measurable on the page.
- It reads `eval_composed`, `eval_followup_production`, `eval_nb_vs_lr`, `eval_surveillance` and `eval_threshold_cv`, which the app did not load before.
- The Evaluation tab's section titles now name the paper table each one corresponds to.
- `tests/test_paper_results.py` fails if any saved run stops reproducing a paper figure.

## 7. Suggested order of fixes (code only; the paper stays as it is)

1. **C1, C2, C3, C4 and H3.** These are safety or claim fixes that should not move any paper number. Each is small. Re-run `evaluate_end_to_end` and `evaluate_robustness` after C1 and C3, and confirm `test_paper_results.py` still passes.
2. **M5 and M1.** Show the deferral details in the queue, and translate replies before parsing.
3. **H2**, only if the follow-up harness numbers stay identical after the change.
4. **H1, M3 and M4:** do not change. The code as it stands is what produced the paper's numbers.
