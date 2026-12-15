# CFB27-DEF-P1-EVAL v1.0 — frozen defensive evaluation protocol (CFB 27 civil dynasty)

Frozen: 2026-12-13 (before any new defensive validation data is collected). Code: `cfb_coach/cfb_def_bayes/`
(constants mirrored in `cfb_coach/cfb_def_bayes/protocol.py`; a test fails if the two disagree).

This protocol covers **defense only**. It is completely separate from the offensive protocol
`docs/cfb27_phase3_eval_protocol.md` (CFB27-P3-EVAL v1.0), which is unchanged: offensive and defensive data,
metrics, gates and approvals are never pooled. Any change below requires a new version number (v1.1, v2.0, ...);
in-place edits are not allowed.

## 1. Scope and what is preserved

- Scheme: the 17 approved Civil.GG 4-2-5 Zone Pressure calls (11 in 4-2-5 3 High, 6 in 4-2-5 Even), every
  adjustment, the macro-only defensive display and the user responsibilities stay exactly as they are.
- Live defensive caller: `cfb_scheme.madden_defense.call_defense` (Madden --ravens-defense prior-only path + CFB leans)
  stays the only source of shown defensive calls. Madden behaviour is not changed.
- The defensive Bayesian engine runs in **shadow only** (`--def-bayes-policy shadow`, the default). It has
  no active mode. Rollback: `--def-bayes-policy off` (sidecar not started; identical to the pre-Phase-1 coach).

## 2. Data

Development (historical) set: every defensive snap in the read-only extract of `/home/aidan/.cfb-coach/madden27.db`
taken 2026-12-13 11:38 AM ET, SHA-256 `526cea26ac875744a9184de367a0303d59db10a56ec0dd55e5bcc2a059bd799e`
(139 defensive snaps, 5 reconciled human games, 0 CPU defensive snaps). Everything fitted, tuned or explored in
Defensive Phase 1 used only this set.

Prospective set: human-opponent games whose first defensive snap is logged after the freeze
(`DEV_CUTOFF_UTC = 2026-12-13T16:38:00+00:00`) with the shadow sidecar running.

Eligibility:
- **Marginal (call-independent) learning** (D0, D1, D2; situation terms of D4): every defensive snap in a civil
  session with down, distance, yardline and a computable success label. Unknown opponent formation, concept or
  run/pass class and unknown execution **never** exclude a snap from marginal learning.
- **Call-level learning** (D3 call shifts; formation/family/call terms of D4): only snaps whose executed call is
  evidenced. Evidence hierarchy: per_snap_override (the exact call picked) > per_snap_confirm > standing_attestation
  > snap_verified (snaps.executed_status = identified) > none. A recommendation alone is never an execution.
- CPU defensive snaps (only with --cpu-defense) are analysed separately and never pooled with human games.
- No fabrication: opponent concept / formation / run-pass class come only from what Aidan typed (their tag, the
  sit-line look). An incompletion, interception or sack is recorded as "pass implied by the result" in a separate
  field, never written into the concept. Missing scores stay missing (D2/D4 use a missing indicator).

Outcome coding (offense's result seen from the defense; `data.code_outcome`): success uses the codebase rule
(`cfb_bayes.outcomes.success_of`: 40% / 60% / 100% / 100% of the distance on downs 1-4; TD = success;
turnover / sack / incompletion = failure). Yards: numeric result; incomplete = 0; TD with no yards = yards to our goal
(defensive yardline), flagged derived; INT/fumble yards unknown. Explosive = 20+ yards (primary) and 15+ (secondary)
because the play type is almost never known. Sacks count only when logged as "sack".

## 3. Session reconciliation (defensive rule v2)

Consecutive sessions vs the same opponent form one game only when (a) the frozen time rule would merge them
(restart within 120 s, or within 30 min with the score carried over) **and** (b) there is no game-boundary evidence:
no quarter regression, no score regression on either side, and not "earlier session ended in Q4/OT, later opens in
Q1". Evidence (b) always wins; missing quarters/scores are no evidence. On the 2026-12-13 extract this changes exactly
one boundary: the Dec 11 CPU sessions (2:46 PM ET and 3:12 PM ET; Q4 17-24 then Q1 3-7) become two games. Defensive
games are unaffected (all 5 human games identical under v1 and v2). The offensive loader
(`cfb_bayes/data.py`) and CFB27-P3-EVAL v1.0 keep the old rule until a separately versioned offensive protocol
adopts v2.

## 4. Models (pre-specified; hyperparameters frozen)

| Id | Model | Frozen settings |
|----|-------|-----------------|
| D0 | Global success rate allowed | Jeffreys beta-binomial mean |
| D1 | Down-and-distance cells | 7 cells (1st; 2nd 1-3/4-6/7+; 3rd-4th 1-2/3-6/7+) shrunk to D0 with K = 8 |
| D2 | Situation logistic | intercept N(0,2^2); down, log distance, short, red zone, goal-to-go, field position, Q4, score diff, score-missing N(0,1) |
| D3 | EB shrunk individual calls | D1 baseline + call log-odds shift N(0, tau^2), tau by marginal likelihood on {0.02..1.0} |
| D4 | Hierarchical Bayes | D2 situation terms + formation + family + call random effects; sigmas by Laplace evidence on {0.05, 0.15, 0.3, 0.5, 0.8}^3; shadow engine uses the frozen historical EB sigmas (formation 0.05, family 0.3, call 0.05) |
| D5 | Existing live prior-only coordinator | predicted_offense_success of the call it made (logged trace; recomputed from unchanged code when no trace) |
| D4o | Exploratory secondary only | D4 + opponent random intercept (added after the historical replay; never a primary comparator) |

Families (pooling only): single_high_c3 (3 Double Cloud / Sky / Cover 3 Match / Run D / RPO D / QB RPO D / Cover 9),
quarters (Cover 4 Quarters x2, Palms, Cover 6), two_deep (Cover 2 Match, Tampa 2), pressure (Hot Blitz 3, LB Blitz 0).

## 5. Evaluation

- Primary metric: log loss of P(offensive success allowed), scored on prospective human games.
- Genuinely prospective forecasts are the ones the shadow sidecar logs **before** the outcome
  (`cfb27_def_shadow_decisions.live_p_d0/d1/d2/d4/d5`). A chronological refit replay (fit on games < g, score g)
  is a secondary analysis.
- Secondary: Brier, AUC, calibration slope and intercept, ECE, explosive-20 log loss, yards-allowed MAE.
- Intervals: game-cluster bootstrap (2000 reps, seed 27) and snap-level bootstrap; both reported.
- Minimum prospective sample before any verdict: **6** human games and **150** linked defensive snaps
  (MIN_PROSPECTIVE_HUMAN_GAMES = 6, MIN_PROSPECTIVE_SNAPS = 150), shadow link rate >= 95%.
- Decision rules: a model is "validated better than D0" only if the upper 95% game-cluster bound of
  ΔLL(model − D0) is below 0; non-inferiority margin 0.01. Individual-call modelling is unlocked only if, on
  prospective data, D3 or D4 beats D1 with that rule and the EB call scale exceeds 0.15 with >= 10 executed snaps
  on >= 8 calls. Otherwise pooling (global / situation / family) stays the default.
- Forbidden: tuning any model, prior or threshold on prospective data; re-scoring with a different model after
  seeing results; changing this file in place.

## 6. Defensive Gate 1 (promotion beyond Phase 1)

All must hold: (1) this protocol frozen and committed; (2) defensive shadow tests pass with zero offensive/Madden
regressions; (3) at least one live human game with the defensive sidecar in shadow: link rate >= 95%, zero sidecar
errors, and every logged live_call_id equal to the call the live caller showed (cfb27_civil_calls); (4) Aidan's
**explicit approval**. Passing Gate 1 only permits continued shadow logging and the design of a Phase 2 policy. It
never activates a defensive policy: that needs a new protocol version, the prospective minimums above, and another
explicit approval.

## 7. Rollback guarantees

- `--def-bayes-policy off` starts no sidecar; the defensive caller is then byte-identical to pre-Phase-1.
- In shadow the sidecar's hook returns nothing and never edits the call object; any exception disables it for the
  rest of the session and is logged in its own table.
- Telemetry is one additive table (`cfb27_def_shadow_decisions`); no existing table or column is changed, so
  dropping it is safe.
