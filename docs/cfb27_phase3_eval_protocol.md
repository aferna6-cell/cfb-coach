# CFB 27 Phase 3 — Evaluation Protocol (pre-registration)

| | |
|---|---|
| Protocol id | **CFB27-P3-EVAL v1.0** |
| Date | **December 12, 2026** (America/New_York) |
| Status | **FROZEN — PRE-REGISTERED BEFORE NEW DATA COLLECTION** |
| Freeze cutoff | Games whose first session starts **after 2026-12-12 23:59 ET** are *prospective* |
| Engine | \`cfb_bayes-2.0.0\` (Phase 2 model, unchanged in Phase 3) |
| Machine-readable copy | \`cfb_coach/cfb_bayes/protocol.py\` (same numbers; a test pins them to this file) |
| Scope | Utah civil dynasty (CFB 27), offense, the committed 267-setup ebook. No new plays, no coverage imputation. |

This document fixes **what will be measured, how, how much data is needed, and what would justify moving the
Bayesian engine from Shadow → CPU Lab → Human Compete** *before* any new gameplay is collected. Any change to a
number below creates a new protocol version (v1.1, …) with a new date; data analysed under a changed protocol is
reported as exploratory, and the prospective clock for the affected comparison restarts.

## 1. Data partitions

| Partition | Definition | Allowed use |
|---|---|---|
| **H — historical** | Every game whose first session started on or before the freeze cutoff. Includes Season 1, Season 2 and the Gio game even though Season 2 / Gio are still on the laptop and have not been analysed yet. | Model fitting, the Season 2 refresh, chronological backtests. Season 2 results are reported as *pre-freeze collected, post-freeze analysed* (secondary, not confirmatory). |
| **P — prospective** | Games started after the cutoff, logged by the Phase 3 live page (execution marks + exact propensities). | Confirmatory evaluation and promotion gates only. Never used to choose hyperparameters, priors, policies or thresholds. |

- **Unit of analysis = game.** Split sessions are first merged into games by the existing rule
  (\`cfb_bayes.data.reconcile_games\`: same opponent and restarted within 120 s, or within 30 min with the score carried over).
- **CPU and human games are never pooled** for a primary claim. CPU = laboratory, human = competition. Cross-environment
  transfer is only ever reported as a separate secondary analysis.

## 2. Snap eligibility and execution tiers

A snap is *modelable* when it is an offensive snap with a setup in the current book, down, distance, field position and
a computable success label (\`cfb_bayes.data.modelable\`). **Snaps with unknown coverage are eligible** — coverage is not
required and is never inferred from outcomes.

| Tier | Evidence the setup actually ran | Source |
|---|---|---|
| **T1 explicit** | Per-snap confirm (\`execution_status=confirmed\`) or override with an exact setup (\`override\` + \`executed_variant_id\`). | Phase 3 page |
| **T2 attested, override available** | Standing attestation while the one-tap *Changed play* control was on screen (\`execution_source=standing_attestation\`, \`override_flag=0\`). | Phase 3 page |
| **T3 attested, legacy** | Phase 1/2 logs: blanket attestation, no override control in use (\`override_flag\` NULL). | History |
| excluded | Override with an ambiguous setup (\`override\`, \`executed_variant_id\` NULL), \`unknown\`. Counted in the audit, never assigned a setup. | — |

**Primary analyses use T1 + T2** (prospective) and T1 + T2 + T3 (historical). Pre-specified sensitivity analyses:
T1 only, and excluding every game with any override. The override rate (overrides / labelled snaps) is reported per game.

## 3. Optional pre-snap shell

- Values: \`one_high\`, \`two_high\`, \`zero_high\`, or NULL. NULL is the default and is always acceptable.
- It is logged on the snap it describes (sent with that snap's result). It is **not** used by any live call in v1.0.
- The ebook coverage-claim hypothesis (setups tagged as beating a shell succeed more against it) is tested **only** on
  snaps with an observed shell, with a game-clustered 95 % CI for the difference in success. It is reported, not used,
  until ≥ 150 shell-tagged CPU snaps exist. Missing shells are never imputed.

## 4. Models compared (fixed list)

M0 global rate · M1 down-and-distance baseline · M2 raw setup mean · M3 raw base-play mean ·
**M4 empirical-Bayes situational + shrunk play/formation (benchmark)** · M6 L2 logistic ·
existing live coach (logged utility) · **Bayes hierarchical engine** · Bayes + ebook situation claims.
Training is prequential: game *g* is scored by models trained only on games < *g* (first 3 games train-only).
Within-training empirical-Bayes estimation of variance components is part of the model definition and is allowed;
**nothing else is tuned.**

## 5. Metrics

**Primary (predictive):** log loss of P(success) on prospective **CPU** games, Bayes vs M4, paired per snap,
summarised as the mean difference ΔLL = LL(Bayes) − LL(M4) (negative = Bayes better). Note: `validate.py` prints
the improvement LL(M4) − LL(model), i.e. −ΔLL; `protocol.gate1_statistical` converts it.

**Secondary (reported for every model):** Brier score; AUC; calibration slope (logistic recalibration) and ECE
(10 equal-width bins); success over expected by predicted tier; turnover rate and sack rate per play; outcome-bucket
log loss; provisional EPA (labelled provisional: the EP table is not fitted to CFB 27 data).
Key secondary hypotheses (Holm-corrected as a family of 3): Brier difference vs M4, calibration slope of Bayes,
ΔLL on the human held-out games.

**Policy value (off-policy, prospective only):** self-normalised IPS (SNIPS) and doubly robust (DR, direct model =
Bayes engine trained on prior games only) estimates of success rate and EPA, using the **logged exact propensity of the
shown call** (\`shown_propensity\`). Weights reported clipped at 20 and unclipped.

## 6. Uncertainty rules

- All intervals are **game-clustered percentile bootstrap 95 % intervals**: games resampled with replacement,
  1000 replicates, seed 11 (\`validate.boot_ci\`). Snap-level intervals are never reported as evidence.
- Superiority = the 95 % CI of the difference excludes 0 in the favourable direction. Non-inferiority margins are fixed
  below. "Not significant" is reported as *inconclusive*, never as "no difference".

## 7. Minimum samples before any claim

| Claim | Minimum |
|---|---|
| Predictive superiority / non-inferiority (prospective CPU) | ≥ 8 games **and** ≥ 250 modelable snaps |
| Any human-game predictive claim | ≥ 6 human games and ≥ 150 snaps |
| Policy-value (OPE) claim | Kish ESS ≥ 100 **and** ESS ≥ 10 % of snaps; ≥ 95 % of target-policy mass inside the logged support; every decision's logged probabilities sum to 1 (|Σ−1| ≤ 1e-3) and the shown setup has probability > 0 |
| Per-setup ranking statement | ≥ 15 labelled snaps for that setup in that environment |

If a minimum is not met the result is reported as *insufficient data*, regardless of the point estimate.

## 8. CPU laboratory stopping rules

Per experiment-queue item (\`cfb_bayes.experiments.STOP\`), checked after every logged snap:
1. **Decided:** one arm has P(best) ≥ 0.95 → stop, report the winner.
2. **Precise:** every arm's 90 % posterior interval width ≤ 0.20 → stop.
3. **Budget:** every arm has ≥ 20 new snaps → stop as *inconclusive*; do not keep testing.
Plays already well established (n ≥ 30 and 90 % interval width ≤ 0.5) get no extra lab snaps. The queue is rebuilt from
the DB at the start of each cpu-lab session; stopped experiments stay stopped. High-leverage spots (Q4 within 8 points,
4th down) use the tight viability floor and no queue boost. Lab never overrides legality checks.

**Harm guard (CPU lab):** after ≥ 4 cpu-lab games, if the game-clustered 95 % CI of (realised success − M4-predicted
success of the shown calls) lies entirely below −0.05, revert to shadow and report.

## 9. No peeking

- Hyperparameters, priors, policy constants (cpu-lab β 0.5, floor 0.6, tight floor 0.2, 400 draws, queue mix 0.35;
  human-compete κ 0.5, margin 0.40, temperature 0.12), success rule, bins, comparators and thresholds are frozen.
- Prospective outcomes are never used to pick seeds, re-run with different settings, drop games, or re-define success.
- **Look schedule:** confirmatory evaluation only at (a) the Season 2 refresh (historical, secondary) and (b) after
  every 4th prospective CPU game for the harm guard; the primary prospective analysis runs once both minimums in §7 are
  met. Extra looks are reported as such.
- Every evaluation records the git commit, \`ENGINE_VERSION\`, and the SHA-256 of this file
  (\`run_phase3_refresh.py\` does this automatically).

## 10. Promotion gates

**Gate 0 — Shadow (current default).** Live calls unchanged; Bayes decisions logged. Rollback: \`--bayes-policy off\`.

**Gate 1 — Shadow → CPU Lab** (all required):
1. Season 2 refresh completed on a backed-up copy of the laptop DB.
2. Historical held-out ΔLL(Bayes − M4): point estimate ≤ +0.005 and 95 % CI upper bound < +0.010 (non-inferior).
3. Bayes calibration slope in [0.7, 1.4].
4. Telemetry verified: e2e tests pass; on the first real shadow game 100 % of decisions pass the propensity check and
   ≥ 95 % of offensive snaps are linked to their decision.
5. Aidan's explicit approval.

**Gate 2 — CPU Lab → Human Compete** (all required):
1. ≥ 12 prospective CPU games and ≥ 400 eligible cpu-lab snaps with exact propensities (T1 + T2).
2. Prospective CPU primary: ΔLL CI upper bound < 0 (superior) **or** < +0.010 (non-inferior) with Brier non-inferior.
3. OPE on prospective CPU games: diagnostics of §7 met and DR success-rate difference (lab policy − live coach) 95 % CI
   lower bound > −0.02.
4. Human shadow evidence: ≥ 4 human games / ≥ 150 snaps with human-compete shadow logs; OPE diagnostics met;
   DR difference CI lower bound > −0.02. Human-game claims never rely on CPU results alone.
5. Harm guard never tripped; no promotion within the week of an elimination/playoff game.
6. Aidan's explicit approval.

**Rollback (any mode):** \`--bayes-policy off\` (pre-Phase-2 coach) or \`--bayes-policy shadow\`; any sidecar error
already falls back to the live coach automatically and is logged.

## 11. Reporting

Every report states: partition (H / P), tiers used, games and snaps per environment, all models' metrics with
game-clustered CIs, OPE diagnostics, which gate criteria are met / unmet / insufficient, commit, engine version and this
file's SHA-256. Predictive accuracy and causal policy value are reported in separate sections; no policy is called
better unless §10's criteria hold.
