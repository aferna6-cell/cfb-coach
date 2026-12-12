# CFB 27 Bayesian play-calling engine (Phase 2)

Package: `cfb_coach/cfb_bayes/` (pure standard library, no new dependencies). Engine version `cfb_bayes-2.0.0`.

This document describes the math, the three policy modes, the CLI flags, the additive telemetry schema and the rollback path.
It contains no game data. Logged games, DB copies, backtest outputs and the experiment queue live outside the repo.

## 1. What it does

* Scores every callable setup of the canonical Civil.GG book (`cfb_scheme` JSON, 267 setups, unchanged) for the current situation:
  posterior P(success), its uncertainty, a 9-bucket outcome distribution and a risk-adjusted utility.
* Updates incrementally after every logged snap (no refit needed in-game).
* Runs in **shadow mode by default**: it logs what it would have called, with exact candidate probabilities, and never changes the live call.
* Two opt-in policies, behind explicit flags: `cpu-lab` (structured exploration vs the CPU) and `human-compete` (risk-adjusted mixed strategy vs humans).

## 2. Success model: logit-scale random-effect tree + crossed situation levels

Success follows the existing definition (40% of yards to go on 1st, 60% on 2nd, 100% on 3rd/4th, TD = success).

logit P(success | setup s, context c) = mu + sum over crossed levels of u_level(c) + sum over tree nodes on the path of v_node(s, env)

* **Crossed levels** (each a single Gaussian random effect, shrinkage k chosen by type-II MAP on a log-normal hyper-prior):
  down-and-distance band (k0 10), red zone yes/no (yardline >= 80, k0 50), environment cpu/human (k0 50),
  opponent family for human games (k_min 20, k0 50), and an optional ebook-situation-claim indicator (off in production; see section 8).
* **Nested tree**: family > formation > base play > setup > setup x environment.
  Every node has a Gaussian effect with prior variance 1/k_level, in "equivalent snaps".
  Posteriors are **exact** for the Gaussian working model. Precision messages go up the tree and cavity messages come down,
  so each snap counts once (no stage-wise double counting).
  Per-level k is set by coordinate ascent on the exact log marginal likelihood plus a log-normal hyper-prior centered at 125 per level.
* **Working response**: one IRLS step around the crossed-level fit. The residual is r = y - p and the weight is w = p(1-p).
* **Uncertainty**: the posterior variance of the summed path effect, mapped through the logistic with the delta method. This gives sd_success.

CPU and human games share the tree (shared priors). The environment shows up as a crossed level and as the leaf-level setup x env node,
so human evidence moves human predictions more than CPU predictions and vice versa.

## 3. Outcome distribution (Dirichlet tree)

Buckets: turnover, sack, negative, zero, short (1-4), medium (5-9), long (10-19), explosive (20+), TD.

* Situation cell = field third x early/late down. Counts are standardized by the cell so that play effects are not confused with situation.
* Each tree level is a Dirichlet posterior with the parent as its prior (cavity prior: the parent minus this child's own counts).
  The concentration alpha per level is chosen by Dirichlet-multinomial type-II maximum likelihood on a grid.
* There is a family-level environment tilt, and run plays get a reduced sack share.
* A 2% robustness floor mixes in the situation-cell distribution, so no outcome is treated as impossible just because a sparse branch never saw it.

## 4. Utility (risk adjustment)

U = E[EPA | distribution] + conv_w * P(success)

* EP comes from a **provisional generic EP surface. It is not calibrated to CFB 27**, and every report labels it that way.
* conv_w is 0.6 on 1st/2nd down and 1.6 on 3rd/4th.
* Protect (Q4, leading): penalties of 1.5 x P(TO), 0.5 x P(sack) and 0.3 x P(negative).
* Chase (Q4, trailing): bonus of 1.0 x P(long + explosive + TD).
* sd_U is analytic and comes from the success posterior.

## 5. Policies

### CPU lab (`--bayes-policy cpu-lab`, CPU games only)

* Top-two Thompson sampling with beta = 0.5 and 400 Gaussian posterior draws per decision.
  The propensity of each option is exact:
  pi(a) = beta P1(a) + (1 - beta) P1(a) sum over I != a of P1(I) / (1 - P1(I)).
* Viability floor: options more than 0.6 utility below the best posterior mean are dropped.
  In high leverage (Q4 within 8 points, or any 4th down) the floor tightens to 0.2.
* Experiment queue: with probability 0.35 (0 in high leverage) the policy restricts itself to the active arms of the top queued experiment
  that are viable here, then applies TTTS among them.
* Stopping rules per experiment: 20 snaps per arm, P(best) >= 0.95, or 90% CI width <= 0.20 (whichever comes first).
* Well-sampled plays are put on an "established" list and get no extra lab snaps.

### Human compete (`--bayes-policy human-compete`, human games only)

* Pessimistic score = U - 0.5 sd_U - repetition cost - adaptation cost.
* Mixed strategy: softmax over the options within max(0.40, sd_best) of the best score, at temperature max(0.12, 0.5 sd_best).
  The play is unpredictable, but bad options are never sampled.
* Repetition cost: 0.08 for each identical setup in the last 8 calls, and half that for siblings (same base play).
* Adaptation detector: per concept, a Wald log-likelihood ratio for "this opponent has knocked 0.25 off our success rate on it".
  When LLR > log 3 with n >= 2, the concept is flagged and pays a 0.20 adaptation cost.
* Coverage is never assumed. The policy only conditions on a shell the user actually logged pre-snap (optional field).
  With no shell, rankings are identical to shell = None (this is tested).

### Shadow (default)

The engine runs and logs exactly as the CPU lab or human policy would for that game type. The live call is returned unchanged.

## 6. Live integration, legality and display

* `CivilSchemeSession` calls `sidecar.after_call(situation, call)` after the existing call is built.
  Any exception disables the sidecar for the session, logs an error row, and the live call proceeds untouched.
* In active modes the chosen setup is rebuilt through the existing `build_call` path and re-checked with the existing `revalidate_call`.
  All legality checks still apply. Display rules are unchanged: big blue play text, individual offensive adjustments, short reads list,
  shotgun click count. Active-mode calls are labeled **EXPERIMENTAL**.
* A mode / game-type mismatch (cpu-lab vs a human, human-compete vs the CPU) refuses to start rather than silently falling back.

## 7. Flags, launch and rollback

```
# default (shadow, live caller unchanged)
PYTHONPATH=. python3 -m cfb_coach play --game cfb27 --civil-scheme-only --opponent cpu
# opt-in modes (only after owner approval)
PYTHONPATH=. python3 -m cfb_coach play --game cfb27 --civil-scheme-only --opponent cpu --bayes-policy cpu-lab
PYTHONPATH=. python3 -m cfb_coach play --game cfb27 --civil-scheme-only --opponent <name> --bayes-policy human-compete
# rollback: engine fully off (no fit, no logging)
PYTHONPATH=. python3 -m cfb_coach play --game cfb27 --civil-scheme-only --opponent cpu --bayes-policy off
# optional metadata logged with each decision
--cpu-difficulty <level> --season <n> --roster-note "<text>"
# offline validation / queue refresh against a read-only DB copy
CFB_DB=/path/to/copy.db python3 -m cfb_coach.cfb_bayes.validate --out /path/outside/repo
```

A code-level rollback is reverting the commit. The live module's only change is the guarded `bayes` hook.

## 8. Telemetry (additive, backward compatible)

The existing tables are untouched. Two new tables are created with `CREATE TABLE IF NOT EXISTS`:

* `cfb27_bayes_decisions`: session, snap index, UTC timestamp, mode, engine version, situation (down, distance, yardline, quarter, clock, score),
  env / opponent / CPU difficulty / season / roster note, optional pre-snap shell, recommended live setup, Bayes-chosen setup,
  candidates_json (setup, exact probability, mean, sd, utility), queue experiment id, policy meta, and later reconciled fields:
  executed setup, execution status (confirmed / override / attested_default / unknown), yards, success, turnover, sack, TD, drive outcome.
* `cfb27_bayes_experiments`: queue snapshots and per-experiment progress.

Historical logs cannot tell overrides apart from compliance, so they are marked `attested_default`.

## 9. Validation protocol

`python3 -m cfb_coach.cfb_bayes.validate` runs a chronological, game-level prequential backtest.
For each game after the first 3, every model is fit on the earlier games only and scored on that game.

* Comparators: existing live coach (logged utility), global rate, down-and-distance, raw setup mean, raw base-play mean,
  the Phase 1 M4 empirical-Bayes benchmark, and L2 logistic.
* Metrics: logloss, Brier, AUC, ECE, calibration slope/intercept, success-over-expected by predicted tier,
  9-bucket multiclass logloss, turnover risk, provisional EPA.
* 90% CIs from a game-clustered bootstrap. Paired differences are reported against M4.
* Off-policy checks: is the logged pool present, is the executed setup in the pool, how much support does the new policy have on the logged pool,
  and restricted self-normalized importance sampling with effective sample size.
  **No policy-superiority claim is made unless the CI excludes zero with adequate support.**

## 10. Development history (be honest about optimism)

The model structure was chosen with the same chronological backtest it is reported on:
v0 stage-wise probability-scale, then the MAP-k variant, then logit stage-wise, then the exact Gaussian tree;
the k0 and field-position encoding were picked by ablation.
That makes the reported backtest mildly optimistic for the chosen model.
Treat the Phase 2 numbers as "no worse than the benchmark, with better calibration", not as a demonstrated improvement.
The Phase 1 M4 constants were also estimated on the full data set.
