# CFB 27 Phase 3 — Evaluation Protocol amendment v1.2 (CPU-lab experiment tracking) and policy `cpu-lab v2`

| | |
|---|---|
| Protocol id | **CFB27-P3-EVAL v1.2** (CPU-lab tracking amendment; builds on v1.1; v1.0 and v1.1 docs stay byte-identical) |
| Lab policy | **`cpu-lab v2`** (was `cpu-lab`, now called v1); decisions carry `policy_json.lab_tracking = "v2"` and `lab_policy_version = "cpu-lab v2"` |
| Date | **December 14, 2026** (America/New_York) |
| Approved by | Aidan Fernandes, 2026-12-14 11:05 ET: fix the audit's experiment-tracking defects 1–7, version the policy and protocol if selection or stopping changes |
| Prospective cutoff | **LAB_V12_EFFECTIVE_UTC = 2026-12-14T17:00:00+00:00** (2026-12-14 12:00 ET, fixed at the amendment commit). The v1.2 lab sequence = cpu-lab games after it whose decisions carry `lab_tracking = "v2"`. Only the v2 code writes that tag, so lab games played on an older commit never count |
| Code | `cfb_coach/cfb_bayes/lab_tracking.py`, `BayesSidecar(lab_tracking="v2")` (default; `"v1"` = legacy, kept for reproduction) |
| Audit | `docs/cfb27_cpu_lab_experiment_audit.md` (unchanged) |

## 1. Do selection and stopping change? Yes, so the policy and protocol are versioned

- **Unchanged draw:** `CpuLabPolicy` constants (β 0.5, floor 0.6, tight floor 0.2, 400 draws, queue mix 0.35), the
  high-leverage rule, the viability floor, legality re-validation, `build_queue`'s item generation and priorities, the
  STOP numbers (P(best) 0.95, every arm's 90% width ≤ 0.20, 20 snaps per arm), the engine, priors, hyperparameters,
  e-books and the competitive coordinators. Given the same set of active queue arms, play-selection probabilities are
  identical.
- **Changed: which arms are active.** Budget stops now use cumulative counts, so experiments stop sooner than under the
  per-session count. Stops now persist forever, where before they survived only one rebuild. Claim items count only
  in-situation snaps. A stopped item's arms lose the queue boost. Because the active-arm set feeds the queue mix,
  **selection probabilities change** after the first such stop, and stopping behaviour changes as well. That is why
  the policy is now `cpu-lab v2` and the protocol is v1.2.
- **Not changed (needs separate approval):** the queue boost still applies to claim arms in any non-high-leverage spot,
  as in v1. Aidan approved changing what *counts*, not where the boost applies. Off-situation snaps of claim arms are
  still logged, but they are reported as general observations.

## 2. Fixes

| # | Defect (audit) | v2 behaviour |
|---|---|---|
| 1 | progress counted per session | per-(experiment, arm) counts recomputed from the DB at session start and after every logged snap (`cfb27_lab_arm_progress`) |
| 2 | stops survived one rebuild | `cfb27_lab_experiments.status = done` is never reverted; a rebuilt item with a stopped key is marked done and loses its queue boost; history is append-only in `cfb27_lab_experiment_events` (registered / seen / stopped) |
| 3 | claim progress counted every snap | budget count for `ebook_situation_claim` items = randomized snaps **in the claimed situation** (same filter as `build_queue`); off-situation snaps are reported separately |
| 4 | `exp_id` renumbered each rebuild | `exp_key = "x" + sha1(type | title)[:10]`. The title names the formation, play or claim tag. Arm sets may evolve, so counts are kept per (key, arm). `exp_id` now equals `exp_key`, and `exp_rank` keeps the priority rank |
| 5 | historical and lab snaps mixed | separate counts: `historical` (all non-lab modelable snaps), `lab_v1` (randomized before the amendment), `lab_v2` (randomized under v2: shown by the policy **and** executed as shown), `lab_nonrandom` (live call kept, override, or executed setup unknown). Only `lab_v2` feeds the budget |
| 6 | reconciliation | game counts use v1.1 boundaries (empty sessions are not games; genuine restarts merge; explicit endings split). Verified by tests and on the 2026-12-13 snapshot (§5) |
| 7 | quarter not advanced at halftime | the live page shows a small amber reminder next to the quarter box when ≥ 18 (CPU) / ≥ 28 (human) snaps are logged in Q1 or Q2. Display only: it never blocks a submit or changes a call or the logged quarter |

All persistence is additive: three new tables. `cfb27_bayes_experiments` is still written as a snapshot of the current
queue, now with stable ids. No existing table or column changes.

## 3. Prospective evaluation (the v1.0 §0 amendment rule applied conservatively)

- **Restarted at the cutoff (v1.2 lab sequence):** everything that evaluates the *lab policy*. That covers the lab
  looks, the harm-guard confirmatory series, and Gate 2 (1) (≥ 12 prospective CPU games and ≥ 400 eligible cpu-lab
  snaps), (3) (OPE of the lab policy) and (5). **At the amendment: 0 v1.2 lab games, 0 snaps.**
- **Looks:** after v1.2 lab games **4, 8 and 12**: harm guard (unchanged rule: 95% game-clustered CI of realised − M4
  predicted success entirely below −0.05 → revert to shadow), experiment status table (historical / lab_v1 / lab_v2,
  in-situation vs general), and stops. The primary analysis runs once 12 games / 400 snaps are reached. The harm guard
  is also computed on all cpu-lab games (exploratory), as in v1.1 §4.
- **Not restarted:** the offensive predictive comparisons (8 CPU games / 250 snaps; 6 human games / 150 snaps) run on
  the v1.1 clock (games starting after 2026-12-13 19:50 ET), because the models did not change. CPU games played under
  v2 count there as CPU games.
- **Earlier lab games** (L1–L4, 2026-12-13, `cpu-lab` v1) stay reported under v1.0 and v1.1 exactly as collected. Their
  snaps count as `lab_v1`. They are never counted toward v1.2 or the v2 budget.

## 4. Reproducibility

`lab_tracking="v1"` restores the old per-session tracking exactly. `build_queue`, `experiments.progress`,
`dm.load` (v1.0 default) and `run_phase3_refresh.py` are unchanged, so every earlier report reproduces. Tests pin
v1/v2 rebuilding identical items, the unchanged STOP numbers and policy constants, and the v1.0 / v1.1 doc hashes.

## 5. Verification of the v1.1 game reconciliation (fix 6)

Unit tests: genuine restart merged, back-to-back games distinct, empty sessions neither games nor bridges, explicit
final splits, `final_source` written by Game over. On the 2026-12-13 laptop snapshot the v1.1 groupings match the v1.1
report. Lab progress game counts use `dm.load(path, reconcile="v1.1")`.

## 6. Commit

Amendment commit: d4761cda472adfefab9ffd69ac2f471df1040624 (2026-12-14 11:46 ET) on ml/lions-civil-scheme-only, parent d60cabc. v1.2 lab clock: cpu-lab games after 2026-12-14 12:00 ET (17:00Z) logged with `lab_tracking = "v2"`.
