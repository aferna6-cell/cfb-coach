# CFB 27 Phase 3 — Evaluation Protocol amendment v1.1 (session reconciliation only)

| | |
|---|---|
| Protocol id | **CFB27-P3-EVAL v1.1** (amends v1.0; v1.0 stays frozen and byte-identical) |
| Date | **December 13, 2026** (America/New_York) |
| Approved by | Aidan Fernandes, 2026-12-13: correct offensive session reconciliation through a versioned v1.1 amendment |
| Introduced by | the commit that adds this file on `ml/lions-civil-scheme-only` (hash recorded in §7 by the follow-up commit) |
| Effective / v1.1 prospective clock | Games whose first session starts **after 2026-12-13 19:50 ET (2026-12-14T00:50Z)** |
| Frozen v1.0 text | `docs/cfb27_phase3_eval_protocol.md`, SHA-256 `41254afe8551e18a5efa78ea88e58f3ea538212e753257667e4cf5a6e6126b25` (unchanged; a test pins it) |
| Code | `cfb_coach.cfb_bayes.data.reconcile_games_v11`, `dm.load(..., reconcile="v1.1")`, `validate --reconcile v1.1`, `run_phase3_refresh.py --reconcile v1.1` |

## 1. What changes — and what does not

**Only** §1's rule for turning sessions into games ("unit of analysis = game") changes. Nothing else changes: the
engine (`cfb_bayes-2.0.0`), models, priors, hyperparameters, success rule, bins, comparators, every threshold and
minimum in §5–§10, the cpu-lab and human-compete policies and their constants, the experiment queue and its stopping
rules, the look schedule, both e-books, and the defensive protocol (`CFB27-DEF-P1`, reconciliation v2) are untouched.
Live play is unchanged: the sidecar still stamps decisions `CFB27-P3-EVAL v1.0` because nothing it does changed;
the reconciliation version is chosen at analysis time.

v1.0 reconciliation (`reconcile_games`) remains the default of `dm.load`, `validate` and `run_phase3_refresh.py`
so every v1.0 result reproduces byte-for-byte (tests pin `dm.load` and defensive v2 output on the three 2026-12-13
snapshots; the v1.0 refresh of the lab-evaluation snapshot reproduces lab evaluation #1's summary with zero differences).

## 2. Why

On 2026-12-13 v1.0 merged separate completed games: lab games 1+2 (restart 108 s after an explicit Game over),
lab games 3+4 (chained through a 53-second empty session that recorded game 3's final), and the 2026-12-11 CPU pair
(15 s apart, first one explicitly ended). An empty session is treated as a game segment by v1.0 and can bridge two games.

## 3. The v1.1 rule

Sessions are ordered by start. **Empty sessions** (zero logged snaps, either side) are never games and never bridge:
the boundary is evaluated between consecutive **non-empty** sessions P → N, and the restart clock runs from P's close.
At each boundary, in order:

1. **Different opponent** → new game.
2. **Explicit game identifier** — when both sessions carry `game_sessions.game_key`, equal keys merge and different
   keys split. (Reserved: no writer sets it today; the schema has no game id and `GameSession.game_id` is the session id.)
3. **Final-result status** — if P recorded an explicit final, or an empty session between P and N did, → new game.
   A later session never merges into a completed game. *Explicit final* = `final_source` ∈ {`end_game`,
   `close_explicit`}; on rows written before that column existed, a non-null `score_reconcile` (written only by the
   Game-over path). `result_wl` alone is **not** evidence: the exit handler and crash recovery fill it from the last score.
4. **Quarter / score continuity** — quarter goes backwards, P ended in Q4/OT and N opens in Q1, or either score goes
   down (last known pre-snap score of P vs first known of N) → new game. Missing quarter/score is no evidence either way.
5. Otherwise the **v1.0 time rule** decides: restart within 120 s of P's close, or within 30 min with the score carried over.

**Final result of a game:** the last explicit final among its sessions; else an explicit final recorded in an empty
session that directly follows the game (same opponent, before the next non-empty session), used only when consistent
with the game's last logged score (us ≥ last us and them ≥ last them); else the last session's close-time value,
labelled `inferred_at_close`.

**Telemetry (additive, nullable, backward compatible):** `game_sessions.final_source` — `end_game` (Game over),
`exit_inferred` (exit handler), `recovered` (next-start recovery), `close_explicit` (a close with an explicit result).
Older rows stay NULL and fall back to `score_reconcile`. Callers whose DB object lacks the keyword fall back to the old call.

## 4. Prospective evaluation under v1.0's own amendment rule

v1.0 §0: *"Any change … creates a new protocol version (v1.1, …) with a new date; data analysed under a changed protocol
is reported as exploratory, and the prospective clock for the affected comparison restarts."* Applied conservatively:

- **Affected comparisons:** everything whose unit, count or CI depends on games — the §7 prospective minimums (8 CPU games
  / 250 snaps; 6 human games / 150 snaps), the primary prospective predictive comparison, OPE CIs, the harm guard, and
  Gate 2 (12 CPU games, 400 lab snaps, 4 human games, 150 human snaps). Gate 1 refresh numbers change too (historical H
  regroups) and are reported as exploratory under v1.1.
- **Clock restart:** confirmatory counts under v1.1 start from zero with games whose first session starts after the
  effective time above. At the amendment: **0 confirmatory v1.1 games, 0 snaps.**
- **Earlier prospective games** (shadow game S1 and lab games L1–L4 on 2026-12-13, 217 offensive snaps, 182 eligible
  lab snaps) stay reported under v1.0 exactly as collected (3 games there) and are reported under v1.1 as
  **exploratory** (5 games). They are never relabelled confirmatory.
- **Harm guard (safety, not a claim):** at every 4th cpu-lab game it is computed (a) on all cpu-lab games under v1.1
  boundaries, exploratory, and (b) on post-amendment cpu-lab games only once there are ≥ 4; v1.0 grouping is reported
  alongside. If any of them trips (95 % CI upper bound < −0.05) the lab reverts to shadow. The next look is after
  cpu-lab game 8 overall, which is also post-amendment game 4.

## 5. Reporting

Every evaluation states the reconciliation version used. Until v1.1 has its own confirmatory data, reports show v1.0 and
v1.1 side by side with v1.1 prospective-era counts split into *pre-amendment (exploratory)* and *post-amendment
(confirmatory)*.

## 6. Verification at the amendment (snapshot SHA-256 6a316bdf…, 2026-12-13)

| | v1.0 | v1.1 |
|---|---|---|
| Games (total / CPU / human) | 21 / 16 / 5 | 24 / 19 / 5 |
| Merges | 6 (Ryan restart; 12/11 CPU pair; empty→shadow; L1+L2; L3+empty; empty+L4) | 1 (Ryan restart) |
| Empty sessions | counted as game segments | 2, not games (pre-shadow 22 s; post-L3 53 s) |
| Prospective CPU games / off. snaps | 3 / 217 | 5 / 217 (exploratory) |
| cpu-lab games / eligible snaps | 2 / 182 | 4 / 182 (exploratory) |
| Harm guard (95 % game-clustered CI) | +0.0033 [−0.098, +0.107] (2 units) | −0.0009 [−0.139, +0.102] (4 units) — no trip |
| Lab game 3 final | merged into lab game 4's 35–21 loss | 33–14 win (Game over recorded in the follow-up empty session; close-time 27–14 superseded) |

## 7. Commit

Amendment commit: b17e6365d04971876c2fd8096c9a5a52c122ae09 (2026-12-13 19:38 ET) on ml/lions-civil-scheme-only, parent 1f412be. The v1.1 confirmatory clock starts after 2026-12-13 19:50 ET.
