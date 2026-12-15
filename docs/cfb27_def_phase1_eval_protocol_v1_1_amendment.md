# CFB 27 Defensive Phase 1 — Evaluation Protocol amendment v1.1 (link-rate clarification)

| | |
|---|---|
| Protocol id | **CFB27-DEF-P1-EVAL v1.1** (clarifies v1.0; v1.0 stays frozen and byte-identical) |
| Date | **December 14, 2026** (America/New_York) |
| Approved by | Aidan Fernandes, 2026-12-14 11:05 ET: versioned clarification, snap-level linkage primary, decision-level retained, unlinked decisions audited |
| Frozen v1.0 text | `docs/cfb27_def_phase1_eval_protocol.md`, SHA-256 `a32024ecfb6b0510a267b549ea867a761153af511539c5b8b90a033ba9793cbb` (unchanged; a test pins it) |
| Prospective cutoff | Human games whose session starts at or after **DEF_V11_EFFECTIVE_UTC = 2026-12-14T17:00:00+00:00** (see §6) |
| Code | `cfb_coach/cfb_def_bayes/linkage.py` (`snap_linkage`, `decision_linkage`, `audit_unlinked`, `score_gaps`, `report`; CLI `python -m cfb_coach.cfb_def_bayes.linkage --db <copy>`) |

## 1. What changes and what doesn't

Only the **unit of the link-rate criterion** changes, in §5 ("shadow link rate ≥ 95%") and Gate 1 (3) ("link rate ≥ 95%").
v1.0 left the denominator unstated. The implementation (`telemetry.link_rate`) used **decisions**, and the live page
issues a decision for situations that never get a defensive snap. v1.1 makes the **snap** the unit.

These do not change: D0–D5, the frozen sigmas, priors, families, success coding, every other number in §5–§6
(95%, 6 games / 150 snaps, the ΔLL rules), the sidecar (still shadow only, still stamps `CFB27-DEF-P1-EVAL v1.0`
because nothing it computes changed), the live defensive caller, both e-books and the offensive protocol. Nothing requires
the opponent's exact play or the CPU coverage. Opponent look and concept stay optional.

## 2. Primary metric: snap-level linkage

**snap link rate = eligible logged defensive snaps with a unique, complete, valid pre-snap forecast ÷ all eligible logged defensive snaps**

- **Eligible snap:** `snaps.side = 'defense'` in a session where the defensive sidecar ran (≥ 1 logged decision), with
  down 1–4, distance, yardline and a logged result.
- **Unique:** exactly one valid decision is linked to the snap, **and** no other valid, unlinked decision with the same
  down/distance/yardline was issued between the previous logged snap and this snap. If two candidate forecasts exist
  for one snap, the link is ambiguous and the snap fails.
- **Complete:** `live_call_id` plus D0, D1, D2, D3, D4, D5 and the D4 95% bounds are all present, finite and in (0, 1).
- **Valid:** mode `shadow`, no sidecar error, `protocol_id` = the frozen v1.0 id, and D4 lo ≤ p ≤ hi.
- **Pre-snap:** the decision timestamp is strictly before the snap timestamp.

Every failing snap is reported with its reason: `no_linked_forecast`, `multiple_linked_forecasts`,
`ambiguous_reissued_forecast`, `incomplete_forecast`, `invalid_forecast` or `not_pre_snap`.
Linkage itself is the existing `telemetry.reconcile` (unchanged).

## 3. Secondary metric (retained): decision-level linkage

linked decisions ÷ decisions (error-free), exactly as `telemetry.link_rate` computes it in v1.0. It is reported next to
the primary metric in every evaluation. It is not a pass/fail criterion under v1.1.

## 4. Unlinked-decision audit (every unlinked decision, separately)

| Category | Rule |
|---|---|
| `superseded_situation_change` | another decision for a different situation was issued before any snap (edit, penalty, correction) |
| `superseded_duplicate` | re-issued for the same situation, either before the snap or with the snap linked to an earlier decision |
| `cancelled_possession_end` | the next logged snap is offense, and the previous snap ended the possession (TD, INT, fumble, punt, FG, safety, any 4th-down defensive snap) or was an offensive snap |
| `post_final` | no snap was logged after the decision (game over / session closed) |
| `potential_missing_gameplay` | anything else: offense snapped next without a possession-ending result, or the next defensive snap's situation differs and was not forecast |

`score_gaps` adds context: score changes between consecutive logged snaps that no logged scoring result explains. These
are labelled "consistent with an unlogged FG/PAT" (kicks are not logged snaps) or "unexplained".

## 5. Gate 1 (3) under v1.1

At least one live human game **starting at or after the cutoff**, defensive sidecar in shadow, all of these:
snap link rate ≥ 95%; zero sidecar errors; every logged `live_call_id` equal to the call the live caller showed
(`cfb27_civil_calls`); every unlinked decision classified, with **zero `potential_missing_gameplay`** left unexplained
(each one is resolved in the report or the game does not satisfy (3)). The decision-level rate is reported alongside.
(1), (2) and (4) are unchanged. Aidan's explicit approval is still required.

## 6. Prospective cutoff and historical results

- **v1.0 results are preserved as reported.** The Season 2 Ryan game (session 7b54a5fb, started 2026-12-13 19:41 ET)
  was played before this amendment. It stays **v1.0 evidence**: decision-level link rate 49/63 = 77.8%, which does
  **not** meet v1.0 Gate 1 (3) as implemented.
- Under the v1.1 metric the same game is shown **retrospectively and non-confirmatory**: 48/49 = 98.0% (one snap,
  5495, fails as `ambiguous_reissued_forecast`: decisions 46 and 47 were both issued for 1st & 10 at the 53). Unlinked
  decisions: 8 cancelled (possession end), 4 superseded (situation change), 1 superseded (duplicate), 1 post-final,
  0 potential missing gameplay. The one score gap (+3 after snap 5473) is consistent with an unlogged FG. This game
  **does not count** toward v1.1 Gate 1 (3) or the v1.1 prospective minimums.
- **v1.1 clock:** counts for every link-rate-dependent criterion (Gate 1 (3); §5's 6 human games / 150 linked snaps
  with link rate ≥ 95%) start from zero with human games whose session starts at or after
  **DEF_V11_EFFECTIVE_UTC = 2026-12-14T17:00:00+00:00** (2026-12-14 12:00 ET). It was fixed in the amendment commit (11:46 ET), before any game it governs. The defensive sidecar did not change, so a human game that starts after the cutoff counts even if the laptop is still on the older commit.
  At the amendment: **0 v1.1 human games, 0 snaps.**

## 7. Known issue (not fixed; proposed for approval)

When the page re-issues a decision for the same situation before the snap (Ryan decisions 46/47), `telemetry.reconcile`
links the snap to the **first** decision, but the call shown at the snap was the **last** one. v1.1 counts such snaps as
not unique, so the metric stays conservative. Proposed plumbing fix, pending Aidan's approval: link to the last valid
pre-snap decision with the matching situation. It would change which logged forecast is scored, so it was not applied.

## 8. Commit

Amendment commit: d4761cda472adfefab9ffd69ac2f471df1040624 (2026-12-14 11:46 ET) on ml/lions-civil-scheme-only, parent d60cabc. v1.1 prospective clock: human sessions starting at or after 2026-12-14 12:00 ET (17:00Z).
