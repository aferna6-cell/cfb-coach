# CFB 27 Defensive Phase 1 — Evaluation Protocol amendment v1.1.1 (forecast-matching rule)

| | |
|---|---|
| Protocol id | **CFB27-DEF-P1-EVAL v1.1.1** (amends the *matching rule* of v1.1; v1.0 and v1.1 stay frozen and byte-identical) |
| Date | **December 14, 2026** (America/New_York) |
| Approved by | Aidan Fernandes, 2026-12-14 12:27 PM ET: correct the defensive forecast-matching logic (displayed decision first, guarded fallback, ambiguity left unresolved), document it prospectively |
| Frozen texts | v1.0 `docs/cfb27_def_phase1_eval_protocol.md` SHA-256 `a32024ec…`; v1.1 `docs/cfb27_def_phase1_eval_protocol_v1_1_amendment.md` (unchanged; a test pins the v1.0 hash) |
| Prospective cutoff | Human games whose session starts at or after **DEF_V111_EFFECTIVE_UTC = 2026-12-14T19:00:00+00:00** (2:00 PM ET). It is fixed in the amendment commit, which is deployed before it |
| Code | `cfb_def_bayes/telemetry.py` (`link_displayed`, additive columns), `cfb_def_bayes/shadow.py` (calls it when the result is logged), `cfb_def_bayes/linkage.py` (`snap_linkage_v111`, `report_v111`, CLI `--rule v1.1.1`) |

## 1. What changes and what does not

Only **which decision is matched to a snap** changes. The metric (snap-level link rate: eligible logged defensive snaps with a
unique, complete, valid, pre-snap forecast ÷ all eligible logged defensive snaps), the 95% threshold, the eligibility rules, the
decision-level secondary metric, the unlinked-decision audit categories, Gate 1's other items, the models D0–D5, the frozen
sigmas, priors, thresholds, e-books and coordinators are unchanged. The sidecar is still shadow only and still stamps
`CFB27-DEF-P1-EVAL v1.0` on decisions. The v1.0 and v1.1 rules remain in the code and are the defaults of `report()`
and of the CLI; every earlier result reproduces under them. Nothing requires the opponent's exact play or the CPU coverage.

## 2. Why

In the Season 2 Ryan game decisions 46 and 47 were both issued for 1st & 10 at the 53. The linker attached the snap to the
**first** (46) although the call on screen, and the call executed, was the **last** (47). v1.1 conservatively counted the snap as
not unique (48/49).

## 3. The v1.1.1 rule

**Direct link (live, prospective).** When the result is logged, the sidecar already knows which decision was displayed and accepted
(the last decision of the session for that call). `link_displayed` writes that decision's `displayed_snap_id` = the defensive snap
just logged (it must match the decision's down/distance/yardline, be after the decision and not already claimed), and writes
`superseded_by` on every earlier still-unlinked decision of the session, so a stale same-situation decision can never take the snap.
Two additive nullable columns on `cfb27_def_shadow_decisions`: `displayed_snap_id`, `superseded_by` (added in place on older DBs;
NULL on every older row). The stored `snap_id` link now follows the displayed decision.

**Fallback (rows without a direct id).** Take the decisions issued after the previous logged snap and before this snap. A later
decision for a different situation supersedes everything before it, so only the contiguous tail whose situation equals the snap's
is a candidate. Then:
1. one candidate → used;
2. several (re-issues) and the snap's executed formation/play/macro matches exactly one candidate's call → that one;
3. several, all showing the same call → the latest;
4. otherwise → **ambiguous**: the snap is left unlinked (reason `ambiguous`) and counts as a failure;
5. no tail candidate → `no_linked_forecast` or `superseded_no_match`.
Two decisions both claiming one snap directly are also `ambiguous`. The chosen decision must still be complete, valid and strictly
pre-snap (v1.1 definitions). Snaps are never matched on outcome.

Unlinked-decision audit: the same categories, computed against the decisions the v1.1.1 rule chose.

## 4. Prospective evaluation and historical results

- **Preserved:** v1.0 (decision-level) and v1.1 (snap-level) results are untouched. Season 2 Ryan: **49/63 = 77.8%** (v1.0), **48/49 = 98.0%** (v1.1).
- **Exploratory only, not confirmatory:** Ryan under v1.1.1: **49/49 = 100%** snap-level (48 by single candidate, snap 5495 by execution
  evidence: the snap's executed play was Cover 4 Quarters with the 3 High C3/C4 macro, which is decision 47's call). Decision-level under the new
  rule 49/63, unchanged; the 14 unlinked decisions classify as before (8 cancelled, 4 superseded, 1 duplicate, 1 post-final, 0 potential missing gameplay).
  The game started 2026-12-13 7:41 PM ET, before the cutoff, so it stays v1.0 evidence and does **not** count toward v1.1.1.
- **Counts from zero:** v1.1.1 counts (Gate 1 (3); 6 human games / 150 linked snaps with snap link rate ≥ 95%) start with human games whose
  session starts at or after the cutoff. A game between deployment and the cutoff is v1.1 evidence only. At the amendment: **0 v1.1.1 human games, 0 snaps.**
- Gate 1 (3) under v1.1.1: one post-cutoff human game, defensive sidecar in shadow, snap link rate ≥ 95% by this rule, zero sidecar errors,
  every logged `live_call_id` equal to the displayed call, every unlinked decision classified with zero unexplained `potential_missing_gameplay`.
  Aidan's approval is still required.

## 5. Companion telemetry (no behaviour change)

`python -m cfb_coach.cfb_bayes.lab_monitor --db <copy>` is a **read-only** report of cpu-lab claim boosts: per lab game, shown calls that were
claim arms while the queue boost was on, inside versus outside the claimed situation. cpu-lab v2 and its selection are unchanged; the off-situation
boost is monitored, not altered, during this evaluation batch. On the 2026-12-13 lab games (L1–L4, `cpu-lab` v1; claim arms from the latest stored items, an approximation):
23 claim-arm shown calls with the boost on, 9 in the claimed situation, 14 outside.

## 6. Commit

Amendment commit: 6a54a7fa191d4d961d987d0bef9a3b1bfa9fb84d (2026-12-14 12:49 PM ET) on ml/lions-civil-scheme-only, parent af6ba89. v1.1.1 clock: human sessions starting at or after 2026-12-14 2:00 PM ET (19:00Z).
