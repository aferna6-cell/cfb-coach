# CFB 27 cpu-lab experiment queue — persistence and claim-situation audit (2026-12-13)

Documentation only. **No policy, queue, stopping rule, threshold or model was changed.** The fixes in §4 need Aidan's
separate approval (and, where they touch a frozen number or rule, a protocol amendment of their own).
Evidence: read-only snapshot SHA-256 6a316bdf…; lab games L1–L4 (sessions d233846e, 87f12b14, 67a6ae62, 45ef2376),
182 eligible (T2) lab snaps. Script: box-only `side_by_side.py` in the amendment working folder (not committed).

## 1. How progress is stored today

- At every cpu-lab session start `BayesSidecar._fresh_queue` refits the engine from the DB, calls `build_queue`,
  **deletes every row** of `cfb27_bayes_experiments` and saves the new queue. Items that were `done` in the previously
  saved queue are kept `done` by title match; `exp_id`s are renumbered by priority each time.
- `experiments.progress` counts **only this session's** labelled snaps (`session_obs`) per arm, stores them in that
  session's `spec_json.progress.new_snaps`, and applies the stopping rules.
- Confirmed on the snapshot: all 29 stored items with progress match L4-only counts; only 4 of 29 match the all-lab counts.

## 2. Effect on stopping decisions across the 4 lab games

| Rule (§8) | Uses | Persists across sessions? | Effect in L1–L4 |
|---|---|---|---|
| Decided: P(best) ≥ 0.95 | engine posterior (refit from the whole DB at start + incremental updates) | yes | never reached at any session end |
| Precise: every arm's 90 % width ≤ 0.20 | engine posterior | yes | never reached |
| Budget: every arm ≥ 20 new snaps | `session_obs` only | **no — resets each session** | max per-arm count: 8 cumulative; min-arm count ≤ 1 per item in both views → **0 decisions differed** |
| "Stopped stays stopped" | title match against the last saved queue only | one session deep | no item stopped, so no effect yet |

Queue churn: each session's queue has 30 items; 39 distinct titles appeared across L1–L4, 23 were in all four; consecutive
sessions differed by 10, 2 and 6 titles. Shown calls that were an active queue arm while the queue mix was on: 25, 33, 23, 21
(of 41, 49, 44, 48 lab snaps).

**Conclusion:** no stopping decision has been affected yet, but the budget rule is structurally per-session (at ~1 snap
per arm per game it would never fire), "stopped stays stopped" only survives one rebuild, and `exp_id` is not a stable key.

## 3. Claimed situation vs general snaps of the tagged setups

`progress` counts every snap of an arm's setup regardless of situation, and the cpu-lab policy boosts queue arms in any
non-high-leverage spot. For the active **ebook situation-claim** experiments (counted per item over L1–L4, each session's own queue):

| Claim experiment | In the claimed situation | Elsewhere (general) |
|---|---|---|
| Redzone 10–20 | 2 (1 success) | 6 |
| Inside Own 10 | 0 | 9 |
| Long Yardage | 3 (2 success) | 6 |
| Short Yardage | 3 (3 success) | 8 |
| Medium Yardage | 0 | 8 |

All lab snaps of tagged setups, per tag (in claimed situation / total): Short Yardage 4/33, Medium 3/38, Long 6/24,
1st & 10 14/38, Redzone 10–20 6/32, Inside Own 10 0/25. Only in-situation snaps can test a claim; the rest are general
observations of the play. Setup-comparison and untested-formation items are situation `any`, so all of their snaps count.

## 4. Recommended fixes (not implemented; for separate approval)

1. Persist cumulative per-arm progress keyed by a stable experiment key (type + title + arm set), counted from cpu-lab
   decisions in the DB since the item was first created, instead of `session_obs`.
2. Keep an append-only experiment history (status, stop reason, first/last seen) instead of DELETE-and-rebuild, so a
   stopped item stays stopped even if it drops out of one rebuild; give items stable ids.
3. For situation-claim items, count progress (and, if approved, apply the queue boost) only for snaps in the claimed
   situation; report general snaps of the tagged setups separately.
4. Report both counts (claimed-situation vs general) in every lab evaluation.

Items 1–3 change how §8's rules operate and so need Aidan's approval and a protocol amendment before use.
