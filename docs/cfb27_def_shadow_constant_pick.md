# Why the defensive shadow pick never varies (CFB27-DEF-P1, investigation 2026-12-14)

Read-only investigation. **No model, sigma, prior or candidate rule was changed.** Script (box only):
`shadow_pick_investigation.py` in the 2026-12-14 work folder, run on the post-Ryan laptop snapshot.

## Observation

Season 2 Ryan game: 63 of 63 decisions had shadow pick `cfb_match_cover3`. The live caller used 7 different calls.
`opp_formation` was NULL on all 63.

## Evidence

1. **One candidate set every snap.** All 63 decisions logged the same 15 legal calls (1 distinct set) in the same
   D4 order (1 distinct ranking). Best-to-second margin: 0.0010–0.0016 in P(success allowed).
2. **The model is additive with no situation × call interaction.** `D4.x(o, call) = sit_x(o) ⊕ one-hot(formation,
   family, call)`, so logit p = situation term + call effect. The situation shifts every call by the same amount, which
   means the argmin over calls is the same in every situation. Only the Laplace correction z/√(1+πv/8) could reorder
   near-ties. Refitting exactly as the sidecar did (139 pre-game snaps, frozen sigmas 0.05/0.3/0.05) reproduces the
   logged forecasts to 4 decimals (cover3 0.6995, cover9 0.7007, …). Over a 600-situation grid the argmin never moved.
3. **Frozen sigmas put almost all call variation in the family term.** Family σ is 0.3, while formation and call σ are
   each 0.05. Pre-game effects: single_high_c3 calls −0.124 to −0.142, two_deep about −0.085, pressure about +0.085,
   quarters +0.20 to +0.21. Within single_high_c3 the call effects differ by ≤ 0.02 logit, and cover3 had the lowest.
4. **No in-game update.** The defensive sidecar fits once at session start and has no incremental posterior update
   (the offensive one does), so the ranking cannot move during a game.
5. **The pick is data-driven, not hard-coded.** Refitting with the Ryan game included moves the argmin to
   `cfb_match_cover2` (two_deep) in all 600 grid situations.
6. **Missing inputs do not matter here.** `opp_formation` is not a D4 feature. The sit line has no look typed, and the
   protocol never requires it. Quarter and score were present when typed. Neither would change the ranking (point 2).

## Root cause

Model structure as frozen in CFB27-DEF-P1 v1.0, not a code or plumbing bug: an additive hierarchical logistic with
no situation interactions, a fixed full candidate set, tiny call-level σ, and no in-game updating. Together these
make the argmin a single call for a whole game, and it changes only between games when the refit moves the family
or call effects.

## Not done (would retune the frozen model; options for a future Phase 2 protocol, Aidan's approval needed)

- add situation × family interactions (down/distance band × family) to D4;
- report a shadow *distribution* (P(best) or Thompson draw) instead of the deterministic argmin;
- incremental in-game posterior updates like the offensive sidecar.

Shadow-pick agreement with the live call (11 of 63) is therefore not a meaningful Gate 1 signal, and Gate 1 does not use it.
