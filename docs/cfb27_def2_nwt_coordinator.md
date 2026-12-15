# CFB27-DEF2-NWT: rules-only Phase 2 defensive coordinator (catalog v1.0)

**The default defense for human-opponent CFB 27 civil games** (Aidan, 2026-12-15). The 4-2-5 Zone Pressure 17-call defense is unchanged and stays available as a rollback. CPU games and CPU lab v2 are unchanged.

## Launch

```
# human game: DEF2-NWT is the default, no flag needed
python3 -m cfb_coach play --game cfb27 --civil-scheme-only --opponent <team>

# human game, roll back to the 4-2-5 17-call scheme
python3 -m cfb_coach play --game cfb27 --civil-scheme-only --opponent <team> --defense-scheme 425

# CPU game / CPU lab v2: unchanged (offense-only; with --cpu-defense the defense is the 4-2-5 scheme)
python3 -m cfb_coach play --game cfb27 --civil-scheme-only --opponent cpu --bayes-policy cpu-lab
```

--defense-scheme p2-nwt is only needed to run DEF2-NWT against the CPU (--opponent cpu --cpu-defense --defense-scheme p2-nwt); it is refused with --bayes-policy cpu-lab and without --civil-scheme-only.

The launcher prints "DEFENSE SCHEME: ..." (and why: default / rollback / CPU default), the live page header shows "defense: DEF2-NWT (Nickel Wide + 3-4 Tite)" or "defense: 4-2-5 Zone Pressure", and every DEF2-NWT call is labeled "CFB27-DEF2-NWT v1.0 · HEURISTIC (rules-based)".

## What it does

- Picks one of 18 setups (Nickel Wide + 3-4 Tite) from down, distance, field position (yards from our goal), score and quarter (plus the two-minute flag). Priority: inside 10 -> 11-20 -> typed looks -> short yardage -> leading late -> trailing late on a passing down -> passing down -> base down.
- Typed looks on the situation line only refine the pick (2x2, trips, 4x1, empty, bunch, rpo, qb run, i-form, gun/uc run, slot left/right, hb left/right, strength left/right). The opponent's play and formation are never required; coverage/concept hints are ignored.
- Deterministic rotation with a repetition guard: never the same setup back to back when another candidate exists.
- Card = big call, macro name, stunt name, adjustments with Xbox buttons, short "If" lines, user line only if the PDF lists one, one small "why" line. Anything the PDF names without buttons is shown name only.
- No model, no benchmark data. Per-snap execution evidence (confirm / "ran different") attaches to the call; the standing 4-2-5 defense attestation does not apply to these calls.

## Data and isolation

- Log table cfb27_def2_nwt_snaps (created lazily with CREATE TABLE IF NOT EXISTS; no migration). Read-only joiner: cfb_def2_nwt.telemetry.eval_rows(db_path) for CFB27-DEF-P2-EVAL.
- Nothing is written to cfb27_civil_calls or cfb27_def_shadow_decisions; the 4-2-5 shadow sidecar is not started in a DEF2-NWT session; no 4-2-5, offense, e-book, CPU lab or Madden module is imported or changed.
- The live page's snaps table still gets the normal snap row for each defensive snap. The frozen P1 loader reads every defensive snaps row of civil sessions, so exclude the session ids listed in cfb27_def2_nwt_snaps when running P1 analysis; P2-EVAL starts from that table.
- Catalog: cfb_coach/cfb_def2_nwt/data/def2_catalog_v1.0.json (the scheme only; no Civil.GG material, no game data).
