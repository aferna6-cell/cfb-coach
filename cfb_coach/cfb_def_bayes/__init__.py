"""CFB 27 defensive Bayesian shadow engine (Defensive Phase 1). Strictly separate from the offensive cfb_bayes engine.

Shadow-only: it never changes a live defensive call. The live 4-2-5 Zone Pressure caller
(cfb_scheme.madden_defense, prior-only Madden --ravens-defense path) stays the only source of shown calls.
Evaluation rules: docs/cfb27_def_phase1_eval_protocol.md (CFB27-DEF-P1-EVAL v1.0).
"""
ENGINE_VERSION = "cfb27-def-bayes 1.0"
PROTOCOL_ID = "CFB27-DEF-P1-EVAL v1.0"
