"""CFB27-DEF2-NWT: the rules-only Phase 2 defensive coordinator (Nickel Wide + 3-4 Tite), catalog v1.0.

Default defense for human-opponent CFB 27 civil games (launcher: --defense-scheme 425 rolls back to the 4-2-5 17-call scheme,
whose code is untouched; CPU games and CPU lab v2 are unchanged). Stdlib only. HEURISTIC / rules-based: no model, no benchmark
data, and it never needs the opponent's play or formation.
"""
SCHEME_ID = "CFB27-DEF2-NWT"
CATALOG_VERSION = "1.0"
RULES_VERSION = "p2-nwt-rules-1.0"       # bump whenever rules.py changes how a setup is picked
FLAG_VALUE = "p2-nwt"
LABEL = "CFB27-DEF2-NWT v1.0 · HEURISTIC (rules-based)"
LABEL_SHORT = "DEF2-NWT · HEURISTIC"
