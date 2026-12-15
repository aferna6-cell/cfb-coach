"""Frozen constants of CFB27-DEF-P1-EVAL v1.0 (docs/cfb27_def_phase1_eval_protocol.md). Changing any value here
requires a new protocol version — never an in-place edit."""
from __future__ import annotations

PROTOCOL_ID = "CFB27-DEF-P1-EVAL v1.0"
FROZEN_DATE = "2026-12-13"
# Historical development set: every defensive snap logged up to and including the 2026-12-13 extract
# (SHA-256 526cea26ac875744a9184de367a0303d59db10a56ec0dd55e5bcc2a059bd799e). Prospective = human games whose first
# defensive snap is logged AFTER this freeze with the shadow sidecar running.
DEV_CUTOFF_UTC = "2026-12-13T16:38:00+00:00"
DEV_DB_SHA256 = "526cea26ac875744a9184de367a0303d59db10a56ec0dd55e5bcc2a059bd799e"
PRIMARY_METRIC = "logloss"                      # offensive success allowed, prequential game-level
SECONDARY_METRICS = ("brier", "auc", "cal_slope", "cal_intercept", "explosive20_logloss", "yards_mae")
BASELINES = ("D0", "D1", "D2", "D3", "D4", "D5")
# D4 prior scales for the SHADOW engine, frozen from the historical empirical-Bayes fit (formation, family, call).
FROZEN_SIGMAS = (0.05, 0.3, 0.05)
MIN_PROSPECTIVE_HUMAN_GAMES = 6
MIN_PROSPECTIVE_SNAPS = 150
MIN_LINK_RATE = 0.95                            # shadow decision -> logged defensive snap link rate
MIN_EXPLICIT_EXEC_RATE = 0.0                    # explicit confirms are optional; reported, not gated
NONINFERIORITY_MARGIN = 0.01                    # D4 log loss may not exceed D0's by more than this (upper 95% bound)
SUPERIORITY_REQUIRES_CI_BELOW_ZERO = True
