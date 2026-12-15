"""Frozen Phase 3 evaluation protocol (docs/cfb27_phase3_eval_protocol.md) as numbers + mechanical gate checks.

The markdown file is the pre-registration; this module only mirrors its thresholds so the refresh runner can report
which Gate 1 criteria are met. A test pins the two together. Changing a number here means a new protocol version.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

PROTOCOL_ID = "CFB27-P3-EVAL v1.0"
PROTOCOL_DATE = "2026-12-12"
STATUS = "FROZEN — PRE-REGISTERED BEFORE NEW DATA COLLECTION"
FREEZE_CUTOFF_ET = "2026-12-12T23:59:00-05:00"
DOC = Path(__file__).resolve().parents[2] / "docs" / "cfb27_phase3_eval_protocol.md"

BOOT_REPS, BOOT_SEED, CI_LEVEL = 1000, 11, 0.95
MIN_PROSPECTIVE_CPU = {"games": 8, "snaps": 250}
MIN_HUMAN = {"games": 6, "snaps": 150}
OPE_MIN = {"ess": 100, "ess_share": 0.10, "support_mass": 0.95, "prop_sum_tol": 1e-3, "clip": 20.0}
GATE1 = {"dll_point_max": 0.005, "dll_ci_hi_max": 0.010, "cal_slope": (0.7, 1.4), "link_rate_min": 0.95}
GATE2 = {"cpu_games": 12, "cpu_lab_snaps": 400, "dll_ci_hi_noninf": 0.010, "dr_ci_lo_min": -0.02,
         "human_games": 4, "human_snaps": 150}
HARM_GUARD = {"after_lab_games": 4, "ci_hi_below": -0.05}


def doc_sha256(path: Path | str = DOC) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def gate1_statistical(res: dict[str, Any]) -> dict[str, Any]:
    """Gate 1 criteria 2-3 from a validate.run() result. Criteria 1, 4, 5 need the real refresh / game / Aidan."""
    from cfb_coach.cfb_bayes import validate as vd
    b = res["success_models"].get(vd.BAYES) or {}
    # validate.py reports the IMPROVEMENT LL(M4) - LL(model) (positive = better); the protocol's
    # dLL = LL(Bayes) - LL(M4) is its negative (negative = better).
    imp = b.get("d_logloss_vs_M4")
    ici = b.get("d_logloss_vs_M4_ci") or [None, None]
    dll = None if imp is None else round(-float(imp), 4)
    ci = [None if ici[1] is None else round(-float(ici[1]), 4), None if ici[0] is None else round(-float(ici[0]), 4)]
    slope = b.get("cal_slope")
    s = slope[1] if isinstance(slope, (list, tuple)) else slope
    c2 = dll is not None and ci[1] is not None and dll <= GATE1["dll_point_max"] and ci[1] < GATE1["dll_ci_hi_max"]
    c3 = s is not None and GATE1["cal_slope"][0] <= float(s) <= GATE1["cal_slope"][1]
    return {"dll_vs_m4": dll, "dll_ci": ci, "non_inferior": bool(c2), "cal_slope": s, "calibrated": bool(c3),
            "statistical_criteria_met": bool(c2 and c3),
            "still_required": ["Season 2 refresh on the laptop DB", "first real shadow game telemetry check",
                               "Aidan's explicit approval"]}
