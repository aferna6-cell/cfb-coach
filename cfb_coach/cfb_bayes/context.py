"""Situation keys used by the engine. Only fields the live coach already logs; nothing new is typed live."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FIELD_ZONES = ("backed", "own", "opp", "rz", "gl")


@dataclass(frozen=True)
class Ctx:
    down: int | None
    distance: int | None
    yardline: int | None
    env: str = "cpu"                     # cpu | human (separate estimates, shared priors)
    quarter: int | None = None
    score_us: int | None = None
    score_them: int | None = None
    opponent_id: str | None = None
    shell: str | None = None             # optional pre-snap shell (one_high | two_high | zero_high); never required

    @property
    def score_diff(self) -> int | None:
        if self.score_us is None or self.score_them is None:
            return None
        return int(self.score_us) - int(self.score_them)


def dd_band(down: Any, distance: Any) -> str:
    try:
        d, x = min(4, max(1, int(down))), int(distance)
    except (TypeError, ValueError):
        return "unk"
    return f"{d}{'s' if x <= 3 else 'm' if x <= 7 else 'l'}"


def field_zone(yardline: Any) -> str:
    try:
        yl = int(yardline)
    except (TypeError, ValueError):
        return "own"
    if yl <= 10:
        return "backed"
    if yl < 50:
        return "own"
    if yl < 80:
        return "opp"
    if yl < 90:
        return "rz"
    return "gl"


def dist_cell(yardline: Any, down: Any) -> str:
    """Coarse cell for the outcome-distribution baseline: field third x (early | late) down."""
    z = field_zone(yardline)
    z3 = "own" if z in ("backed", "own") else ("opp" if z == "opp" else "rz")
    try:
        late = int(down) >= 3
    except (TypeError, ValueError):
        late = False
    return f"{z3}|{'late' if late else 'early'}"


def late_state(ctx: Ctx) -> str:
    """protect (leading in Q4+), chase (trailing in Q4+) or normal. No clock needed (Aidan types none)."""
    d = ctx.score_diff
    if ctx.quarter is None or d is None or int(ctx.quarter) < 4:
        return "normal"
    if d > 0:
        return "protect"
    if d < 0:
        return "chase"
    return "normal"


def shell_from_coverage(cov: Any) -> str | None:
    c = str(cov or "").lower().replace(" ", "_")
    if not c:
        return None
    if any(k in c for k in ("cover_0", "cover_1", "cover_3", "c0", "c1", "c3", "man")):
        return "one_high"
    if any(k in c for k in ("cover_2", "cover_4", "cover_6", "c2", "c4", "c6", "tampa", "quarters")):
        return "two_high"
    return None
