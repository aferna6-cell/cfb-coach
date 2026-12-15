"""Outcome coding for one offensive snap: kind, bucket, success, provisional expected points.

Buckets (ordered): turnover, sack, negative, zero (incomplete / no gain / stop), short (1-4), medium (5-9),
long (10-19), explosive (20+, not a TD), td. The success rule is the live coach's (learning.SUCCESS_NEED):
40% / 60% / 100% / 100% of the distance on downs 1-4; a TD is a success, a turnover / sack / incompletion is not.

Expected points are PROVISIONAL: a smooth public-shape EP surface that is not calibrated to CFB 27. It is used for
relative comparisons only and is always reported next to success rate.
"""
from __future__ import annotations

import re
from typing import Any

BUCKETS = ("turnover", "sack", "negative", "zero", "short", "medium", "long", "explosive", "td")
NB = len(BUCKETS)
IDX = {b: i for i, b in enumerate(BUCKETS)}
SUCCESS_NEED = {1: 0.4, 2: 0.6, 3: 1.0, 4: 1.0}
# Representative yards per bucket until data replaces them (engine.fit learns the means).
DEFAULT_BUCKET_YARDS = {"sack": -7.0, "negative": -3.0, "zero": 0.0, "short": 2.5, "medium": 7.0,
                        "long": 13.5, "explosive": 30.0}


def kind_of(result: Any) -> str:
    r = str(result or "").strip().lower()
    if r in ("td", "touchdown"):
        return "td"
    if r in ("int", "interception"):
        return "int"
    if r == "fumble":
        return "fumble"
    if r == "sack":
        return "sack"
    if r in ("incomplete", "inc"):
        return "incomplete"
    if r == "stop":
        return "stop"
    if re.fullmatch(r"[+-]?\d+", r):
        return "gain"
    return "other"


def bucket_of(kind: str, yards: Any) -> str | None:
    """Bucket for a coded outcome, or None when the snap does not say enough (never guessed)."""
    if kind == "td":
        return "td"
    if kind in ("int", "fumble"):
        return "turnover"
    if kind == "sack":
        return "sack"
    if kind in ("incomplete", "stop"):
        return "zero"
    if kind != "gain" or yards is None:
        return None
    y = int(yards)
    if y < 0:
        return "negative"
    if y == 0:
        return "zero"
    if y <= 4:
        return "short"
    if y <= 9:
        return "medium"
    if y <= 19:
        return "long"
    return "explosive"


def success_of(kind: str, yards: Any, down: Any, distance: Any) -> int | None:
    if kind == "td":
        return 1
    if kind in ("int", "fumble", "sack", "incomplete", "stop"):
        return 0
    if kind != "gain" or yards is None or down is None or distance is None:
        return None
    return int(int(yards) >= SUCCESS_NEED.get(min(4, max(1, int(down))), 1.0) * int(distance))


# ------------------------------------------------------------------ provisional EP (NOT calibrated to CFB 27)
_EPK = ((1, -0.6), (10, -0.2), (25, 0.7), (50, 2.1), (75, 3.7), (90, 4.7), (99, 6.0))
TD_VALUE = 6.4      # 7 points minus ~0.6 EP the opponent gets from the ensuing kickoff
SAFETY_VALUE = -2.0


def _base(yl: int) -> float:
    yl = max(1, min(99, int(yl)))
    for (x0, y0), (x1, y1) in zip(_EPK, _EPK[1:]):
        if x0 <= yl <= x1:
            return y0 + (y1 - y0) * (yl - x0) / (x1 - x0)
    return 0.0


def ep(down: Any, dist: Any, yl: Any) -> float | None:
    if down is None or dist is None or yl is None:
        return None
    d = min(4, max(1, int(down)))
    dist = max(1, int(dist))
    adj = {1: -0.03 * max(0, dist - 10), 2: -0.25 - 0.045 * dist, 3: -0.75 - 0.07 * dist, 4: -1.3 - 0.08 * dist}[d]
    return _base(int(yl)) + max(adj, -3.0)


def epa_after(down: Any, dist: Any, yl: Any, kind: str, yards: Any) -> float | None:
    """Provisional EPA of one snap; None when the post-play state is unknowable."""
    e0 = ep(down, dist, yl)
    if e0 is None:
        return None
    if kind == "td":
        return TD_VALUE - e0
    if kind in ("int", "fumble"):
        return -ep(1, 10, 100 - int(yl)) - e0          # spot unknown: change of possession at the LOS
    if yards is None:
        if kind in ("incomplete", "stop"):
            yards = 0
        else:
            return None
    nyl = int(yl) + int(yards)
    if nyl >= 100:
        return TD_VALUE - e0
    if nyl <= 0:
        return SAFETY_VALUE - e0
    if int(yards) >= int(dist):
        return ep(1, 10, nyl) - e0
    if int(down) >= 4:
        return -ep(1, 10, 100 - nyl) - e0
    return ep(int(down) + 1, int(dist) - int(yards), nyl) - e0


def bucket_epa(down: int, dist: int, yl: int, bucket: str, yards_by_bucket: dict[str, float]) -> float:
    """Provisional EPA of landing in `bucket` from this spot (bucket-mean yards, capped at the goal line)."""
    if bucket == "td":
        return TD_VALUE - ep(down, dist, yl)
    if bucket == "turnover":
        return epa_after(down, dist, yl, "int", None)
    y = yards_by_bucket.get(bucket, DEFAULT_BUCKET_YARDS.get(bucket, 0.0))
    y = min(y, 99 - int(yl))     # a non-TD bucket stops short of the goal line
    return epa_after(down, dist, yl, "gain", int(round(y)))
