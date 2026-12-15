"""Situation -> setup picker for CFB27-DEF2-NWT (rules only).

Inputs: down, distance, field position, score, quarter (+ the two-minute flag). Optional pre-snap observations typed on the
situation line (formation look, slot corner side, HB side ...) only REFINE the pick. The opponent's play and formation are
never required, and sit.coverage_hint / sit.concept_hint are ignored. Deterministic: ties break by least-used then catalog order,
and the previous setup is never repeated back to back when another candidate exists (lesson from the P1 constant pick).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# ---- optional observations (typed on the situation line; all optional) -------------------------------------------------
_OBS = [
    ("two_by_two", r"\b2\s*x\s*2\b|\bdoubles?\b"),
    ("three_by_one", r"\b3\s*x\s*1\b|\btrips\b"),
    ("four_strong", r"\b4\s*x\s*1\b|\b4\s*strong\b"),
    ("empty", r"\bempty\b|\b5\s*-?\s*wide\b|\b5\s*wr\b|\b5\s*x\s*0\b"),
    ("bunch", r"\bbunch\b|\bcluster\b|\bcompressed\b"),
    ("rpo", r"\brpo\b"),
    ("qb_run", r"\bqb\s*(?:draw|run|keep)\b|\bread\s*option\b|\boption\b"),
    ("heavy", r"\bi\s*-?\s*form\b|\bheavy\b|\bjumbo\b|\bgoal\s*line\s*set\b"),
    ("shotgun", r"\bgun\b|\bshotgun\b"),
    ("under_center", r"\bunder\s*center\b|\buc\b"),
    ("run", r"\brun\b"),
    ("hb_left", r"\b(?:hb|rb)\s*(?:left|l)\b"),
    ("hb_right", r"\b(?:hb|rb)\s*(?:right|r)\b"),
    ("slot_left", r"\b(?:slot|slcb)\s*(?:corner\s*)?(?:left|l)\b"),
    ("slot_right", r"\b(?:slot|slcb)\s*(?:corner\s*)?(?:right|r)\b"),
    ("strength_left", r"\b(?:str|strength|strong)\s*(?:side\s*)?(?:left|l)\b"),
    ("strength_right", r"\b(?:str|strength|strong)\s*(?:side\s*)?(?:right|r)\b"),
    ("blitz_left", r"\bblitz(?:ing)?\s*(?:lb\s*)?(?:from\s*)?(?:left|l)\b"),
    ("blitz_right", r"\bblitz(?:ing)?\s*(?:lb\s*)?(?:from\s*)?(?:right|r)\b"),
    ("rollout", r"\broll\s*out\b|\brollout\b"),
]
_OBS_RE = [(k, re.compile(p, re.I)) for k, p in _OBS]


def parse_observations(raw: str | None) -> frozenset[str]:
    text = str(raw or "")
    return frozenset(k for k, rx in _OBS_RE if rx.search(text))


@dataclass
class Ctx:
    down: int | None = None
    distance: int | None = None
    yd: int | None = None            # yards from OUR goal line (the offense's distance to score); None = unknown
    quarter: int | None = None
    margin: int | None = None        # our score minus theirs; None = unknown
    two_minute: bool = False
    goal_line: bool = False
    red_flag: bool = False


def build_ctx(sit: Any) -> Ctx:
    extras = getattr(sit, "extras", None) or {}
    q = extras.get("quarter")
    try:
        q = int(q) if q not in (None, "") else None
    except (TypeError, ValueError):
        q = None
    us, them = getattr(sit, "score_us", None), getattr(sit, "score_them", None)
    margin = int(us) - int(them) if us is not None and them is not None else None
    return Ctx(down=getattr(sit, "down", None), distance=getattr(sit, "distance", None), yd=getattr(sit, "yardline", None),
               quarter=q, margin=margin, two_minute=bool(getattr(sit, "two_minute", False)),
               goal_line=bool(getattr(sit, "goal_line", False)), red_flag=bool(getattr(sit, "red_zone", False)))


@dataclass
class State:
    """Per-game memory for the rotation guard (in memory; a restart just resets the rotation)."""
    last_setup: str | None = None
    counts: dict[str, int] = field(default_factory=dict)
    variant_counts: dict[str, int] = field(default_factory=dict)
    snaps: int = 0


@dataclass
class Pick:
    setup_id: str
    rule_id: str
    reason: str
    candidates: list[str]
    play: str | None = None          # concrete play when the setup lists two (Saw Blitz 0 / Hot Blitz 3)


# ---- the rules -----------------------------------------------------------------------------------------------------------
EARLY = ["nw.c4palms_base", "t34.base_blitz", "nw.c3cloud_base", "t34.base_cov1", "t34.c3cloud", "nw.base_blitz", "t34.adv_cov"]
PASS_DOWN = ["nw.c4palms_base", "t34.adv_blitz1", "nw.base_blitz", "t34.adv_blitz2", "t34.c3cloud", "t34.base_blitz"]
PROTECT = ["t34.base_cov1", "nw.c2match", "nw.c3cloud_base", "t34.adv_cov", "t34.c3cloud"]
CHASE = ["t34.base_blitz", "nw.base_blitz", "t34.adv_blitz1", "t34.adv_blitz2", "nw.c4palms_base"]
SHORT = ["t34.base_blitz", "nw.heavy_run", "t34.adv_blitz2"]


def _short(c: Ctx) -> bool:
    return c.distance is not None and c.distance <= 2 and (c.down or 1) >= 2


def _pass_down(c: Ctx) -> bool:
    d, n = c.down, c.distance
    return d is not None and n is not None and ((d in (3, 4) and n >= 6) or (d == 2 and n >= 8))


def _late(c: Ctx) -> bool:
    return c.two_minute or (c.quarter is not None and c.quarter >= 4)


def candidates(c: Ctx, obs: frozenset[str]) -> tuple[str, str, list[str]]:
    """(rule_id, reason, candidate setup ids in preference order). Priority: red zone, pre-snap looks, down/distance, score."""
    # yd is yards from OUR goal (the parser's red_zone/goal_line flags use the offense's orientation, so they only count
    # when no yardline was typed: a bare "rz" / "goal" on the defensive sit line)
    inside10 = (c.yd <= 10) if c.yd is not None else c.goal_line
    if inside10:
        return "RZ_INSIDE_10", "inside the 10", ["t34.rz10", "nw.redzone"]
    if (c.yd <= 20) if c.yd is not None else c.red_flag:
        return "RZ_11_20", "11-20 yard line: base coverage 1", ["t34.base_cov1"]
    if "empty" in obs:
        return "LOOK_EMPTY", "5 wide look", ["nw.five_wide"]
    if "bunch" in obs:
        return "LOOK_BUNCH", "bunch / compressed look", ["nw.c2match"]
    if "rpo" in obs:
        return "LOOK_RPO", "RPO look", ["t34.rpo1"]
    if obs & {"heavy", "qb_run"}:
        return "LOOK_HEAVY_RUN", "heavy set / QB run look", ["nw.heavy_run"]
    if "under_center" in obs and ("run" in obs or _short(c)):
        return "LOOK_UC_RUN", "under center run look", ["t34.uc_run"]
    if "shotgun" in obs and "run" in obs:
        return "LOOK_GUN_RUN", "shotgun run look", ["nw.gun_run", "t34.gun_run"]
    if _short(c):
        return "SHORT_YARDAGE", "short yardage", SHORT
    if _late(c) and c.margin is not None and c.margin >= 1:
        return "LATE_LEAD", "leading late: more conservative coverage", PROTECT
    if _late(c) and c.margin is not None and c.margin <= -1 and _pass_down(c):
        return "LATE_TRAIL_PASS_DOWN", "trailing late on a passing down: pressure", CHASE
    if _pass_down(c):
        return "PASS_DOWN", "passing down: stunts and pressure", PASS_DOWN
    return "EARLY_DOWN", "base down: blitz first, then coverage", EARLY


def pick_setup(c: Ctx, obs: frozenset[str], st: State, catalog_setups: dict[str, dict[str, Any]]) -> Pick:
    rule_id, reason, cands = candidates(c, obs)
    cands = [x for x in cands if x in catalog_setups]
    pool = [x for x in cands if x != st.last_setup] or cands       # repetition guard (never back to back when avoidable)
    order = {sid: i for i, sid in enumerate(cands)}
    chosen = min(pool, key=lambda sid: (st.counts.get(sid, 0), order[sid]))
    play = None
    variants = [p.strip() for p in str(catalog_setups[chosen]["play"]).split(" / ")]
    if len(variants) > 1:
        play = min(variants, key=lambda v: (st.variant_counts.get(v, 0), variants.index(v)))
    return Pick(chosen, rule_id, reason, cands, play)


def commit(st: State, p: Pick) -> None:
    st.last_setup = p.setup_id
    st.counts[p.setup_id] = st.counts.get(p.setup_id, 0) + 1
    if p.play:
        st.variant_counts[p.play] = st.variant_counts.get(p.play, 0) + 1
    st.snaps += 1
