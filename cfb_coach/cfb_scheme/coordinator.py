"""Situational caller over the CFB 27 civil books (offense + 4-2-5 Zone Pressure defense).

Heuristics mirror the Madden civil coordinator (cfb_coach/madden/scheme/coordinator.py):
the same down x distance run prior, the same run/pass balance term over the last 6 calls, the
same trailing-late run cap, plus protect-the-lead = conservative. Every pick is a play that is in
the book; nothing outside the book can be returned.
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from cfb_coach.cfb_scheme.book import Books, DefenseCall, Variant

# --- Madden civil coordinator constants (same values, copied so the Madden module is untouched) ---
RUN_DIST_BUCKETS = ((2, "short"), (4, "short_med"), (7, "medium"), (10, "long"), (999, "very_long"))
RUN_PRIOR_LOGIT = {
    1: {"short": 0.6, "short_med": 0.4, "medium": 0.1, "long": -0.2, "very_long": -0.8},
    2: {"short": 0.6, "short_med": 0.3, "medium": -0.2, "long": -0.6, "very_long": -1.3},
    3: {"short": 0.3, "short_med": -0.4, "medium": -1.4, "long": -2.0, "very_long": -2.6},
}
RUN_PRIOR_LOGIT[4] = dict(RUN_PRIOR_LOGIT[3])
RUN_TEND_W = 0.6
RUN_TEND_WINDOW = 6
RUN_P_MIN, RUN_P_MAX = 0.03, 0.85
TRAIL_RUN_LOGIT = 2.5
TRAIL_RUN_P_MAX = 0.20
TRAIL_LONG = 7
RZ_MIX_BONUS = 0.35
# CFB-only lean: protect a 4th-quarter lead = conservative (more runs, no bomb shots, no zero blitz).
PROTECT_RUN_LOGIT = 1.2
TEMPERATURE = 0.6
DEFENSE_TEMPERATURE = 0.45
REPEAT_VARIANT_WINDOW = 3


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def dist_bucket(distance: int | None) -> str:
    d = 10 if distance is None else int(distance)
    for cap, name in RUN_DIST_BUCKETS:
        if d <= cap:
            return name
    return "very_long"


@dataclass
class Field:
    down: int
    distance: int
    to_goal: int | None
    inside_10: bool
    red_zone: bool
    own_10: bool
    two_minute: bool

    @classmethod
    def of(cls, sit: Any) -> "Field":
        down = int(getattr(sit, "down", None) or 1)
        dist = getattr(sit, "distance", None)
        dist = 10 if dist is None else int(dist)
        yl = getattr(sit, "yardline", None)
        to_goal = None if yl is None else max(1, 100 - int(yl))
        gl = bool(getattr(sit, "goal_line", False))
        rz = bool(getattr(sit, "red_zone", False))
        inside_10 = gl or (to_goal is not None and to_goal <= 10)
        red = inside_10 or rz or (to_goal is not None and to_goal <= 20)
        own_10 = yl is not None and int(yl) <= 10
        return cls(down, dist, to_goal, inside_10, red, own_10, bool(getattr(sit, "two_minute", False)))

    def situation_tags(self) -> set[str]:
        tags: set[str] = set()
        if self.down == 1 and self.distance >= 10:
            tags.add("1st And 10")
        if self.distance <= 3:
            tags.add("Short Yardage")
        elif self.distance <= 7:
            tags.add("Medium Yardage")
        else:
            tags.add("Long Yardage")
        if self.inside_10:
            tags.add("Redzone Inside 10")
        elif self.red_zone:
            tags.add("Redzone 10 20")
        if self.own_10:
            tags.add("Inside Own 10")
        return tags


def score_phase(sit: Any) -> tuple[str, float, bool]:
    """(phase, strength, late) from cfb_coach.game_score.classify; neutral when no score is set."""
    try:
        from cfb_coach.game_score import classify

        ctx = classify(sit)
    except Exception:  # noqa: BLE001
        ctx = None
    if ctx is None:
        return "neutral", 0.0, False
    return ctx.phase, float(ctx.strength), bool(ctx.late)


_COV_RE = (
    (re.compile(r"\bcover\s*0|\bc0\b|zero", re.I), "Cover 0"),
    (re.compile(r"\bcover\s*1|\bc1\b", re.I), "Cover 1"),
    (re.compile(r"\bcover\s*2|\bc2\b|tampa", re.I), "Cover 2"),
    (re.compile(r"\bcover\s*3|\bc3\b", re.I), "Cover 3"),
    (re.compile(r"\bcover\s*4|\bc4\b|quarters|palms", re.I), "Cover 4"),
    (re.compile(r"\bcover\s*6|\bc6\b", re.I), "Cover 6"),
    (re.compile(r"\bcover\s*9|\bc9\b", re.I), "Cover 9"),
    (re.compile(r"\bman\b", re.I), "Man Coverage"),
    (re.compile(r"blitz", re.I), "Blitz"),
)


def coverage_tag(hint: str | None) -> str | None:
    for rx, tag in _COV_RE:
        if hint and rx.search(hint):
            return tag
    return None


@dataclass
class Pick:
    item: Any
    score: float
    why: list[str] = field(default_factory=list)


def _sample(picks: list[Pick], rng: random.Random, temperature: float = TEMPERATURE) -> Pick:
    best = max(p.score for p in picks)
    weights = [math.exp((p.score - best) / temperature) for p in picks]
    return rng.choices(picks, weights=weights, k=1)[0]


# ------------------------------------------------------------------------------- offense

def run_probability(sit: Any, recent_families: Iterable[str]) -> tuple[float, list[str]]:
    f = Field.of(sit)
    why: list[str] = []
    logit = RUN_PRIOR_LOGIT.get(min(max(f.down, 1), 4), RUN_PRIOR_LOGIT[1])[dist_bucket(f.distance)]
    recent = [x for x in list(recent_families)[-RUN_TEND_WINDOW:] if x in ("run", "pass")]
    if recent:
        bal = (recent.count("pass") - recent.count("run")) / RUN_TEND_WINDOW
        logit += RUN_TEND_W * bal
    if f.inside_10:
        logit += RZ_MIX_BONUS
    phase, strength, late = score_phase(sit)
    cap = RUN_P_MAX
    if phase == "trail" and late:
        logit -= TRAIL_RUN_LOGIT * strength
        cap = TRAIL_RUN_P_MAX
        why.append(f"trailing late (strength {strength:.2f}) → fewer runs")
        if f.distance >= TRAIL_LONG:
            cap = RUN_P_MIN
            why.append(f"trailing late and {f.distance} to go → pass")
    elif phase in ("protect", "prevent") and late:
        logit += PROTECT_RUN_LOGIT * strength
        why.append(f"protecting a late lead (strength {strength:.2f}) → conservative, more runs")
    elif f.two_minute:
        logit -= 1.5
        why.append("two-minute → pass lean")
    p = min(cap, max(RUN_P_MIN, _sigmoid(logit)))
    return p, why


def _variant_score(v: Variant, f: Field, cov: str | None, phase: str, late: bool,
                   recent_ids: list[str], recent_plays: list[tuple[str, str]]) -> Pick:
    s, why = 0.0, []
    tags = set(v.situation_tags)
    want = f.situation_tags()
    hit = sorted(tags & want)
    if hit:
        s += 0.6 * len(hit)
        why.append("guide tags " + ", ".join(hit))
    elif tags:
        s -= 0.3
    if cov and cov in v.coverage_tags:
        s += 0.8
        why.append(f"guide lists it vs {cov}")
    if "Everything Beater" in v.badges:
        s += 0.3
    bomb = "Bomb Plays" in tags
    if bomb and ((phase == "trail" and late) or f.distance >= 10):
        s += 0.8
        why.append("bomb play when we need chunk yards")
    if bomb and phase in ("protect", "prevent") and late:
        s -= 2.0
    if f.red_zone and not f.inside_10 and v.field_zone in ("red_zone", "any_incl_inside_10"):
        s += 0.3
    if v.variant_id in recent_ids[-REPEAT_VARIANT_WINDOW:]:
        s -= 1.5
        why.append("ran recently (variety)")
    elif (v.formation, v.base_play) in recent_plays[-REPEAT_VARIANT_WINDOW:]:
        s -= 0.7
    return Pick(v, s, why)


def pick_offense(books: Books, sit: Any, *, recent_ids: list[str], recent_families: list[str],
                 recent_plays: list[tuple[str, str]], rng: random.Random) -> tuple[Variant, dict[str, Any]]:
    f = Field.of(sit)
    phase, strength, late = score_phase(sit)
    p_run, why = run_probability(sit, recent_families)
    want_run = rng.random() < p_run
    pool_fams = ("run", "rpo") if want_run else ("pass",)
    pool = [v for v in books.callable_variants if v.play_family in pool_fams]
    gate = "any"
    if f.inside_10:
        rz = [v for v in pool if v.field_zone == "any_incl_inside_10" or v.play_family != "pass"]
        if rz:
            pool, gate = rz, "inside the 10: guide-tagged Redzone Inside 10 passes or runs only"
    if not pool:
        pool = list(books.callable_variants)
    cov = coverage_tag(getattr(sit, "coverage_hint", None))
    picks = [_variant_score(v, f, cov, phase, late, recent_ids, recent_plays) for v in pool]
    chosen = _sample(picks, rng)
    info = {
        "p_run": round(p_run, 3), "family_draw": "run/rpo" if want_run else "pass",
        "why": why + chosen.why, "gate": gate, "phase": phase, "late": late,
        "pool_size": len(pool), "coverage_seen": cov,
    }
    return chosen.item, info


# ------------------------------------------------------------------------------- defense

_LOOKS = (
    ("doubles flex y off close", re.compile(r"doubles\s*flex\s*y\s*off\s*close", re.I)),
    ("bunch", re.compile(r"\bbunch\b|\bcluster\b", re.I)),
    ("trips", re.compile(r"\btrips\b|\btrio\b|3x1", re.I)),
    ("2x2", re.compile(r"2x2|\bdoubles\b|\bace\b|\bspread\b|\bsplit\b", re.I)),
    ("empty", re.compile(r"\bempty\b|5\s*wr|quads", re.I)),
    ("stacks", re.compile(r"\bstack", re.I)),
)
_QB_RUN = re.compile(r"qb\s*(run|rpo|power|zone|keep|scramble|runner)|read\s*option|zone\s*read|option", re.I)
_RPO = re.compile(r"\brpo\b", re.I)


def opp_look(sit: Any) -> str | None:
    raw = " ".join(str(x) for x in (getattr(sit, "raw", "") or "", (getattr(sit, "extras", None) or {}).get("opp_look") or ""))
    for name, rx in _LOOKS:
        if rx.search(raw):
            return name
    return None


def _look_matches(card_look: str, look: str | None) -> bool:
    cl = card_look.lower()
    if "all formations" in cl:
        return True
    if not look:
        return False
    return look in cl or (look == "2x2" and "2x2" in cl)


def defense_adjustment_lines(call: DefenseCall, look: str | None, books: Books) -> list[str]:
    """Every adjustment the coach shows for one defensive call (never empty)."""
    lines: list[str] = []
    if call.group == "3_high":
        if call.call_id == "h3_run_d":
            base = books.defense_by_id("h3_base_c1_3dbl_cloud")
            n = 0
            for a in call.adjustments:
                txt = a["guide_text"]
                if txt.startswith("Note:") and "6-1" in txt:
                    continue
                n += 1
                lines.append(f"{n}) {txt}")
            lines.append("BOOK NOTE: the card's 6-1 check is not in 4-2-5 Zone Pressure — stay in 3 High Run D")
            lines.append(f"BASE COVERAGE ({base.play}, macro {', '.join(base.macros)}):")
            lines += [f"   {i}) {a['guide_text']}" for i, a in enumerate(base.adjustments, 1)]
            return lines
        lines = [f"{i}) {a['guide_text']}" for i, a in enumerate(call.adjustments, 1)]
        return lines or ["(card lists no adjustments)"]
    # match coverage in 4-2-5 Even
    matched = [c for c in call.adjustments_by_look if _look_matches(c["look"], look)]
    cards = matched or list(call.adjustments_by_look)
    for c in cards:
        tag = "CFB guide" if matched else "CFB guide card (captured look only)"
        lines.append(f"{tag} {c['look']}:")
        lines += [f"   {i}) {a['guide_text']}" for i, a in enumerate(c["adjustments"], 1)]
    if look and not matched:
        fb = [x for x in call.madden_fallback_by_look if x.get("look") == look or (look == "empty" and x.get("look") == "5wr_tight")]
        for x in fb:
            checks = "; ".join(x.get("checks") or [])
            lines.append(f"MADDEN GUIDE FALLBACK vs {x['look']} (not in the CFB PDF, unverified in CFB 27): "
                         f"user {x.get('user') or '—'}; checks {checks or '—'}")
        if not fb:
            lines.append(f"no CFB card captured vs {look} — card above is for a different look")
    for chk in call.optional_checks:
        lines.append(f"OPTIONAL CHECK: {chk}")
    return lines or ["(card lists no adjustments)"]


def opponent_run_prior(sit: Any) -> float:
    f = Field.of(sit)
    return _sigmoid(RUN_PRIOR_LOGIT.get(min(max(f.down, 1), 4), RUN_PRIOR_LOGIT[1])[dist_bucket(f.distance)])


def pick_defense(books: Books, sit: Any, *, profile: dict[str, Any] | None, recent_ids: list[str],
                 rng: random.Random) -> tuple[DefenseCall, dict[str, Any]]:
    f = Field.of(sit)
    phase, strength, late = score_phase(sit)
    look = opp_look(sit)
    raw = getattr(sit, "raw", "") or ""
    prof = profile or {}
    p_run = opponent_run_prior(sit)
    why: list[str] = []
    n = int(prof.get("n_bucket") or 0)
    if n >= 3 and prof.get("run_rate_bucket") is not None:
        w = n / (n + 6.0)
        p_run = (1 - w) * p_run + w * float(prof["run_rate_bucket"])
        why.append(f"opponent ran {prof['run_rate_bucket']:.0%} in this down/distance (n={n})")
    picks: list[Pick] = []
    for c in books.defense:
        s, cw = 0.0, []
        cid = c.call_id
        if cid == "h3_upd_qb_rpo_d":
            s = 3.0 if _QB_RUN.search(raw) else -3.0
            if s > 0:
                cw.append("QB-run / QB RPO look")
        elif cid == "h3_upd_rpo_d":
            s = 2.5 if (_RPO.search(raw) and not _QB_RUN.search(raw)) else -3.0
            if s > 0:
                cw.append("RPO look")
        elif cid == "h3_run_d":
            s = 5.0 * (p_run - 0.45)
            if f.distance <= 2 and f.down >= 3:
                s += 1.0
            if f.inside_10 and f.distance <= 3:
                s += 0.8
            if s > 0:
                cw.append(f"run expected (p_run {p_run:.2f})")
        else:
            s = 1.5 * (0.55 - p_run)
            if c.is_blitz:
                s -= 0.8
                if f.down in (2, 3) and 4 <= f.distance <= 7:
                    s += 0.8
                    cw.append("2nd/3rd and medium pressure down")
                if phase == "trail" and late:
                    s += 0.6
                    cw.append("trailing late → aggressive")
                if phase in ("protect", "prevent") and late:
                    s -= 2.0
                if cid == "h3_adv_blitz2_lb_blitz0" and f.distance >= 8:
                    s -= 1.0
            if c.group == "3_high" and not c.is_blitz and f.down <= 2:
                s += 0.5
                cw.append("early down → 3 High base")
            if c.group == "match_4_2_5_even":
                if look and any(look in x["look"].lower() for x in c.adjustments_by_look):
                    s += 1.0
                    cw.append(f"CFB guide card vs {look}")
                elif any("all formations" in x["look"].lower() for x in c.adjustments_by_look):
                    s += 0.3
                if f.down >= 3 and f.distance >= 7:
                    s += 0.6
                    cw.append("3rd/4th and long → match coverage")
            if phase in ("protect", "prevent") and late and c.play in ("3 Double Sky", "Cover 4 Quarters", "Cover 9"):
                s += 0.8
                cw.append("protecting late lead → keep it over the top")
        if cid in recent_ids[-2:]:
            s -= 1.0
        picks.append(Pick(c, s, cw))
    chosen = _sample(picks, rng, DEFENSE_TEMPERATURE)
    info = {"p_run": round(p_run, 3), "look": look, "phase": phase, "late": late,
            "why": why + chosen.why}
    if f.inside_10:
        info["why"].append("no red-zone card in the defense guide — base/match rules")
    return chosen.item, info
