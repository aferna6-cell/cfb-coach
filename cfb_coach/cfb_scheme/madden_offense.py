"""CFB 27 civil offense on the Madden civil_scheme_only coordinator.

Aidan (t526u): "make it exactly like the madden model". This module does not pick plays itself. It adapts the
CFB custom offense book to the Madden scheme coordinator's variant interface and then runs the SAME Madden
functions, in the same order, that ``cfb_coach.madden.scheme.coordinator.select`` runs:

  1. legal filter   Madden field-zone gate (``SchemeVariant.allowed_at`` rules): regular plays outside the
                    opponent 10, red-zone plays inside the 20, Redzone-Inside-10 plays anywhere.
  2. belief         ``beliefs.live_belief`` (earlier CFB games vs this opponent + this game's closed snaps)
  3. score          Madden ``Scored`` with the Madden terms: expert prior + coverage beater (``priors.bonuses``),
                    ``repeat_penalty``, RZ_MIX_BONUS, verified-outcome residual (RESIDUAL caps), sibling novelty
  4. pick           ``pick_mixed`` (run-pass family draw, near-best seeded draw, sibling mix, trailing-late rules)
  5. display        the Madden ``MaddenCall`` shape (headline / VARIATION / ADJUSTMENTS / WARNINGS / WHY / LABEL)

The one piece Madden has that the CFB book cannot have is the trained outcome model (route geometry +
existing-model offset). In its place the success logit starts at 0 for every variant plus the guide's own
situation tags (GUIDE_SITUATION_LOGIT, same tag rules as ``priors._sit_match``). No P(success) number is shown,
because none is modelled.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from typing import Any, Mapping, Sequence

from cfb_coach.madden.scheme import display as dp
from cfb_coach.cfb_scheme import book as bk
from cfb_coach.madden.scheme import beliefs as bl
from cfb_coach.madden.scheme import catalog as sc
from cfb_coach.madden.scheme import coordinator as mc
from cfb_coach.madden.scheme import evidence as ev
from cfb_coach.madden.scheme import learners as ln
from cfb_coach.madden.scheme import model as sm
from cfb_coach.madden.scheme import priors as pr

BOOK_ID = "cfb27_civil"
OPP_PREFIX = "cfb27civ_"
# Stand-in for the Madden model's situation head (no trained CFB model exists): logit per guide situation tag hit.
# Guide situation-tag head. Season review (t550u): 85% of calls went to tagged variants with no success edge
# (63.6% vs 62.1%), so the boost was trimmed moderately (was 0.5): replay of the 440 post-switch snaps
# moved tagged-call share 84.5% -> 70.5% (distinct variants 81 -> 118).
GUIDE_SITUATION_LOGIT = 0.4
# INT learning weight (t550u): an interception in the red zone at 7+ to go counts as this many failures.
INT_FAIL_WEIGHT = 2.0
INT_PENALTY_MIN_YARDLINE = 80      # red zone = inside the opponent 20 (yardline >= 80)
INT_PENALTY_MIN_DISTANCE = 7
# Protect-a-lead lean (Q4 / two-minute only): utility added to every designed run, times the lead strength.
PROTECT_RUN_UTIL = 0.06
ANY_INCL_INSIDE_10 = "any_incl_inside_10"
LABEL = "CIVIL_SCHEME_ONLY"


@dataclass(frozen=True)
class _Adj:
    index: int
    text: str

    @property
    def target(self) -> str:
        return "guide"

    @property
    def action(self) -> str:
        return self.text

    def line(self) -> str:
        return self.text


@dataclass(frozen=True)
class CfbVariant:
    """A CFB book variant with the attributes the Madden coordinator reads from ``SchemeVariant``."""
    variant_id: str
    variant_name: str
    formation: str
    base_play: str
    play_family: str            # Madden vocabulary: run | pass (CFB rpo counts as run, like Madden's RPO QB Draw)
    book_family: str            # pass | run | rpo, as written in the CFB book
    field_zone: str             # any | red_zone | any_incl_inside_10
    expert_situation_tags: tuple[str, ...]
    expert_coverage_tags: tuple[str, ...]
    role: str
    adjustments: tuple[_Adj, ...]
    adjustment_texts: tuple[str, ...]
    guide_tips: str | None
    tips_truncated: bool
    name_verified: bool
    owner_source: str
    notes: tuple[str, ...]
    source: bk.Variant = field(compare=False, hash=False, repr=False)

    @property
    def pair(self) -> tuple[str, str]:
        return (self.formation, self.base_play)

    @property
    def is_run(self) -> bool:
        return self.play_family == sc.RUN

    @property
    def coverage_tags_known(self) -> bool:
        return bool(self.expert_coverage_tags)

    def allowed_at(self, yardline: Any) -> bool:
        """Madden field-position gate (t338u) on the CFB guide's field tags."""
        band = sc.field_band(yardline)
        if self.field_zone == ANY_INCL_INSIDE_10:
            return True
        if self.field_zone == "any":
            return band != "inside_10"
        if self.field_zone == sc.RED_ZONE:
            return band in ("inside_10", "ten_to_twenty")
        return False


def _adapt(v: bk.Variant) -> CfbVariant:
    texts = tuple(v.adjustment_lines()) if v.adjustments else ()
    return CfbVariant(
        variant_id=v.variant_id, variant_name=v.variant_name or v.base_play, formation=v.formation,
        base_play=v.base_play, play_family=sc.PASS if v.play_family == "pass" else sc.RUN, book_family=v.play_family,
        field_zone=v.field_zone, expert_situation_tags=tuple(v.situation_tags),
        expert_coverage_tags=tuple(t for t in v.coverage_tags if t in pr.TAG_GROUPS),
        role="expert_core_go_to" if "Everything Beater" in v.badges else "",
        adjustments=tuple(_Adj(i, str(a.get("guide_text") or "")) for i, a in enumerate(v.adjustments)),
        adjustment_texts=texts, guide_tips=v.guide_tips, tips_truncated=v.tips_truncated,
        name_verified=v.name_verified, owner_source=v.owner_source, notes=tuple(v.notes), source=v,
    )


class CfbCatalog:
    """Duck-types the parts of ``SchemeCatalog`` the Madden coordinator helpers use."""
    book_id = BOOK_ID

    def __init__(self, books: bk.Books):
        self.variants = [_adapt(v) for v in books.callable_variants]
        self._by_id = {v.variant_id: v for v in self.variants}
        pairs: dict[tuple[str, str, str], int] = {}
        for v in self.variants:
            pairs[v.pair + (v.field_zone,)] = pairs.get(v.pair + (v.field_zone,), 0) + 1
        # Madden Scorer.has_siblings (t370u/t398u): pass variants sharing formation + play in the same field zone
        self.has_siblings = {v.variant_id: (not v.is_run and pairs[v.pair + (v.field_zone,)] > 1) for v in self.variants}

    def get(self, vid: str) -> CfbVariant | None:
        return self._by_id.get(vid)

    def version(self) -> str:
        return BOOK_ID


@lru_cache(maxsize=1)
def catalog() -> CfbCatalog:
    return CfbCatalog(bk.load())


def legal_set(cat: CfbCatalog, yardline: Any) -> list[CfbVariant]:
    return [v for v in cat.variants if v.allowed_at(yardline)]


def score(cat: CfbCatalog, variants: Sequence[CfbVariant], *, down: Any, distance: Any, yardline: Any,
          belief: bl.Belief, recent_calls: Sequence[str] = (), game_calls: Sequence[str] | None = None,
          variant_stats: Mapping[str, tuple[float, float]] | None = None) -> list[mc.Scored]:
    """Madden ``Scorer.score`` with the trained-model logit replaced by the guide situation head."""
    variant_stats = variant_stats or {}
    game_count: dict[str, int] = {}
    for rid in (game_calls if game_calls is not None else recent_calls):
        game_count[rid] = game_count.get(rid, 0) + 1
    band = sc.field_band(yardline)
    counts = {k: n for k, (_s, n) in variant_stats.items()}
    expert = pr.bonuses(variants, down=down, distance=distance, yardline=yardline, mix=belief.mix,
                        families=belief.families, info=belief.gate_confidence, verified_counts=counts)
    out: list[mc.Scored] = []
    for v in variants:
        sit = pr._sit_match(v.expert_situation_tags, down, distance, yardline)
        z_model = GUIDE_SITUATION_LOGIT * sit
        e = expert[v.variant_id]
        pen = mc.repeat_penalty(v.variant_id, recent_calls, game_count)
        rz_mix = mc.RZ_MIX_BONUS if (band == "ten_to_twenty" and v.field_zone == sc.RED_ZONE) else 0.0
        z_succ = z_model + e["bonus"] + e["beater"] - pen + rz_mix
        k, n = variant_stats.get(v.variant_id, (0.0, 0.0))
        resid = resid_raw = 0.0
        if n > 0:
            p0 = ln.sigmoid(z_succ)
            resid_raw = (k - n * p0) / (n + mc.RESIDUAL_K) / max(0.1, p0 * (1 - p0))
            resid = max(-mc.RESIDUAL_CAP, min(mc.RESIDUAL_POS_CAP, resid_raw))
        novelty = mc.NOVELTY_W * mc.NOVELTY_K / (mc.NOVELTY_K + n) if cat.has_siblings.get(v.variant_id) else 0.0
        z_succ += resid + novelty
        p_s = ln.sigmoid(z_succ)
        util = sm.UTILITY["success"] * p_s
        out.append(mc.Scored(v, p_s, float("nan"), float("nan"), float("nan"), float("nan"), None, util, {
            "guide_situation_logit": round(z_model, 4),
            "guide_situation_hits": [t for t in v.expert_situation_tags
                                     if pr._sit_match((t,), down, distance, yardline)],
            "expert_prior": round(e["bonus"], 4),
            "beater": round(e["beater"], 4), "beats": e["beats"], "gate_top": e["gate_top"],
            "tagged_beater_for_top": e["tagged_beater_for_top"], "coverage_tags_known": e["coverage_tags_known"],
            "repeat_penalty": round(pen, 4), "red_zone_mix_bonus": rz_mix, "verified_variant_outcomes": n,
            "variant_residual": round(resid, 4), "variant_residual_uncapped": round(resid_raw, 4),
            "novelty_bonus": round(novelty, 4)}))
    out.sort(key=lambda s: (-s.utility, s.variant.variant_id))
    return out


def explain(top: mc.Scored, belief: bl.Belief, runner_up: mc.Scored | None) -> str:
    """Madden ``explain`` wording, minus the trained-model terms the CFB book does not have."""
    p = top.parts
    bits = []
    if p["guide_situation_logit"]:
        hit = p.get("guide_situation_hits") or []
        bits.append(f"guide situation tags fit this down/distance ({', '.join(hit)}) {p['guide_situation_logit']:+.2f} logit")
    else:
        bits.append("no guide situation tag for this down/distance")
    if p["beater"] >= 0.05:
        g = p["gate_top"]
        tag = "tagged beater" if p["tagged_beater_for_top"] else "untagged (neutral share)"
        bits.append(f"belief leans {g[0]} (gate {g[1]:.2f}): {tag} {p['beater']:+.2f}")
    if p["repeat_penalty"]:
        bits.append(f"repeat penalty -{p['repeat_penalty']:.2f}")
    if p["verified_variant_outcomes"]:
        bits.append(f"{int(p['verified_variant_outcomes'])} verified outcomes of this variant ({p['variant_residual']:+.2f}, "
                    f"lift capped at +{mc.RESIDUAL_POS_CAP})")
    if p.get("novelty_bonus"):
        bits.append(f"underused-variant lift {p['novelty_bonus']:+.2f}")
    top_cov = ", ".join(f"{k} {v:.0%}" for k, v in sorted(belief.mix.items(), key=lambda kv: -kv[1])[:3]) or "no coverage history"
    bits.append(f"coverage belief: {top_cov}; pressure {belief.pressure:.0%}")
    if runner_up is not None:
        bits.append(f"next: {runner_up.variant.variant_name} ({runner_up.utility - top.utility:+.3f})")
    return "; ".join(bits)


def macro_name(v: CfbVariant) -> str | None:
    """The guide's visible macro title for this variant (the variant name), or None when unlabeled."""
    name = v.source.variant_name
    return None if not name or name.lower().startswith("unlabeled") else name


def display(v: CfbVariant) -> dict[str, Any]:
    return dp.offense_display(v.source.adjustments, macro_name(v))


def reads(v: CfbVariant) -> list[dict[str, str]]:
    return dp.reads_display(v.guide_tips, v.source.coverage_tags)


def reads_lines(v: CfbVariant) -> list[str]:
    rows = reads(v)
    return (["READS:"] + [f"  {r['order']}: {r['text']}" for r in rows]) if rows else []


def guide_reads_state(v: CfbVariant) -> dict[str, Any]:
    """READS panel payload: short ordered lines cut from the guide tip (empty -> panel hidden)."""
    rows = reads(v)
    return {"status": "guide" if rows else "guide_none", "label": "", "basis": "", "note": "",
            "reads": [{"order": r["order"], "name": r["order"], "text": r["text"]} for r in rows],
            "read_progression_in_guide": v.source.read_progression_in_guide}


def build_call(top: mc.Scored, ranked: Sequence[mc.Scored], belief: bl.Belief):
    """Madden ``build_call`` shape for a CFB book variant (same fields, same text layout)."""
    from cfb_coach.madden.playcaller import MaddenCall
    v: CfbVariant = top.variant
    adjs = list(v.adjustment_texts)
    warnings = ["variant NAME not verified in game (CFB 27 guide name)"]
    if v.owner_source == "aidan_typed_in_doc":
        warnings.append("Aidan's own addition (no guide card)")
    if not v.adjustments:
        warnings.append("the guide lists NO adjustments for this play: run it as drawn")
    if v.field_zone == sc.RED_ZONE:
        warnings.append("RED-ZONE play (guide tag Redzone 10 20): inside the opponent 20 only")
    elif v.field_zone == ANY_INCL_INSIDE_10:
        warnings.append("guide tag Redzone Inside 10: callable anywhere, including inside the opponent 10")
    if v.book_family == "rpo":
        warnings.append("RPO (counted in the run family for the run-pass mix)")
    elif v.is_run:
        warnings.append("run: no coverage tags (unknown, not negative)")
    elif not v.coverage_tags_known:
        warnings.append("no coverage tags for this play in the guide (unknown, not negative)")
    warnings += list(v.notes)
    why = explain(top, belief, next((s for s in ranked if s is not top), None))
    call = MaddenCall(side="offense", formation=v.formation, play=v.base_play,
                      adj_or_macro=mc.variation_text(v.variant_name, v.variant_id, adjs),
                      read_or_user="Read: guide tips below" if v.guide_tips else "Read: none in the guide",
                      rationale=f"CIVIL SCHEME ONLY — {why}")
    call.adjustment = {"id": f"{ev.ADJ_PREFIX}{v.variant_id}", "label": f"{v.variant_name} [{v.variant_id}]",
                       "buttons": "no button map — set by hand: " + ("; ".join(adjs) or "run as drawn"), "why": why}
    call.scheme_variant = {
        "status": "CALL", "variant_id": v.variant_id, "variant_name": v.variant_name, "formation": v.formation,
        "base_play": v.base_play, "book_play": None, "adjustment_lines": adjs, "field_zone": v.field_zone,
        "play_family": v.play_family, "book_family": v.book_family, "group": "cfb27_civil_book",
        "adjustments": [[a.target, a.action] for a in v.adjustments],
        "p_success": None, "uncertainty_logit_sd": None, "p_first_down": None, "p_explosive": None,
        "p_negative": None, "exp_yards": None, "utility": round(top.utility, 4),
        "warnings": warnings, "explanation": why, "shadow": False, "parts": top.parts,
        "ranking": [[s.variant.variant_id, round(s.utility, 4)] for s in ranked[:8]], "belief": belief.as_log(),
        "reads_lines": reads_lines(v), "display": display(v), "catalog_book": BOOK_ID, "book": "cfb27_civil_offense",
    }
    call.guide_reads = guide_reads_state(v)
    call.call_label = LABEL
    return call


def _cfb_opponent(oid: str) -> bool:
    return str(oid or "").startswith(OPP_PREFIX)


def belief_for(conn: Any, sit: Any, opponent_id: str) -> bl.Belief:
    """Madden ``_belief_for`` on CFB games only (Madden coverage history never leaks into a CFB belief)."""
    extras = sit.extras if isinstance(getattr(sit, "extras", None), dict) else {}
    look = sit.coverage_hint if getattr(sit, "coverage_source", "none") == "live" else None
    from cfb_coach.opponents import is_cpu_opponent
    opp_type = "cpu" if is_cpu_opponent(opponent_id) else "human"
    return bl.live_belief(conn, session_id=extras.get("session_id"), opponent_id=opponent_id,
                          opponent_type=opp_type, presnap_look=look, opponent_filter=_cfb_opponent,
                          typed_fallback=True)


def int_weight(kind: Any, distance: Any, yardline: Any) -> float:
    """Failure weight of one verified outcome: INT_FAIL_WEIGHT for a red-zone INT at 7+ to go, else 1."""
    if str(kind or "").lower() not in ("int", "interception"):
        return 1.0
    try:
        rz = int(yardline) >= INT_PENALTY_MIN_YARDLINE
        long_ = int(distance) >= INT_PENALTY_MIN_DISTANCE
    except (TypeError, ValueError):
        return 1.0
    return INT_FAIL_WEIGHT if (rz and long_) else 1.0


def variant_stats(conn: Any, cat: Any) -> dict[str, tuple[float, float]]:
    """Madden ''variant_stats'' (same evidence, same success rule) with the CFB red-zone INT weight.

    A red-zone interception at 7+ to go adds INT_FAIL_WEIGHT failures instead of one, so the residual learns
    it is worse than an incompletion there. Every other outcome counts exactly as in Madden."""
    from cfb_coach.madden.scheme.coordinator import dataset_mod
    from cfb_coach.outcome import parse_outcome
    out: dict[str, list[float]] = {}
    evs = [e for e in ev.variant_evidence(conn, cat) if e.usable and e.complete]
    for e in evs:
        r = conn.execute("SELECT down, distance, yards, result, yardline FROM snaps WHERE id = ?",
                         (e.snap_id,)).fetchone()
        kind = parse_outcome(str(r[3])).kind if r[3] else None
        y = r[2]
        lab = dataset_mod._success_from_yards(side="offense", down=r[0], distance=r[1],
                                              yards=int(y) if y not in (None, "") else None, kind=kind)
        if lab in ("true", "false"):
            s = out.setdefault(e.variant_id, [0.0, 0.0])
            s[0] += 1.0 if lab == "true" else 0.0
            s[1] += 1.0 if lab == "true" else int_weight(kind, r[1], r[4])
    return {k: (v[0], v[1]) for k, v in out.items()}


def protect_lead(sit: Any) -> dict[str, Any] | None:
    """Leading in Q4 / the two-minute drill (Aidan: more conservative when ahead late), else None.

    Uses the same score context as the label; with no typed clock, the quarter alone makes it late."""
    from cfb_coach.game_score import classify
    try:
        ctx = classify(sit)
    except Exception:  # noqa: BLE001 - a bad score field is "unknown", never a forced mode
        return None
    if ctx is None or not ctx.late or ctx.margin <= 0 or ctx.phase not in ("protect", "prevent"):
        return None
    return {"margin": ctx.margin, "quarter": ctx.quarter, "phase": ctx.phase, "strength": ctx.strength,
            "run_utility": round(PROTECT_RUN_UTIL * float(ctx.strength), 4)}


def _lean_runs(ranked: list, bump: float) -> list:
    import dataclasses
    out = [dataclasses.replace(s, utility=s.utility + bump, parts={**s.parts, "protect_lead_run": round(bump, 4)})
           if s.variant.is_run else s for s in ranked]
    out.sort(key=lambda s: (-s.utility, s.variant.variant_id))
    return out


def no_legal_call(explanation: str):
    return mc.no_legal_call(["cfb27 civil book"], explanation=explanation)


def select(sit: Any, opponent_id: str, db: Any, *, cat: CfbCatalog | None = None):
    """One CFB offensive call through the Madden coordinator steps. Returns (call, ranked)."""
    cat = cat or catalog()
    legal = legal_set(cat, getattr(sit, "yardline", None))
    if not legal:
        return no_legal_call("no CFB book variant is legal at this spot"), None
    extras = sit.extras if isinstance(getattr(sit, "extras", None), dict) else {}
    session_id = extras.get("session_id")
    conn = getattr(db, "conn", None)
    if conn is not None:
        belief = belief_for(conn, sit, opponent_id)
        game = mc.recent_calls(conn, session_id)
        stats = variant_stats(conn, cat)
    else:
        belief = bl.Belief({}, 0.0, {}, 0.0, 0.0, "none")
        game, stats = [], {}
    ranked = score(cat, legal, down=sit.down, distance=sit.distance, yardline=sit.yardline, belief=belief,
                   recent_calls=game[:mc.REPEAT_WINDOW], game_calls=game, variant_stats=stats)
    seed = f"{session_id}|{len(game)}|{sit.down}|{sit.distance}|{sit.yardline}"
    trail = mc.trailing_late(sit)
    protect = None if trail else protect_lead(sit)
    if protect and protect["run_utility"] > 0:
        ranked = _lean_runs(ranked, protect["run_utility"])
    top, mix = mc.pick_mixed(ranked, seed, down=sit.down, distance=sit.distance, yardline=sit.yardline,
                             recent_families=mc.families_of(game, cat), trail=trail)
    mix["trailing_late"] = mix.get("trailing_late") or ({**trail, "rule": "only one family legal"} if trail else None)
    if protect:
        mix["protect_lead"] = protect
    call = build_call(top, ranked, belief)
    call.scheme_variant["mix"] = mix
    extra = mc.mix_explanation(mix)
    if protect:
        lean = f"leading {protect['margin']} late (Q{protect['quarter'] or '?'}): run lean +{protect['run_utility']:.2f}"
        extra = f"{extra}; {lean}" if extra else lean
    if extra:
        call.scheme_variant["explanation"] = f"{call.scheme_variant['explanation']}; {extra}"
        call.rationale = f"{call.rationale}; {extra}"
    call.scheme_variant["yardline"] = sit.yardline
    call.scheme_variant["candidates"] = [v.variant_id for v in legal]
    return call, ranked


def revalidate_call(call: Any, yardline: Any) -> None:
    """Fail closed before display: the shown variant must be the CFB book's, legal at this spot."""
    sv = getattr(call, "scheme_variant", None) or {}
    if sv.get("status") != "CALL":
        return
    v = catalog().get(str(sv.get("variant_id")))
    if v is None or (v.formation, v.base_play) != (sv.get("formation"), sv.get("base_play")):
        raise ValueError(f"{sv.get('variant_id')} is not a callable CFB 27 civil book variant")
    if not v.allowed_at(yardline):
        raise ValueError(f"{v.variant_id} is not legal at yardline {yardline!r} (field zone {v.field_zone})")


def call_offense(sit: Any, opponent_id: str, db: Any):
    try:
        call, _ranked = select(sit, opponent_id, db)
        revalidate_call(call, getattr(sit, "yardline", None))
    except Exception as exc:  # noqa: BLE001 — fail closed with the reason, like Madden call_civil
        call = mc.no_legal_call([f"error: {exc.__class__.__name__}"], explanation=f"CFB civil coordinator error: {exc}")
    return call
