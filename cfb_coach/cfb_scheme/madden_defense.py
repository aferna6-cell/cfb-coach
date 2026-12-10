"""CFB 27 civil defense (4-2-5 Zone Pressure) on the Madden ``--ravens-defense`` coordinator.

Same Madden path as a Lions/Bucs/Giants human game with ``--ravens-defense``: the untrained prior-only
coordinator model (``ravens_defense.coordinator.prior_only_model``), the opponent concept belief
(``opponent.belief`` from this opponent's earlier CFB games + this game's closed snaps), expected defensive
loss per candidate (``outcome.OutcomeModel.score``), the scheme-book mixer (MIX_BAND / MIX_TEMPERATURE, never
the same candidate twice in a row), the PLAY / USER / MACRO / ADJUSTMENTS card (``card_lines``) and the
compact live-UI block (``presnap.variation_block``). Only the book is different: candidates are the 17 calls of
the CFB 4-2-5 Zone Pressure book, and the ADJUSTMENTS are that book's guide text (by look when the look is typed).

Book rules used as the legal filter (from the guide cards, like Madden's field-zone / package filter):
  * "RPO D" is the call vs an RPO look and is legal only when an RPO look is typed;
  * "QB RPO D" is the call vs a QB-run / QB-RPO look and is legal only when that look is typed;
  * when one of those looks is typed, its card is the only legal call.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Sequence

from cfb_coach.cfb_scheme import book as bk
from cfb_coach.madden.ravens_defense import catalog as rc
from cfb_coach.madden.ravens_defense import coordinator as rcoord
from cfb_coach.madden.ravens_defense import outcome as oc

LABEL = rcoord.LABEL
OPP_PREFIX = "cfb27civ_"
PACKAGE_3HIGH = "cfb_425_3_high"
PACKAGE_EVEN = "cfb_425_even_match"
ADJ_SOURCE = "4-2-5 Zone Pressure guide (Civil.GG, verbatim; not verified in CFB 27)"
RPO_D, QB_RPO_D, RUN_D = "h3_upd_rpo_d", "h3_upd_qb_rpo_d", "h3_run_d"

# Coverage structure for the sourced coverage-vs-concept prior (football_priors ``dk:`` keys). Blitzes have no
# descriptor (same as Madden's 6-1 blitzes, which map to dk:cover_0 = no information).
_DK = {
    "3 Double Cloud": "dk:cover_3_cloud", "3 Double Sky": "dk:cover_3_sky", "Cover 3 Match": "dk:cover_3_match",
    "Cover 4 Quarters": "dk:cover_4_quarters", "Cover 4 Palms": "dk:cover_4_palms", "Cover 6": "dk:cover_6",
    "Cover 9": "dk:cover_9_show_2", "Cover 2 Match": "dk:cover_2_match", "Tampa 2": "dk:tampa_2",
}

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


def special_look(sit: Any) -> str | None:
    raw = " ".join(str(x) for x in (getattr(sit, "raw", "") or "", (getattr(sit, "extras", None) or {}).get("opp_look") or ""))
    if _QB_RUN.search(raw):
        return QB_RPO_D
    if _RPO.search(raw):
        return RPO_D
    return None


def _structure(c: bk.DefenseCall) -> dict[str, Any]:
    from cfb_coach.madden.model import football_priors as fp
    key = _DK.get("3 Double Cloud" if c.call_id == RUN_D else c.play)
    desc = (fp.descriptor(key) if key else None) or {"shell": "unk", "type": "unk", "variants": set(), "press": "standard"}
    return {"shell": desc["shell"], "type": desc["type"], "variants": set(desc["variants"]), "press": desc["press"],
            "dk_key": key, "zone_it": False}


def _macro_id(c: bk.DefenseCall) -> str | None:
    return " / ".join(c.macros) if c.macros else None


def _label(c: bk.DefenseCall) -> str:
    if c.call_id == RUN_D:
        return "3 High Run D"
    if c.call_id == RPO_D:
        return "vs RPO"
    if c.call_id == QB_RPO_D:
        return "vs QB-run RPO"
    return " / ".join(c.macros) or c.situation or c.play


@lru_cache(maxsize=1)
def catalog() -> rc.RavensCatalog:
    books = bk.load()
    raw_calls, cands, macros = [], [], {}
    for c in books.defense:
        mid = _macro_id(c)
        if mid:
            macros[mid] = {"display_name": mid}
        raw = {"call_id": c.call_id, "formation": c.formation, "play": c.play, "situation_tab": _label(c),
               "suggested_user": c.user, "source": c.source}
        raw_calls.append(raw)
        cands.append(rc.Candidate(
            candidate_id=c.call_id, call_id=c.call_id, formation=c.formation,
            base_play="3 Double Cloud" if c.call_id == RUN_D else c.play,
            package=PACKAGE_3HIGH if c.group == "3_high" else PACKAGE_EVEN,
            required_macro=mid, optional_macro=None, is_blitz=c.is_blitz, structure=_structure(c), raw=raw))
    data = {"catalog_id": "cfb27_civil_425_zone_pressure", "stock_calls": raw_calls, "macro_catalog": macros,
            "user_assignment_rules": []}
    sha = hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()
    cat = rc.RavensCatalog(raw=data, sha256=sha, candidates=tuple(cands),
                           approved_call_ids=tuple(c.call_id for c in books.defense),
                           allowed_formations=bk.EXPECTED_DEFENSE_FORMATIONS, stock_team="CFB27", uses_prior_only=True)
    for cand in cands:
        oc.EXTRA_CANDIDATES[cand.candidate_id] = cand
    return cat


def legal_set(cat: rc.RavensCatalog, sit: Any) -> list[rc.Candidate]:
    special = special_look(sit)
    if special:
        return [c for c in cat.candidates if c.call_id == special]
    return [c for c in cat.candidates if c.call_id not in (RPO_D, QB_RPO_D)]


def _look_matches(card_look: str, look: str | None) -> bool:
    cl = card_look.lower()
    if "all formations" in cl:
        return True
    return bool(look) and look in cl


def _own_steps(c: bk.DefenseCall) -> list[str]:
    """The card's steps minus what the main line / MACRO line already say (t531u: macro name only)."""
    out = []
    for a in c.adjustments:
        txt = str(a.get("guide_text") or "")
        if c.macros and a.get("macro_marked"):
            continue                                   # inside the macro: the MACRO line covers it
        if re.fullmatch(rf"call {re.escape(c.play)}", txt.strip(), re.I):
            continue                                   # "Call Cover 3 Match" repeats the big blue call
        if c.macros and txt.startswith("Note:") and "Macro" in txt:
            continue                                   # "we have a Left and a Right macro": MACRO line shows both
        out.append(txt)
    return out


def adjustment_lines(c: bk.DefenseCall, look: str | None, books: bk.Books) -> list[str]:
    """Every adjustment the coach shows for one defensive call, from the book (never empty)."""
    lines: list[str] = []
    if c.group == "3_high":
        if c.call_id == RUN_D:
            base = books.defense_by_id("h3_base_c1_3dbl_cloud")
            lines = [t for t in _own_steps(c) if not (t.startswith("Note:") and "6-1" in t)]
            lines.append(f"Base: {base.play} + Macro: {' / '.join(base.macros)}")
            lines += _own_steps(base)
            return lines
        own = _own_steps(c)
        return own or ([f"Select Macro: {_macro_id(c)}"] if c.macros else ["(card lists no adjustments)"])
    matched = [x for x in c.adjustments_by_look if _look_matches(x["look"], look)]
    for x in matched or list(c.adjustments_by_look):
        tag = x["look"] if str(x["look"]).lower().startswith("vs") else f"vs {x['look']}"
        lines += [f"{tag}: {a['guide_text']}" for a in x["adjustments"]]
    if look and not matched:
        fb = [x for x in c.madden_fallback_by_look if x.get("look") == look or (look == "empty" and x.get("look") == "5wr_tight")]
        for x in fb:
            checks = "; ".join(x.get("checks") or [])
            lines.append(f"vs {x['look']} (Madden guide): user {x.get('user') or '—'}"
                         + (f"; {checks}" if checks else ""))
        if not fb:
            lines.append(f"no card vs {look}")
    for chk in c.optional_checks:
        lines.append(f"Optional: {chk.split(' (')[0]}")
    return lines or ["(card lists no adjustments)"]


def _validate(top: rc.Candidate):
    from cfb_coach.madden.ravens_defense.legality import Verdict
    ok = top.call_id in {c.call_id for c in catalog().candidates}
    return Verdict(top.candidate_id, ok, () if ok else ("not a 4-2-5 Zone Pressure book call",))


def _history(model: Any, conn: Any, session: str):
    hist = model.history
    if conn is None:
        return hist
    try:
        from cfb_coach.madden.ravens_defense import data
        later = [r for r in data.read_snaps(conn) if r.opponent.startswith(OPP_PREFIX) and r.session != session]
        return hist.extend(later)
    except Exception:  # noqa: BLE001 — history is best effort, like Madden _history_for
        return hist


def _same_game(conn: Any, session: str) -> list[Any]:
    if conn is None or not session:
        return []
    from cfb_coach.madden.ravens_defense import data
    try:
        return data.read_snaps(conn, session_filter=session)
    except Exception:  # noqa: BLE001
        return []


def last_session_candidate(conn: Any, session: str | None) -> str | None:
    if conn is None or not session:
        return None
    try:
        row = conn.execute("SELECT call_id FROM cfb27_civil_calls WHERE session_id=? AND side='defense' "
                           "ORDER BY id DESC LIMIT 1", (session,)).fetchone()
        return str(row[0]) if row and row[0] else None
    except Exception:  # noqa: BLE001
        return None


# ---- CFB-only leans on top of the shared prior-only loss (t550u season review). Madden is untouched: the wrapper
# lives here and only CFB civil calls build it. Every lean is a loss shift, never a ban: a call can still be drawn
# when the rest of its loss earns it, and the card (PLAY / MACRO / ADJUSTMENTS) is built exactly as before.

# Counter lean: loss += COUNTER_W * sum_k (b_k - b0_k) * lift(call, k). b0 = the belief with no tags at all, so an
# untagged game scores exactly as before; tagged plays move the loss toward calls that allow that concept least.
COUNTER_W = 3.0
# Run D's guide card is the run fit; the shared lift table gives the 3-high family 0 vs run, so Run D gets this
# extra (negative = better for the defense) term vs run in the counter lean only.
RUN_D_RUN_LIFT = -0.06
# Short-yardage / goal-line / 4th-down lean (season review: 0 of 4 logged 4th-down stops; Cover 9 3 TDs in 6).
SITUATIONAL_FAVOR = 0.03
SITUATIONAL_FAVORED = ("h3_run_d", "cfb_match_cover3", "h3_upd_cover3_match", "cfb_match_cover2",
                       "cfb_match_quarters")
COVER9 = "cfb_match_cover9_show2"
COVER9_SITUATIONAL_COST = 0.05
GOAL_LINE_YARDS = 5            # defense yardline = yards to OUR goal ("my 3" = 3)
# Protect-a-lead lean (Q4 / two-minute only): soft shell, fewer pressures, times the lead strength.
LEAD_FAVOR = 0.02
LEAD_FAVORED = ("cfb_match_quarters", "cfb_match_palms", "cfb_match_cover6", "h3_base_c3_cover4_quarters")
LEAD_BLITZ_COST = 0.02
BLITZES = ("h3_base_blitz1_hot3", "h3_adv_blitz2_lb_blitz0")


def situational_spot(sit: Any) -> str | None:
    """'4th down' | '3rd and short' | 'goal line' | None."""
    down, dist, yl = getattr(sit, "down", None), getattr(sit, "distance", None), getattr(sit, "yardline", None)
    try:
        if yl is not None and int(yl) <= GOAL_LINE_YARDS:
            return "goal line"
    except (TypeError, ValueError):
        pass
    if yl is None and getattr(sit, "goal_line", False):
        return "goal line"
    if down == 4:
        return "4th down"
    try:
        if down == 3 and dist is not None and int(dist) <= 2:
            return "3rd and short"
    except (TypeError, ValueError):
        pass
    return None


def lead_lean(sit: Any) -> dict[str, Any] | None:
    """Leading in Q4 / two-minute (Aidan: more conservative when ahead late; no typed clock needed)."""
    from cfb_coach.game_score import classify
    try:
        ctx = classify(sit)
    except Exception:  # noqa: BLE001
        return None
    if ctx is None or not ctx.late or ctx.margin <= 0 or ctx.phase not in ("protect", "prevent"):
        return None
    return {"phase": ctx.phase, "margin": ctx.margin, "quarter": ctx.quarter, "strength": ctx.strength}


def lean_terms(candidate_id: str, belief: Sequence[float], base_belief: Sequence[float] | None,
               spot: str | None, lead: dict[str, Any] | None, *, long_fourth: bool = False) -> dict[str, float]:
    """Loss shifts for one candidate (negative = favored). 4th and long gets no run-fit lean for Run D."""
    from cfb_coach.madden.ravens_defense.opponent import CLASSES
    terms: dict[str, float] = {}
    if base_belief is not None:
        tot = 0.0
        for k, c in enumerate(CLASSES):
            lift = oc.structural_lift(candidate_id, c)[0]
            if candidate_id == RUN_D and c == "run":
                lift += RUN_D_RUN_LIFT
            tot += (float(belief[k]) - float(base_belief[k])) * lift
        if abs(tot) > 1e-9:
            terms["counter"] = COUNTER_W * tot
    if spot:
        if candidate_id in SITUATIONAL_FAVORED and not (candidate_id == RUN_D and long_fourth):
            terms["situational"] = -SITUATIONAL_FAVOR
        elif candidate_id == COVER9:
            terms["situational"] = COVER9_SITUATIONAL_COST
    if lead:
        st = float(lead.get("strength") or 0.0)
        if candidate_id in LEAD_FAVORED:
            terms["protect_lead"] = -LEAD_FAVOR * st
        elif candidate_id in BLITZES:
            terms["protect_lead"] = LEAD_BLITZ_COST * st
    return terms


class _LeanOutcome:
    """Shared OutcomeModel with the CFB leans added to defensive_loss (everything else passes through)."""

    def __init__(self, inner: Any, base_belief: Sequence[float] | None, spot: str | None,
                 lead: dict[str, Any] | None, long_fourth: bool):
        self._inner, self._b0, self._spot, self._lead, self._long4 = inner, base_belief, spot, lead, long_fourth

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def score(self, cand: Any, belief: Sequence[float], ctx: Sequence[str]) -> dict[str, Any]:
        out = dict(self._inner.score(cand, belief, ctx))
        terms = lean_terms(cand.candidate_id, belief, self._b0, self._spot, self._lead, long_fourth=self._long4)
        if terms:
            out["prior_loss"] = out["defensive_loss"]
            out["defensive_loss"] = round(out["defensive_loss"] + sum(terms.values()), 5)
            out["cfb_lean"] = {k: round(v, 4) for k, v in terms.items()}
        return out


class _LeanModel:
    def __init__(self, inner: Any, outcome: _LeanOutcome):
        self._inner, self.outcome = inner, outcome

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def lean_model(model: Any, sit: Any, snap: Any) -> tuple[Any, dict[str, Any]]:
    """Wrap the prior-only model with the CFB leans; returns (model, lean info for the trace)."""
    from cfb_coach.madden.ravens_defense import opponent as op
    try:
        base = op.belief(model.opponent, model.belief_method, model.history, [], snap)
    except Exception:  # noqa: BLE001 - no baseline -> no counter lean (unchanged behavior)
        base = None
    spot = situational_spot(sit)
    lead = lead_lean(sit)
    dist = getattr(sit, "distance", None)
    long4 = bool(spot == "4th down" and isinstance(dist, int) and dist > 3)
    info = {"situation": spot, "protect_lead": lead, "counter_baseline": None if base is None else
            [round(x, 4) for x in base]}
    return _LeanModel(model, _LeanOutcome(model.outcome, base, spot, lead, long4)), info


def call_defense(sit: Any, opponent_id: str, db: Any):
    """Build the live MaddenCall for one CFB defensive snap (Madden ``call_ravens`` flow and card)."""
    from cfb_coach.madden.playcaller import MaddenCall
    from cfb_coach.madden.ravens_defense import confirmations as cf
    from cfb_coach.madden.ravens_defense import users as us
    extras = getattr(sit, "extras", None) or {}
    conn = getattr(db, "conn", None)
    session = str(extras.get("session_id") or "")
    books = bk.load()
    look = opp_look(sit)
    try:
        cat = catalog()
        legal = legal_set(cat, sit)
        snap = rcoord.SnapCtx(session, opponent_id, 10 ** 9, getattr(sit, "down", None), getattr(sit, "distance", None),
                              getattr(sit, "yardline", None),
                              extras.get("offense_shape") or us.parse_offense_shape(getattr(sit, "raw", "")))
        model, lean = lean_model(rcoord.prior_only_model(cat), sit, snap)
        mix = {"seed": f"{session}|{extras.get('snap_seq')}|{getattr(sit, 'raw', '')}",
               "avoid": last_session_candidate(conn, session)}
        decision = rcoord.decide(model, legal=legal, snap=snap, same_game=_same_game(conn, session),
                                 history=_history(model, conn, session), conf=cf.load(None), cat=cat,
                                 installed=None, scheme_book=True, mix=mix, validate=_validate)
        if decision.get("status") == "CALL":
            c = books.defense_by_id(decision["candidate"]["call_id"])
            lines = adjustment_lines(c, look, books)
            payload = {"lines": lines, "source": ADJ_SOURCE, "kind": "cfb_guide", "shown": True, "flagged": False,
                       "call_id": c.call_id, "package": decision["candidate"]["package"], "look": look}
            decision.update(presnap=payload, adjustment_lines=list(lines), adjustment_source=ADJ_SOURCE,
                            adjustments_shown=True)
        decision["legal_candidates"] = len(legal)
        decision["cfb_lean"] = lean
        decision["artifact"] = "in-memory prior-only (no trained artifact)"
        decision["model_sha256"] = None
        decision["book"] = "cfb27_civil_defense"
        decision["look"] = look
    except Exception as exc:  # noqa: BLE001 — fail closed: no call rather than an illegal one
        decision = {"status": "NO_LEGAL_RAVENS_CALL", "error": f"{type(exc).__name__}: {exc}"}
    decision["scheme_book"] = True
    lines = rcoord.card_lines(decision)
    if decision.get("status") == "CALL":
        c = decision["candidate"]
        call = MaddenCall("defense", c["formation"], c["base_play"], decision.get("macro_display") or "No macro",
                          lines[1], f"{LABEL} ({decision['outcome_model_status']})")
        call.macro = decision.get("macro_display")
    else:
        call = MaddenCall("defense", "—", "NO_LEGAL_RAVENS_CALL", "none", "USER: UNVERIFIED", LABEL)
    call.ravens_defense = {**decision, "card": lines}
    call.call_label = LABEL
    return call
