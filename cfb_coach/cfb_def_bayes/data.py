"""Read-only loader for CFB 27 civil DEFENSIVE snaps + the defensive session reconciliation (v2).

No fabrication:
- an executed defensive call is named only when snaps.executed_status == 'identified' (or an explicit Phase-1
  telemetry mark exists); a bare recommendation is never treated as executed;
- the call id of a snap comes from (1) the bracketed id in our_call, (2) the logged cfb27_civil_calls row of the
  same session/situation, (3) a unique (formation, play, macro) match in the 4-2-5 book — else None (ambiguous);
- opponent concept / run-pass class only from what Aidan typed (concept_seen / the sit-line tail); an incompletion,
  interception or sack is recorded separately as 'pass implied by the result' (never written into the concept);
- yards: raw when numeric; incomplete/stop = 0; TD with no yards = yards to our goal (defensive yardline), flagged
  derived; INT/fumble yards unknown (None).
Unknown opponent plays and unknown executions stay eligible for marginal (call-independent) outcome learning.

Defensive yardline convention (cfb_scheme.madden_defense): yardline = yards the OFFENSE needs to score
("my 3" = 3, "opp 21" = 79).
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

from cfb_coach.cfb_bayes import outcomes as oc

MERGE_GAP_MIN = 30
RESUME_GAP_S = 120
OPP_PREFIX = "cfb27civ_"
CIVIL_DYNASTIES = ("civil", "utah", "custom")
CALL_LINK_WINDOW = timedelta(minutes=15)
ET_FALLBACK = timezone(timedelta(hours=-5))

# Coverage / pressure family of every approved call (structure from the book cards; used only for pooling).
FAMILY = {
    "h3_base_c1_3dbl_cloud": "single_high_c3", "h3_base_c2_3dbl_sky": "single_high_c3",
    "h3_upd_3dbl_cloud_base": "single_high_c3", "h3_upd_cover3_match": "single_high_c3",
    "h3_run_d": "single_high_c3", "h3_upd_rpo_d": "single_high_c3", "h3_upd_qb_rpo_d": "single_high_c3",
    "cfb_match_cover3": "single_high_c3", "cfb_match_cover9_show2": "single_high_c3",
    "h3_base_c3_cover4_quarters": "quarters", "cfb_match_quarters": "quarters", "cfb_match_palms": "quarters",
    "cfb_match_cover6": "quarters",
    "cfb_match_cover2": "two_deep", "h3_base_c4_tampa2": "two_deep",
    "h3_base_blitz1_hot3": "pressure", "h3_adv_blitz2_lb_blitz0": "pressure",
}
FAMILIES = ("single_high_c3", "quarters", "two_deep", "pressure")
FORMATIONS = ("4-2-5 3 High", "4-2-5 Even")


def connect_ro(path: str) -> sqlite3.Connection:
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    return c


def _ts(s: Any) -> datetime | None:
    try:
        t = datetime.fromisoformat(str(s))
    except (TypeError, ValueError):
        return None
    return t


def _et():
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo("America/New_York")
    except Exception:  # noqa: BLE001
        return ET_FALLBACK


def to_local_naive(t: datetime | None) -> datetime | None:
    """snaps.ts is UTC-aware; cfb27_civil_calls.ts is naive local (ET) time. Compare in naive ET."""
    if t is None:
        return None
    if t.tzinfo is None:
        return t
    return t.astimezone(_et()).replace(tzinfo=None)


# ------------------------------------------------------------------ session reconciliation (v2)
@dataclass
class Boundary:
    prev: str
    nxt: str
    decision: str            # merge | split
    reasons: list[str]
    v1_decision: str         # what the frozen offensive rule (cfb_bayes.data.reconcile_games) does


def _qs(rows: list[dict[str, Any]]) -> tuple[int | None, int | None]:
    qs = [int(r["quarter"]) for r in rows if r.get("quarter") is not None]
    return (qs[0], qs[-1]) if qs else (None, None)


def _scores(rows: list[dict[str, Any]]) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    sc = [(int(r["score_for"]), int(r["score_against"])) for r in rows
          if r.get("score_for") is not None and r.get("score_against") is not None]
    return (sc[0], sc[-1]) if sc else (None, None)


def reconcile_v2(sessions: dict[str, dict[str, Any]], snaps: Iterable[dict[str, Any]]
                 ) -> tuple[dict[str, str], list[Boundary]]:
    """Group sessions into games. Two consecutive sessions vs the same opponent are one game only when
    (a) the time rule of the frozen offensive loader would merge them (restart <= 120 s, or <= 30 min with the
        score carried over) AND
    (b) there is NO game-boundary evidence: no quarter regression (later session's first logged quarter earlier than
        the earlier session's last), no score regression (either side's first known score lower than the earlier
        session's last known score), and the earlier session did not end in Q4/OT with the later one opening in Q1.
    Evidence (b) always wins over (a); missing quarters/scores are 'no evidence' (never imputed)."""
    by: dict[str, list[dict[str, Any]]] = {}
    for r in snaps:
        by.setdefault(r["session_id"], []).append(r)
    for v in by.values():
        v.sort(key=lambda r: (r.get("snap_seq") or 0))
    order = sorted(sessions, key=lambda s: str(sessions[s]["started_ts"]))
    game_of: dict[str, str] = {}
    out: list[Boundary] = []
    prev = None
    for s in order:
        g = s
        if prev is not None and sessions[prev]["opponent_id"] == sessions[s]["opponent_id"]:
            end = _ts(sessions[prev].get("ended_ts") or sessions[prev].get("heartbeat_ts"))
            start = _ts(sessions[s]["started_ts"])
            ps, ns = by.get(prev, []), by.get(s, [])
            tot = lambda r: (r.get("score_for") or 0) + (r.get("score_against") or 0)  # noqa: E731
            carried = bool(ps and ns and tot(ns[0]) > 0 and tot(ns[0]) >= tot(ps[-1]))
            quick = bool(end and start and timedelta(0) <= start - end <= timedelta(seconds=RESUME_GAP_S))
            slow = bool(end and start and start - end <= timedelta(minutes=MERGE_GAP_MIN) and carried)
            v1 = "merge" if (quick or slow) else "split"
            reasons: list[str] = []
            (_, pq_last), (nq_first, _) = _qs(ps), _qs(ns)
            (_, ps_last), (ns_first, _) = _scores(ps), _scores(ns)
            if pq_last is not None and nq_first is not None and nq_first < pq_last:
                reasons.append(f"quarter regression Q{pq_last} -> Q{nq_first}")
            if pq_last is not None and pq_last >= 4 and nq_first == 1:
                if not any("quarter regression" in x for x in reasons):
                    reasons.append(f"earlier session ended in Q{pq_last}; later opens in Q1")
            if ps_last and ns_first and (ns_first[0] < ps_last[0] or ns_first[1] < ps_last[1]):
                reasons.append(f"score regression {ps_last[0]}-{ps_last[1]} -> {ns_first[0]}-{ns_first[1]}")
            if v1 == "merge" and not reasons:
                why = ["restart within %ds" % RESUME_GAP_S] if quick else ["score carried within %d min" % MERGE_GAP_MIN]
                if pq_last is not None and nq_first is not None:
                    why.append(f"quarter continuous Q{pq_last} -> Q{nq_first}")
                out.append(Boundary(prev, s, "merge", why, v1))
                g = game_of[prev]
            elif v1 == "merge":
                out.append(Boundary(prev, s, "split", reasons, v1))
            else:
                out.append(Boundary(prev, s, "split", ["no time/score continuity (frozen rule would also split)"], v1))
        game_of[s] = g
        prev = s
    return game_of, out


# ------------------------------------------------------------------ outcome coding (offense's result, defense's view)
def code_outcome(result: Any, yards: Any, down: Any, distance: Any, yardline: Any) -> dict[str, Any]:
    k = oc.kind_of(result)
    y = yards
    if y is None and k == "gain":
        try:
            y = int(str(result).strip())
        except ValueError:
            y = None
    derived = False
    if y is None:
        if k in ("incomplete", "stop"):
            y = 0
        elif k == "td" and yardline is not None:
            y, derived = int(yardline), True
    success = oc.success_of(k, y, down, distance)
    known = k in ("gain", "incomplete", "stop", "td", "int", "fumble", "sack")
    first = None
    if known:
        first = int(k == "td" or (k == "gain" and y is not None and distance is not None and int(y) >= int(distance)))
    return {
        "kind": k, "yards": y, "yards_derived": derived, "success": success, "first_down": first,
        "touchdown": int(k == "td") if known else None, "turnover": int(k in ("int", "fumble")) if known else None,
        "sack": int(k == "sack") if known else None,
        "explosive20": (int(y >= 20) if y is not None else (0 if k in ("int", "fumble") else None)),
        "explosive15": (int(y >= 15) if y is not None else (0 if k in ("int", "fumble") else None)),
        "loss_play": (int(y < 0) if y is not None else None),
        "bucket": oc.bucket_of(k, y),
    }


# ------------------------------------------------------------------ call mapping
_BRACKET = re.compile(r"\[([a-z0-9_]+)\]\s*$")


def book_index():
    from cfb_coach.cfb_scheme import book as bk
    books = bk.load()
    calls = {c.call_id: c for c in books.defense}
    return books, calls


def _norm(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def match_book(calls: dict[str, Any], formation: Any, play: Any, macro: Any) -> list[str]:
    """Book call ids that fit (formation, play, macro). 3 High Run D runs as 3 Double Cloud + the Run D macro."""
    f, p, m = _norm(formation), _norm(play), _norm(macro)
    m = "" if m in ("none", "no macro", "") else m
    hits = []
    for cid, c in calls.items():
        cp = "3 double cloud" if cid == "h3_run_d" else _norm(c.play)
        if _norm(c.formation) != f or cp != p:
            continue
        cm = _norm(" / ".join(c.macros))
        if cm == m:
            hits.append(cid)
    return hits


def concept_class(raw: Any) -> str | None:
    if not raw:
        return None
    try:
        from cfb_coach.madden.ravens_defense.concepts import classify
        return classify(str(raw))
    except Exception:  # noqa: BLE001
        return None


def _sit_tail(raw: Any) -> str:
    t = re.sub(r"^\s*(rz\s*)?\d\s*&\s*(\d+|goal|g)\s*", "", str(raw or ""), flags=re.I)
    t = re.sub(r"\b(my|opp|own)\s*\d+", "", t, flags=re.I)
    t = re.sub(r"\b(q[1-5]|score\s*\d+\s*-\s*\d+)\b", "", t, flags=re.I)
    return t.strip()


@dataclass
class DefDataset:
    obs: list[dict[str, Any]]
    sessions: dict[str, dict[str, Any]]
    games: list[dict[str, Any]]
    session_game: dict[str, str]
    boundaries: list[Boundary] = field(default_factory=list)
    excluded: list[dict[str, Any]] = field(default_factory=list)
    calls_rows: int = 0


def is_civil(s: dict[str, Any]) -> bool:
    return str(s.get("dynasty") or "").lower() in CIVIL_DYNASTIES or str(s.get("opponent_id") or "").startswith(OPP_PREFIX)


def _calls_by_session(con: sqlite3.Connection) -> dict[str, list[dict[str, Any]]]:
    try:
        rows = [dict(r) for r in con.execute("SELECT * FROM cfb27_civil_calls WHERE side='defense' ORDER BY id")]
    except sqlite3.Error:
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(str(r.get("session_id")), []).append(r)
    return out


def _marks(con: sqlite3.Connection) -> dict[int, dict[str, Any]]:
    """Explicit Phase-1 defensive execution marks (cfb27_def_shadow_decisions); {} on DBs without the table."""
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(cfb27_def_shadow_decisions)")}
    except sqlite3.Error:
        return {}
    if "snap_id" not in cols:
        return {}
    out = {}
    for r in con.execute("SELECT snap_id, execution_source, executed_call_id, override_flag, opp_formation, "
                         "opp_concept FROM cfb27_def_shadow_decisions WHERE snap_id IS NOT NULL ORDER BY id"):
        out[int(r["snap_id"])] = dict(r)
    return out


def link_call(snap: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The logged live defensive call this snap closed: same session and situation, logged at or before the snap."""
    t = to_local_naive(_ts(snap.get("ts")))
    best = None
    for r in rows:
        rt = _ts(r.get("ts"))
        if t is None or rt is None:
            continue
        if not (timedelta(seconds=-5) <= t - rt <= CALL_LINK_WINDOW):
            continue
        if (r.get("down"), r.get("distance"), r.get("yardline")) != (snap.get("down"), snap.get("distance"), snap.get("yardline")):
            continue
        if _norm(r.get("formation")) != _norm(snap.get("formation")) or _norm(r.get("play")) != _norm(snap.get("play")):
            continue
        best = r                                    # rows are in id order -> the latest qualifying call wins
    return best


def load(path: str) -> DefDataset:
    import json
    con = connect_ro(path)
    sessions = {r["session_id"]: dict(r) for r in con.execute("SELECT * FROM game_sessions")}
    sessions = {k: v for k, v in sessions.items() if is_civil(v)}
    snaps = [dict(r) for r in con.execute("SELECT * FROM snaps WHERE session_id IS NOT NULL ORDER BY session_id, snap_seq")]
    snaps = [r for r in snaps if r["session_id"] in sessions]
    calls = _calls_by_session(con)
    ncalls = sum(len(v) for v in calls.values())
    marks = _marks(con)
    con.close()
    _, book = book_index()
    game_of, bounds = reconcile_v2(sessions, snaps)
    gstart: dict[str, str] = {}
    for s, g in game_of.items():
        st = str(sessions[s]["started_ts"])
        gstart[g] = min(gstart.get(g, st), st)
    gorder = sorted(gstart, key=lambda g: gstart[g])
    gidx = {g: i for i, g in enumerate(gorder)}
    obs, excluded = [], []
    for r in snaps:
        if r["side"] != "defense":
            continue
        link = link_call(r, calls.get(r["session_id"], []))
        m = _BRACKET.search(str(r.get("our_call") or ""))
        rec_src = None
        if m and m.group(1) in book:
            rec, rec_src = m.group(1), "our_call_bracket"
        elif link and link.get("call_id") in book:
            rec, rec_src = link["call_id"], "calls_log"
        else:
            hits = match_book(book, r.get("formation"), r.get("play"), r.get("macro"))
            rec, rec_src = (hits[0], "unique_book_match") if len(hits) == 1 else (None, f"ambiguous({len(hits)})")
        mk = marks.get(r["id"]) or {}
        ex_status = str(r.get("executed_status") or "unknown")
        executed, ex_src, override = None, "none", None
        if mk.get("execution_source") in ("per_snap_confirm", "per_snap_override", "standing_attestation"):
            ex_src = mk["execution_source"]
            executed = mk.get("executed_call_id") if mk.get("executed_call_id") in book else None
            override = int(mk.get("override_flag") or 0)
        elif ex_status == "identified":
            same = (_norm(r.get("executed_formation")), _norm(r.get("executed_play")), _norm(r.get("executed_macro"))) == \
                   (_norm(r.get("formation")), _norm(r.get("play")), _norm(r.get("macro")))
            if same:
                executed, override = rec, 0
            else:
                hits = match_book(book, r.get("executed_formation"), r.get("executed_play"), r.get("executed_macro"))
                executed, override = (hits[0] if len(hits) == 1 else None), 1
            ex_src = "snap_verified (standing defensive attestation or per-snap confirm; not distinguishable)"
        trace = {}
        if link and link.get("trace_json"):
            try:
                trace = json.loads(link["trace_json"]) or {}
            except ValueError:
                trace = {}
        d5 = {x.get("candidate_id"): x.get("predicted_offense_success") for x in (trace.get("ranked") or [])}
        out = code_outcome(r.get("result"), r.get("yards"), r.get("down"), r.get("distance"), r.get("yardline"))
        tail = _sit_tail(r.get("situation_raw"))
        concept_raw = r.get("concept_seen") or r.get("concept_typed") or (mk.get("opp_concept") if mk else None)
        cclass = concept_class(concept_raw)
        rp = None if cclass is None else ("run" if cclass == "run" else "rpo" if cclass == "rpo" else "pass")
        pass_implied = int(out["kind"] in ("incomplete", "int", "sack"))
        sf, sa = r.get("score_for"), r.get("score_against")
        o = {
            "snap_id": r["id"], "session_id": r["session_id"], "game_id": game_of[r["session_id"]],
            "game_idx": gidx[game_of[r["session_id"]]], "ts": r["ts"], "snap_seq": r["snap_seq"],
            "opponent_id": r["opponent_id"], "env": "cpu" if r["opponent_id"] == "cpu" else "human",
            "down": r.get("down"), "distance": r.get("distance"), "yardline": r.get("yardline"),
            "quarter": r.get("quarter"), "score_us": sf, "score_them": sa,
            "score_diff": (int(sf) - int(sa)) if (sf is not None and sa is not None) else None,
            "situation_raw": r.get("situation_raw"), "sit_tail": tail or None,
            "rec_call_id": rec, "rec_source": rec_src, "rec_formation": r.get("formation"), "rec_play": r.get("play"),
            "rec_macro": r.get("macro"), "executed_status": ex_status, "executed_call_id": executed,
            "execution_source": ex_src, "override": override,
            "call_id": executed,                        # modelling key: executed call only (never the recommendation)
            "formation": (book[executed].formation if executed else None),
            "family": FAMILY.get(executed) if executed else None,
            "calls_log_linked": bool(link), "d5_logged": d5.get(executed or rec) if d5 else None,
            "d5_ranked": d5 or None, "d5_in_band": ((trace.get("mixed") or {}).get("in_band")) if trace else None,
            "opp_formation": mk.get("opp_formation") if mk else None, "opp_look": trace.get("look") if trace else None,
            "concept_raw": concept_raw, "concept_class": cclass, "run_pass_typed": rp, "pass_implied_by_result": pass_implied,
            **out,
        }
        reasons = []
        if o["success"] is None:
            reasons.append("success not computable from the logged result")
        if o["down"] is None or o["distance"] is None or o["yardline"] is None:
            reasons.append("down/distance/yardline missing")
        o["eligible_marginal"] = not reasons
        o["eligible_call"] = (not reasons) and executed is not None
        if not o["eligible_call"]:
            excluded.append({"snap_id": r["id"], "scope": "call-level" if not reasons else "all models",
                             "reasons": reasons or ["executed call not evidenced (executed_status=%s)" % ex_status]})
        obs.append(o)
    games = []
    for g in gorder:
        ss = sorted([s for s in game_of if game_of[s] == g], key=lambda s: str(sessions[s]["started_ts"]))
        games.append({"game_id": g, "sessions": ss, "opponent_id": sessions[g]["opponent_id"], "start": gstart[g],
                      "env": "cpu" if sessions[g]["opponent_id"] == "cpu" else "human",
                      "result": sessions[ss[-1]].get("result_wl"), "score": sessions[ss[-1]].get("score"),
                      "def_snaps": sum(1 for o in obs if o["game_id"] == g)})
    return DefDataset(obs, sessions, games, game_of, bounds, excluded, ncalls)


def modelable(obs: list[dict[str, Any]], *, call_level: bool = False) -> list[dict[str, Any]]:
    return [o for o in obs if (o["eligible_call"] if call_level else o["eligible_marginal"])]
