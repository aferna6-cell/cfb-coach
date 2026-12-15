"""CFB27-DEF-P1-EVAL v1.1 (clarification): snap-level defensive telemetry linkage + unlinked-decision audit.

v1.0 (docs/cfb27_def_phase1_eval_protocol.md, cfb_def_bayes/protocol.py, telemetry.link_rate) is unchanged and its
results stand. v1.1 makes the SNAP the unit of the Gate 1 / §5 link-rate criterion:

  snap link rate = eligible logged defensive snaps with a unique, complete, valid pre-snap forecast
                   / all eligible logged defensive snaps

  eligible snap   a defensive snap (snaps.side = 'defense') of a session in which the defensive sidecar ran (>= 1
                  logged decision), with down 1-4, distance, yardline and a logged result
  unique          exactly one valid decision linked to the snap AND no other valid, unlinked decision with the same
                  down/distance/yardline issued between the previous logged snap and this snap (two candidate
                  forecasts for one snap = ambiguous, not unique)
  complete        live_call_id and D0, D1, D2, D3, D4, D5 forecasts plus the D4 95% bounds all present, finite, in (0, 1)
  valid           mode 'shadow', error NULL, protocol_id = the frozen v1.0 id, D4 lo <= p <= hi
  pre-snap        decision ts strictly before the snap ts

The decision-level rate (linked decisions / decisions) is retained as a secondary metric. Every unlinked decision is
classified: superseded_duplicate, superseded_situation_change, cancelled_possession_end, post_final,
potential_missing_gameplay. Neither metric needs the opponent's exact play or the CPU coverage.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from cfb_coach.cfb_def_bayes import PROTOCOL_ID
from cfb_coach.cfb_def_bayes import telemetry as tm

PROTOCOL_V11_ID = "CFB27-DEF-P1-EVAL v1.1"
PROTOCOL_V111_ID = "CFB27-DEF-P1-EVAL v1.1.1"
# v1.1.1 (forecast-matching rule): human games whose session starts at/after this instant are v1.1.1 evidence.
DEF_V111_EFFECTIVE_UTC = "2026-12-14T19:00:00+00:00"
# Prospective cutoff: human games whose session starts at/after this instant are v1.1 evidence. Set to the commit
# time of the implementation commit (recorded in the amendment doc). Games before it stay v1.0 evidence.
DEF_V11_EFFECTIVE_UTC = "2026-12-14T17:00:00+00:00"
FORECAST_COLS = ("live_p_d0", "live_p_d1", "live_p_d2", "live_p_d3", "live_p_d4", "live_p_d5", "live_p_d4_lo",
                 "live_p_d4_hi")
POSSESSION_END = ("td", "int", "fumble", "punt", "fg", "safety", "turnover")
CATEGORIES = ("superseded_duplicate", "superseded_situation_change", "cancelled_possession_end", "post_final",
              "potential_missing_gameplay")


def _ts(s: Any) -> datetime | None:
    try:
        t = datetime.fromisoformat(str(s))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _rows(conn: Any, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
    cur = conn.execute(sql, args)
    cols = [c[0] for c in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def complete(d: dict[str, Any]) -> bool:
    if not d.get("live_call_id"):
        return False
    for c in FORECAST_COLS:
        v = d.get(c)
        if v is None or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0.0 < float(v) < 1.0:
            return False
    return True


def valid(d: dict[str, Any]) -> bool:
    if d.get("error") is not None or d.get("mode") != "shadow" or d.get("protocol_id") != PROTOCOL_ID:
        return False
    lo, p, hi = d.get("live_p_d4_lo"), d.get("live_p_d4"), d.get("live_p_d4_hi")
    return lo is not None and p is not None and hi is not None and lo <= p <= hi


def _sit(r: dict[str, Any]) -> tuple:
    return (r.get("down"), r.get("distance"), r.get("yardline"))


def _eligible(s: dict[str, Any]) -> bool:
    return (s.get("side") == "defense" and s.get("down") in (1, 2, 3, 4) and s.get("distance") is not None
            and s.get("yardline") is not None and s.get("result") not in (None, ""))


def _kind(result: Any) -> str:
    r = str(result or "").strip().lower()
    for k in POSSESSION_END:
        if r.startswith(k):
            return k
    return r


def session_events(conn: Any, session_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    decs = _rows(conn, f"SELECT * FROM {tm.TABLE} WHERE session_id = ? ORDER BY id", (session_id,))
    snaps = _rows(conn, "SELECT id, ts, side, down, distance, yardline, result, score_for, score_against, snap_seq,"
                        " quarter, executed_status, executed_formation, executed_play, executed_macro FROM snaps WHERE session_id = ? ORDER BY ts, id", (session_id,))
    return decs, snaps


def snap_linkage(conn: Any, session_id: str) -> dict[str, Any]:
    """Primary v1.1 metric for one session, with a per-snap reason for every eligible snap that fails."""
    decs, snaps = session_events(conn, session_id)
    if not decs:
        return {"session_id": session_id, "sidecar_ran": False, "eligible": 0, "linked": 0, "rate": None, "fails": []}
    good = [d for d in decs if d.get("error") is None]
    by_snap: dict[int, list[dict[str, Any]]] = {}
    for d in good:
        if d.get("snap_id") is not None:
            by_snap.setdefault(d["snap_id"], []).append(d)
    eligible, ok, fails = 0, 0, []
    prev_ts = None
    for s in snaps:
        st = _ts(s["ts"])
        if not _eligible(s):
            prev_ts = st if s.get("side") else prev_ts
            continue
        eligible += 1
        linked = by_snap.get(s["id"], [])
        reason = None
        if len(linked) != 1:
            reason = "no_linked_forecast" if not linked else "multiple_linked_forecasts"
        else:
            d = linked[0]
            dt = _ts(d["ts"])
            rivals = [x for x in good if x is not d and x.get("snap_id") is None and _sit(x) == _sit(s)
                      and _ts(x["ts"]) is not None and st is not None and _ts(x["ts"]) < st
                      and (prev_ts is None or _ts(x["ts"]) >= prev_ts)]
            if rivals:
                reason = "ambiguous_reissued_forecast"
            elif not complete(d):
                reason = "incomplete_forecast"
            elif not valid(d):
                reason = "invalid_forecast"
            elif dt is None or st is None or not dt < st:
                reason = "not_pre_snap"
        if reason is None:
            ok += 1
        else:
            fails.append({"snap_id": s["id"], "reason": reason, "situation": _sit(s), "result": s.get("result")})
        prev_ts = st
    return {"session_id": session_id, "sidecar_ran": True, "eligible": eligible, "linked": ok,
            "rate": ok / eligible if eligible else None, "fails": fails}


def _exec_hits(snap: dict[str, Any]) -> list[str]:
    """Book calls matching what the snap says was executed (formation / play / macro), [] without evidence."""
    from cfb_coach.cfb_def_bayes import data as dm
    if str(snap.get("executed_status") or "") != "identified":
        return []
    _, book = dm.book_index()
    return dm.match_book(book, snap.get("executed_formation"), snap.get("executed_play"), snap.get("executed_macro"))


def snap_linkage_v111(conn: Any, session_id: str) -> dict[str, Any]:
    """CFB27-DEF-P1-EVAL v1.1.1 linkage rule. Same primary metric and eligibility as v1.1; only the decision <-> snap
    match changes:
      1. direct: the decision carrying displayed_snap_id = this snap (the call displayed and accepted when the result
         was logged). Exactly one -> used; two -> ambiguous.
      2. fallback (older rows / no direct id): the decisions issued after the previous logged snap and before this
         snap whose situation matches, taken from the contiguous tail of the window (a later decision for a different
         situation supersedes everything before it). One candidate -> used. Several (re-issues): execution evidence
         (the snap's executed formation / play / macro matches exactly one candidate's call) picks that one; else all
         candidates showing the same call -> the latest; else AMBIGUOUS (left unlinked).
    The chosen decision must then be complete, valid and pre-snap, exactly as in v1.1."""
    decs, snaps = session_events(conn, session_id)
    if not decs:
        return {"session_id": session_id, "rule": "v1.1.1", "sidecar_ran": False, "eligible": 0, "linked": 0, "rate": None,
                "fails": [], "linked_decisions": []}
    good = [d for d in decs if d.get("error") is None]
    direct: dict[int, list[dict[str, Any]]] = {}
    for d in good:
        if d.get("displayed_snap_id") is not None:
            direct.setdefault(d["displayed_snap_id"], []).append(d)
    eligible, ok, fails, chosen_ids, via = 0, 0, [], [], {"direct": 0, "fallback_single": 0, "fallback_execution": 0, "fallback_same_call": 0}
    prev_ts = None
    for s in snaps:
        st = _ts(s["ts"])
        if not _eligible(s):
            prev_ts = st if s.get("side") else prev_ts
            continue
        eligible += 1
        reason, pick, how = None, None, None
        dd = direct.get(s["id"], [])
        if len(dd) == 1:
            pick, how = dd[0], "direct"
        elif len(dd) > 1:
            reason = "ambiguous"
        else:
            win = [x for x in good if x.get("displayed_snap_id") is None and _ts(x["ts"]) is not None and st is not None
                   and _ts(x["ts"]) < st and (prev_ts is None or _ts(x["ts"]) >= prev_ts)]
            win.sort(key=lambda x: x["id"])
            tail = []
            for x in reversed(win):
                if _sit(x) != _sit(s):
                    break
                tail.append(x)
            tail.reverse()
            if not tail:
                reason = "no_linked_forecast" if not win else "superseded_no_match"
            elif len(tail) == 1:
                pick, how = tail[0], "fallback_single"
            else:
                hits = set(_exec_hits(s))
                m = [x for x in tail if x.get("live_call_id") in hits]
                if len(m) == 1:
                    pick, how = m[0], "fallback_execution"
                elif len({x.get("live_call_id") for x in tail}) == 1:
                    pick, how = tail[-1], "fallback_same_call"
                else:
                    reason = "ambiguous"
        if pick is not None:
            dt = _ts(pick["ts"])
            if not complete(pick):
                reason = "incomplete_forecast"
            elif not valid(pick):
                reason = "invalid_forecast"
            elif dt is None or st is None or not dt < st:
                reason = "not_pre_snap"
        if reason is None and pick is not None:
            ok += 1
            via[how] += 1
            chosen_ids.append(pick["id"])
        else:
            fails.append({"snap_id": s["id"], "reason": reason, "situation": _sit(s), "result": s.get("result")})
        prev_ts = st
    return {"session_id": session_id, "rule": "v1.1.1", "sidecar_ran": True, "eligible": eligible, "linked": ok,
            "rate": ok / eligible if eligible else None, "fails": fails, "linked_by": via, "linked_decisions": chosen_ids}


def report_v111(conn: Any, session_id: str) -> dict[str, Any]:
    """The v1.1.1 report; the v1.0 decision-level and v1.1 snap-level numbers stay available from report()."""
    sl = snap_linkage_v111(conn, session_id)
    au = audit_unlinked(conn, session_id, set(sl["linked_decisions"]))
    n = len([1 for d in session_events(conn, session_id)[0] if d.get("error") is None])
    st = conn.execute("SELECT started_ts FROM game_sessions WHERE session_id = ?", (session_id,)).fetchone()
    t0, cut = _ts(st[0] if st else None), _ts(DEF_V111_EFFECTIVE_UTC)
    pro = bool(t0 and cut and t0 >= cut)
    return {"session_id": session_id, "protocol": PROTOCOL_V111_ID, "prospective_v111": pro,
            "evidence_class": "v1.1.1 prospective" if pro else "pre-cutoff: v1.1.1 rule shown retrospectively, exploratory only",
            "snap_level": sl, "decision_level_v111": {"decisions": n, "linked": len(sl["linked_decisions"]),
                                                       "rate": len(sl["linked_decisions"]) / n if n else None},
            "unlinked_audit": au, "unlinked_by_category": dict(Counter(a["category"] for a in au))}


def decision_linkage(conn: Any, session_id: str) -> dict[str, Any]:
    """Secondary (original v1.0) metric, unchanged: telemetry.link_rate."""
    return tm.link_rate(conn, session_id)


def audit_unlinked(conn: Any, session_id: str, linked_ids: set[int] | None = None) -> list[dict[str, Any]]:
    """Classify every valid, unlinked decision of the session. linked_ids: decisions counted as linked (v1.1.1 rule);
    None = the stored snap_id column (v1.1 rule, unchanged)."""
    decs, snaps = session_events(conn, session_id)
    good = [d for d in decs if d.get("error") is None]
    out = []
    for i, d in enumerate(good):
        if (d["id"] in linked_ids) if linked_ids is not None else (d.get("snap_id") is not None):
            continue
        t = _ts(d["ts"])
        nxt = next((s for s in snaps if _ts(s["ts"]) is not None and t is not None and _ts(s["ts"]) > t), None)
        prev = None
        for s in snaps:
            st = _ts(s["ts"])
            if st is not None and t is not None and st <= t:
                prev = s
        later = [x for x in good[i + 1:] if nxt is None or (_ts(x["ts"]) is not None and _ts(x["ts"]) < _ts(nxt["ts"]))]
        cat, why = None, ""
        if later:
            if _sit(later[0]) == _sit(d):
                cat, why = "superseded_duplicate", f"re-issued for the same situation as decision {later[0]['id']}"
            else:
                cat, why = "superseded_situation_change", f"situation changed to {_sit(later[0])} (decision {later[0]['id']}) before any snap"
        elif nxt is None:
            cat, why = "post_final", "no snap was logged after this decision (game over / session ended)"
        elif nxt.get("side") == "offense":
            pk = _kind(prev.get("result")) if prev else ""
            fourth = prev is not None and prev.get("down") == 4 and prev.get("side") == "defense"
            if prev is not None and (pk in POSSESSION_END or fourth or prev.get("side") == "offense"):
                cat, why = "cancelled_possession_end", f"possession ended ({prev.get('result')} on {prev.get('side')} {_sit(prev)}) before a defensive snap"
            else:
                cat, why = "potential_missing_gameplay", f"offense snapped next but previous snap ({prev and prev.get('result')}) does not end a possession"
        elif _sit(nxt) == _sit(d):
            cat, why = "superseded_duplicate", (f"same-situation re-issue; the next defensive snap {nxt['id']} was linked "
                                                f"to an earlier decision (that snap is counted as not unique)")
        else:
            cat, why = "potential_missing_gameplay", f"next defensive snap {_sit(nxt)} differs from the forecast situation {_sit(d)} and was not forecast"
        out.append({"decision_id": d["id"], "ts": d["ts"], "situation": _sit(d), "live_call_id": d.get("live_call_id"),
                    "category": cat, "why": why})
    return out


def score_gaps(conn: Any, session_id: str) -> list[dict[str, Any]]:
    """Score changes between consecutive logged snaps that no logged scoring result explains (missing-gameplay context)."""
    _, snaps = session_events(conn, session_id)
    out = []
    for a, b in zip(snaps, snaps[1:]):
        if None in (a.get("score_for"), a.get("score_against"), b.get("score_for"), b.get("score_against")):
            continue
        df, da = b["score_for"] - a["score_for"], b["score_against"] - a["score_against"]
        if not df and not da:
            continue
        k = _kind(a.get("result"))
        explained = k in ("td", "fg", "safety") or (k in ("int", "fumble") and (df or da))
        if not explained:
            note = ("consistent with an unlogged field goal (kicks are not logged snaps)" if (df, da) in ((3, 0), (0, 3))
                    else "consistent with an unlogged extra point / two-point try" if (df, da) in ((1, 0), (0, 1), (2, 0), (0, 2))
                    else "unexplained: possible missing gameplay")
            out.append({"after_snap": a["id"], "before_snap": b["id"], "delta_for": df, "delta_against": da,
                        "prev_result": a.get("result"), "note": note})
    return out


def report(conn: Any, session_id: str) -> dict[str, Any]:
    sl = snap_linkage(conn, session_id)
    dl = decision_linkage(conn, session_id)
    au = audit_unlinked(conn, session_id)
    st = conn.execute("SELECT started_ts FROM game_sessions WHERE session_id = ?", (session_id,)).fetchone()
    started = st[0] if st else None
    t0, cut = _ts(started), _ts(DEF_V11_EFFECTIVE_UTC)
    return {"session_id": session_id, "protocol": PROTOCOL_V11_ID, "started_ts": started,
            "prospective_v11": bool(t0 and cut and t0 >= cut),
            "evidence_class": "v1.1 prospective" if (t0 and cut and t0 >= cut) else "v1.0 (pre-cutoff; v1.1 metric reported retrospectively, non-confirmatory)",
            "snap_level": sl, "decision_level": dl, "unlinked_audit": au,
            "unlinked_by_category": dict(Counter(a["category"] for a in au)), "score_gaps": score_gaps(conn, session_id)}


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sqlite3
    ap = argparse.ArgumentParser(description="CFB27-DEF-P1-EVAL v1.1 snap-level linkage report (read-only)")
    ap.add_argument("--db", required=True)
    ap.add_argument("--rule", choices=("v1.1", "v1.1.1"), default="v1.1", help="linkage rule (default: the v1.1 report, unchanged)")
    ap.add_argument("--session", action="append", help="session id (repeatable); default: every session with decisions")
    a = ap.parse_args(argv)
    conn = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    sids = a.session or [r[0] for r in conn.execute(f"SELECT DISTINCT session_id FROM {tm.TABLE} WHERE session_id IS NOT NULL")]
    fn = report_v111 if a.rule == "v1.1.1" else report
    print(json.dumps([fn(conn, s) for s in sids], indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
