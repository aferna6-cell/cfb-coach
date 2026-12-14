"""Additive defensive shadow telemetry: ONE new table (cfb27_def_shadow_decisions). No existing table or column is
touched, so Madden queries and the offensive cfb27_bayes_* tables are unaffected.

One row per live defensive CALL while the sidecar runs (shadow): the live call and its in-band set, the shadow pick,
P(offense success) of the live call under D0/D1/D2/D3/D4/D5 (logged BEFORE the outcome => prospectively scorable),
every legal candidate's D4 posterior, situation, and the optional opponent look typed on the sit line (never
guessed). When the result is logged the row is linked to the snap and records what was executed and how that was
established, the override flag, yards allowed and the coded outcome, and the optional opponent concept tag.

execution_source: per_snap_confirm | per_snap_override | standing_attestation | snap_verified | none
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from cfb_coach.cfb_def_bayes import data as dm

TABLE = "cfb27_def_shadow_decisions"
DDL = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    session_id TEXT, opponent_id TEXT, game_type TEXT,
    mode TEXT NOT NULL, engine_version TEXT, protocol_id TEXT, code_version TEXT,
    down INTEGER, distance INTEGER, yardline INTEGER, quarter INTEGER, score_us INTEGER, score_them INTEGER,
    opp_formation TEXT, opp_formation_source TEXT,
    live_call_id TEXT, live_in_band_json TEXT, shadow_call_id TEXT, shadow_p_success REAL,
    live_p_d0 REAL, live_p_d1 REAL, live_p_d2 REAL, live_p_d3 REAL, live_p_d4 REAL, live_p_d4_lo REAL, live_p_d4_hi REAL, live_p_d5 REAL,
    candidates_json TEXT, fit_n INTEGER, fit_n_call INTEGER, sigmas_json TEXT, latency_ms REAL, error TEXT,
    snap_id INTEGER, linked_ts TEXT,
    executed_call_id TEXT, execution_source TEXT, execution_confirmed INTEGER, override_flag INTEGER,
    executed_formation TEXT, executed_play TEXT,
    result_kind TEXT, yards INTEGER, yards_derived INTEGER, success INTEGER, first_down INTEGER, touchdown INTEGER,
    explosive20 INTEGER, turnover INTEGER, sack INTEGER,
    opp_concept TEXT, opp_concept_source TEXT
);
CREATE INDEX IF NOT EXISTS idx_{TABLE}_session ON {TABLE}(session_id);
"""
# displayed_snap_id: the defensive snap logged against THIS decision (the call displayed and accepted when the result was
# logged); superseded_by: the later decision that replaced this one before any snap. Both written by link_displayed()
# (CFB27-DEF-P1-EVAL v1.1.1 linkage rule); NULL on every older row.
ADDED_COLUMNS = {"live_p_d3": "REAL", "displayed_snap_id": "INTEGER", "superseded_by": "INTEGER"}
EXEC_SOURCES = ("per_snap_confirm", "per_snap_override", "standing_attestation", "snap_verified", "none")
COLS = ("ts", "session_id", "opponent_id", "game_type", "mode", "engine_version", "protocol_id", "code_version",
        "down", "distance", "yardline", "quarter", "score_us", "score_them", "opp_formation", "opp_formation_source",
        "live_call_id", "live_in_band_json", "shadow_call_id", "shadow_p_success", "live_p_d0", "live_p_d1",
        "live_p_d2", "live_p_d3", "live_p_d4", "live_p_d4_lo", "live_p_d4_hi", "live_p_d5", "candidates_json", "fit_n",
        "fit_n_call", "sigmas_json", "latency_ms", "error")
SLACK = timedelta(seconds=5)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_schema(conn: Any) -> None:
    conn.executescript(DDL)
    have = {r[1] for r in conn.execute(f"PRAGMA table_info({TABLE})").fetchall()}
    for col, typ in ADDED_COLUMNS.items():          # tables created by 8dc6877 lack live_p_d3: add it in place (additive)
        if col not in have:
            conn.execute(f"ALTER TABLE {TABLE} ADD COLUMN {col} {typ}")
    conn.commit()


def log_decision(conn: Any, rec: dict[str, Any]) -> int:
    rec = dict(rec)
    rec.setdefault("ts", now_utc())
    for k in ("candidates_json", "live_in_band_json", "sigmas_json"):
        if k in rec and not isinstance(rec[k], (str, type(None))):
            rec[k] = json.dumps(rec[k], default=str, separators=(",", ":"))
    cols = [c for c in COLS if c in rec]
    cur = conn.execute(f"INSERT INTO {TABLE} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                       tuple(rec[c] for c in cols))
    conn.commit()
    return int(cur.lastrowid)


def mark_execution(conn: Any, decision_id: int, *, source: str, executed_call_id: str | None,
                   executed_formation: str | None = None, executed_play: str | None = None,
                   live_call_id: str | None = None) -> None:
    if source not in EXEC_SOURCES:
        raise ValueError(f"execution source must be one of {EXEC_SOURCES}")
    override = None
    if executed_call_id and live_call_id:
        override = int(executed_call_id != live_call_id)
    elif source == "per_snap_override":
        override = 1
    elif source in ("per_snap_confirm", "standing_attestation"):
        override = 0
    conn.execute(f"UPDATE {TABLE} SET execution_source=?, execution_confirmed=?, override_flag=?,"
                 " executed_call_id=COALESCE(?, executed_call_id), executed_formation=?, executed_play=? WHERE id=?",
                 (source, int(source in ("per_snap_confirm", "per_snap_override")), override, executed_call_id,
                  executed_formation, executed_play, decision_id))
    conn.commit()


def _ts(s: Any) -> datetime | None:
    try:
        t = datetime.fromisoformat(str(s))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def reconcile(conn: Any, session_id: str | None) -> list[dict[str, Any]]:
    """Link unlinked decisions of this session to the defensive snap each one produced (first unlinked defensive
    snap logged after the decision with the same down/distance/yardline). Returns the newly linked outcome rows."""
    if not session_id:
        return []
    decs = conn.execute(f"SELECT id, ts, down, distance, yardline, live_call_id, execution_source, executed_call_id, displayed_snap_id "
                        f"FROM {TABLE} WHERE session_id=? AND snap_id IS NULL AND error IS NULL AND superseded_by IS NULL ORDER BY id",
                        (session_id,)).fetchall()
    if not decs:
        return []
    used = {r[0] for r in conn.execute(f"SELECT snap_id FROM {TABLE} WHERE snap_id IS NOT NULL AND session_id=?",
                                       (session_id,)).fetchall()}
    snaps = conn.execute("SELECT id, ts, down, distance, yardline, result, yards, formation, play, macro, executed_status,"
                         " executed_formation, executed_play, executed_macro, concept_seen FROM snaps"
                         " WHERE session_id=? AND side='defense' ORDER BY id", (session_id,)).fetchall()
    out = []
    for d in decs:
        did, dts = d[0], _ts(d[1])
        for s in snaps:
            if s[0] in used:
                continue
            if d[8] is not None and s[0] != d[8]:        # v1.1.1: the displayed decision links to its own snap only
                continue
            st = _ts(s[1])
            if dts is None or st is None or st < dts - SLACK:
                continue
            if (s[2], s[3], s[4]) != (d[2], d[3], d[4]):
                continue
            oc = dm.code_outcome(s[5], s[6], s[2], s[3], s[4])
            src, exc = d[6], d[7]
            exf, exp_ = None, None
            if src is None:
                if str(s[10] or "") == "identified":
                    src = "snap_verified"
                    exf, exp_ = s[11], s[12]
                    _, book = dm.book_index()
                    same = (dm._norm(s[11]), dm._norm(s[12]), dm._norm(s[13])) == (dm._norm(s[7]), dm._norm(s[8]), dm._norm(s[9]))
                    if same:
                        exc = d[5]
                    else:
                        hits = dm.match_book(book, s[11], s[12], s[13])
                        exc = hits[0] if len(hits) == 1 else None
                else:
                    src = "none"
            ovr = None if exc is None or d[5] is None else int(exc != d[5])
            conn.execute(f"UPDATE {TABLE} SET snap_id=?, linked_ts=?, result_kind=?, yards=?, yards_derived=?, success=?,"
                         " first_down=?, touchdown=?, explosive20=?, turnover=?, sack=?,"
                         " execution_source=COALESCE(execution_source, ?), executed_call_id=COALESCE(executed_call_id, ?),"
                         " override_flag=COALESCE(override_flag, ?), executed_formation=COALESCE(executed_formation, ?),"
                         " executed_play=COALESCE(executed_play, ?), opp_concept=COALESCE(opp_concept, ?),"
                         " opp_concept_source=CASE WHEN opp_concept IS NULL AND ? IS NOT NULL THEN 'their_tag' ELSE opp_concept_source END"
                         " WHERE id=?",
                         (s[0], now_utc(), oc["kind"], oc["yards"], int(oc["yards_derived"]), oc["success"], oc["first_down"],
                          oc["touchdown"], oc["explosive20"], oc["turnover"], oc["sack"], src, exc, ovr, exf, exp_,
                          s[14], s[14], did))
            used.add(s[0])
            out.append({"decision_id": did, "snap_id": s[0], "call_id": exc, **oc})
            break
    conn.commit()
    return out


def link_displayed(conn: Any, decision_id: int, session_id: str | None) -> int | None:
    """CFB27-DEF-P1-EVAL v1.1.1: called when the result is logged against the call currently displayed (decision_id).
    Records the just-logged defensive snap on that decision (displayed_snap_id) and marks every earlier unlinked
    decision of the session as superseded by it, so the stale same-situation decision can never take the snap.
    Returns the snap id, or None when no unambiguous snap is found (the fallback rule in linkage.py then applies)."""
    if not session_id:
        return None
    d = conn.execute(f"SELECT ts, down, distance, yardline FROM {TABLE} WHERE id=? AND session_id=? AND error IS NULL"
                     f" AND snap_id IS NULL", (decision_id, session_id)).fetchone()
    if d is None:
        return None
    dts = _ts(d[0])
    used = {r[0] for r in conn.execute(f"SELECT snap_id FROM {TABLE} WHERE snap_id IS NOT NULL AND session_id=?", (session_id,))}
    used |= {r[0] for r in conn.execute(f"SELECT displayed_snap_id FROM {TABLE} WHERE displayed_snap_id IS NOT NULL AND session_id=?",
                                        (session_id,))}
    snap = conn.execute("SELECT id, ts, down, distance, yardline FROM snaps WHERE session_id=? AND side='defense'"
                        " ORDER BY id DESC LIMIT 1", (session_id,)).fetchone()
    if snap is None or snap[0] in used:
        return None
    st = _ts(snap[1])
    if dts is None or st is None or st < dts - SLACK or (snap[2], snap[3], snap[4]) != (d[1], d[2], d[3]):
        return None
    conn.execute(f"UPDATE {TABLE} SET displayed_snap_id=? WHERE id=?", (snap[0], decision_id))
    conn.execute(f"UPDATE {TABLE} SET superseded_by=? WHERE session_id=? AND id<? AND snap_id IS NULL AND error IS NULL"
                 f" AND superseded_by IS NULL AND displayed_snap_id IS NULL", (decision_id, session_id, decision_id))
    conn.commit()
    return int(snap[0])


def link_rate(conn: Any, session_id: str | None = None) -> dict[str, Any]:
    q = f"SELECT COUNT(*), SUM(snap_id IS NOT NULL) FROM {TABLE} WHERE error IS NULL" + (" AND session_id=?" if session_id else "")
    n, k = conn.execute(q, (session_id,) if session_id else ()).fetchone()
    return {"decisions": n or 0, "linked": k or 0, "rate": (k or 0) / n if n else None}
