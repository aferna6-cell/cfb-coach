"""Read-only loader for CFB 27 civil snaps (any coach.db copy) + split-session game reconciliation.

Rules (no fabrication):
- a snap names an executed setup only when executed_status == 'identified' and the executed id is a scheme id;
  a bare recommendation is never treated as executed;
- yards: raw when numeric; incomplete / stop = 0; a TD with no yards gets 100 - yardline (flagged derived);
- success / bucket / EPA are None when the snap does not carry enough to compute them.
- Phase 3: when the additive cfb27_bayes_decisions table carries an explicit per-snap execution mark for a snap, it
  wins: an override uses the setup Aidan picked (None when ambiguous — never the shown call), an explicit confirm
  uses the shown setup. The optional pre-snap shell rides along as `shell` (None = not observed).
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from cfb_coach.cfb_bayes import kb as kbm
from cfb_coach.cfb_bayes import outcomes as oc

MERGE_GAP_MIN = 30          # same opponent, resumed within 30 min with the score carried over = same game
RESUME_GAP_S = 120          # same opponent, new session opened within 2 min of the last one closing = a restart


def connect_ro(path: str) -> sqlite3.Connection:
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    return c


def _ts(s: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(s))
    except (TypeError, ValueError):
        return None


@dataclass
class Dataset:
    obs: list[dict[str, Any]]
    sessions: dict[str, dict[str, Any]]
    games: list[dict[str, Any]]                    # reconciled games in chronological order
    session_game: dict[str, str]
    merges: list[tuple[str, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _family_from_name(play: str) -> str:
    pl = (play or "").lower()
    if "rpo" in pl:
        return "rpo"
    if re.search(r"\b(zone|power|counter|dive|toss|sweep|draw|iso|stretch|blast|trap|option|qb run|read)\b", pl):
        return "run"
    return "pass"


def reconcile_games(sessions: dict[str, dict[str, Any]], snaps: list[dict[str, Any]]) -> tuple[dict[str, str], list[tuple[str, str]]]:
    by = {}
    for r in snaps:
        by.setdefault(r["session_id"], []).append(r)
    order = sorted(sessions, key=lambda s: str(sessions[s]["started_ts"]))
    game_of: dict[str, str] = {}
    merges: list[tuple[str, str]] = []
    prev = None
    for s in order:
        g = s
        if prev is not None and sessions[prev]["opponent_id"] == sessions[s]["opponent_id"]:
            end, start = _ts(sessions[prev].get("ended_ts") or sessions[prev].get("heartbeat_ts")), _ts(sessions[s]["started_ts"])
            ps = sorted(by.get(prev, []), key=lambda r: r["snap_seq"] or 0)
            ns = sorted(by.get(s, []), key=lambda r: r["snap_seq"] or 0)
            def tot(r):
                return (r.get("score_for") or 0) + (r.get("score_against") or 0)
            carried = bool(ps and ns and tot(ns[0]) > 0 and tot(ns[0]) >= tot(ps[-1]))
            quick = bool(end and start and timedelta(0) <= start - end <= timedelta(seconds=RESUME_GAP_S))
            if quick or (end and start and start - end <= timedelta(minutes=MERGE_GAP_MIN) and carried):
                g = game_of[prev]
                merges.append((prev, s))
        game_of[s] = g
        prev = s
    return game_of, merges


CIVIL_DYNASTIES = ("civil", "utah", "custom")
OPP_PREFIX = "cfb27civ_"


def is_civil_session(s: dict[str, Any]) -> bool:
    return str(s.get("dynasty") or "").lower() in CIVIL_DYNASTIES or str(s.get("opponent_id") or "").startswith(OPP_PREFIX)


def load(path: str, *, civil_only: bool = True) -> Dataset:
    """Load a coach.db (opened read-only). civil_only keeps CFB 27 civil-dynasty sessions (Utah)."""
    con = connect_ro(path)
    kb = kbm.load()
    sessions = {r["session_id"]: dict(r) for r in con.execute("SELECT * FROM game_sessions")}
    if civil_only:
        sessions = {k: v for k, v in sessions.items() if is_civil_session(v)}
    snaps = [dict(r) for r in con.execute("SELECT * FROM snaps WHERE session_id IS NOT NULL ORDER BY session_id, snap_seq")]
    marks = _execution_marks(con)
    con.close()
    snaps = [r for r in snaps if r["session_id"] in sessions]
    game_of, merges = reconcile_games(sessions, snaps)
    gstart: dict[str, str] = {}
    for s, g in game_of.items():
        st = str(sessions[s]["started_ts"])
        gstart[g] = min(gstart.get(g, st), st)
    gorder = sorted(gstart, key=lambda g: gstart[g])
    gidx = {g: i for i, g in enumerate(gorder)}
    obs = []
    for r in snaps:
        if r["side"] != "offense":
            continue
        k = oc.kind_of(r["result"])
        vid = r.get("executed_adjustment_id") or ""
        sid = vid[len("scheme:"):] if (r.get("executed_status") == "identified" and vid.startswith("scheme:")) else None
        mk = marks.get(r["id"]) or {}
        if mk.get("execution_status") == "override":
            sid = mk.get("executed_variant_id")
        elif mk.get("execution_status") == "confirmed" and sid is None:
            sid = mk.get("executed_variant_id")
        st = kb.get(sid) if sid else None
        y = r["yards"]
        derived = False
        if y is None:
            if k in ("incomplete", "stop"):
                y = 0
            elif k == "td" and r["yardline"] is not None:
                y, derived = 100 - int(r["yardline"]), True
        rec = r.get("recommended_adjustment_id") or ""
        obs.append({
            "snap_id": r["id"], "session_id": r["session_id"], "game_id": game_of[r["session_id"]],
            "game_idx": gidx[game_of[r["session_id"]]], "ts": r["ts"], "snap_seq": r["snap_seq"],
            "env": "cpu" if r["opponent_id"] == "cpu" else "human", "opponent_id": r["opponent_id"],
            "down": r["down"], "distance": r["distance"], "yardline": r["yardline"], "quarter": r["quarter"],
            "score_us": r.get("score_for"), "score_them": r.get("score_against"), "drive_id": r.get("drive_id"),
            "setup_id": sid if st else None, "setup_in_book": st is not None, "formation": r["formation"],
            "play": r["play"], "family": st.family if st else _family_from_name(r["play"]),
            "family_source": "book" if st else "name_heuristic",
            "recommended_id": rec[len("scheme:"):] if rec.startswith("scheme:") else (rec or None),
            "executed_status": r.get("executed_status"), "executed_verification": r.get("executed_verification"),
            "accepted": r.get("accepted"), "coverage_seen": r.get("coverage_seen"),
            "execution_mark": mk.get("execution_status"), "execution_source": mk.get("execution_source"),
            "shell": mk.get("presnap_shell"),
            "kind": k, "yards": y, "yards_derived": derived, "bucket": oc.bucket_of(k, y),
            "success": oc.success_of(k, y, r["down"], r["distance"]),
            "epa": oc.epa_after(r["down"], r["distance"], r["yardline"], k, y),
        })
    games = []
    for g in gorder:
        ss = [s for s in game_of if game_of[s] == g]
        games.append({"game_id": g, "sessions": sorted(ss, key=lambda s: str(sessions[s]["started_ts"])),
                      "opponent_id": sessions[g]["opponent_id"], "start": gstart[g],
                      "result": sessions[ss[-1]].get("result_wl"), "score": sessions[sorted(ss, key=lambda s: str(sessions[s]["started_ts"]))[-1]].get("score"),
                      "off_snaps": sum(1 for o in obs if o["game_id"] == g)})
    notes = [f"merged split session {b} into game {game_of[a]} (same opponent; restarted within {RESUME_GAP_S}s, "
             f"or within {MERGE_GAP_MIN} min with the score carried over)" for a, b in merges]
    return Dataset(obs, sessions, games, game_of, merges, notes)


def _execution_marks(con: sqlite3.Connection) -> dict[int, dict[str, Any]]:
    """snap id -> Phase 2/3 decision telemetry (execution status / source / setup, optional shell). {} on old DBs."""
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(cfb27_bayes_decisions)")}
    except sqlite3.Error:
        return {}
    if not cols or "snap_id" not in cols:
        return {}
    want = [c for c in ("snap_id", "execution_status", "executed_variant_id", "execution_source", "presnap_shell")
            if c in cols]
    out: dict[int, dict[str, Any]] = {}
    for r in con.execute(f"SELECT {', '.join(want)} FROM cfb27_bayes_decisions WHERE snap_id IS NOT NULL ORDER BY id"):
        out[int(r["snap_id"])] = dict(r)
    return out


def modelable(obs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Offensive snaps with a known setup in the current book and a computable success label."""
    return [o for o in obs if o["setup_id"] and o["success"] is not None and o["down"] and o["distance"] is not None
            and o["yardline"] is not None]
