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
    reconcile_version: str = "v1.0"                 # CFB27-P3-EVAL v1.0 (frozen default) or the v1.1 amendment
    boundaries: list[dict[str, Any]] = field(default_factory=list)   # v1.1 only: every same-opponent boundary + why
    empty_sessions: list[str] = field(default_factory=list)          # v1.1 only: sessions with zero logged snaps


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


# ---------------------------------------------------------------------------------------------------------------
# CFB27-P3-EVAL v1.1 amendment (session reconciliation ONLY; docs/cfb27_phase3_eval_protocol_v1_1_amendment.md).
# v1.0 above is frozen and stays the default of load(); v1.1 is opt-in via load(..., reconcile="v1.1").
RECONCILE_VERSIONS = ("v1.0", "v1.1")
DEFAULT_RECONCILE = "v1.0"
V11_EFFECTIVE_UTC = "2026-12-14T00:50:00+00:00"   # 2026-12-13 19:50 ET: v1.1 confirmatory clock starts after this
EXPLICIT_FINAL_SOURCES = ("end_game", "close_explicit")        # game_sessions.final_source written by /api/end_game (additive)
INFERRED_FINAL_SOURCES = ("exit_inferred", "recovered")


def _q(r: dict[str, Any]) -> int | None:
    try:
        return int(r["quarter"]) if r.get("quarter") is not None else None
    except (TypeError, ValueError):
        return None


def _sc(r: dict[str, Any]) -> tuple[int, int] | None:
    f, a = r.get("score_for"), r.get("score_against")
    return (int(f), int(a)) if f is not None and a is not None else None


def explicit_final(sess: dict[str, Any]) -> bool:
    """True when the session recorded an explicit game-over (Game over -> /api/end_game).

    Prefer the additive final_source column; on rows written before it existed, the explicit end_game path is the
    only writer of score_reconcile (match / gap / unknown), so a non-null score_reconcile marks an explicit final.
    result_wl alone is NOT evidence: the exit handler and crash recovery auto-fill it from the last logged score."""
    src = sess.get("final_source")
    if src is not None:
        return src in EXPLICIT_FINAL_SOURCES
    return sess.get("score_reconcile") is not None and sess.get("result_wl") is not None


def _final_us_them(sess: dict[str, Any]) -> tuple[int, int] | None:
    """Session score strings are winner-first; turn them into (us, them) with result_wl."""
    m = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", str(sess.get("score") or ""))
    wl = str(sess.get("result_wl") or "").lower()
    if not m or wl not in ("win", "loss", "tie"):
        return None
    hi, lo = int(m.group(1)), int(m.group(2))
    return (lo, hi) if wl == "loss" else (hi, lo)


def reconcile_games_v11(sessions: dict[str, dict[str, Any]], snaps: list[dict[str, Any]]
                        ) -> tuple[dict[str, str], list[tuple[str, str]], list[dict[str, Any]], dict[str, dict[str, Any]], list[str]]:
    """v1.1 game boundaries. Returns (game_of, merges, boundaries, finals, empty_sessions).

    Order of evidence at a boundary between consecutive NON-EMPTY sessions P -> N (sessions sorted by start):
      0. different opponent -> new game;
      1. explicit game identifier: when both carry game_sessions.game_key, equal keys merge, different keys split;
      2. final-result status: P recorded an explicit final, or an empty session between P and N did -> new game
         (a later session never merges into a completed game);
      3. continuity: quarter regression, P ended in Q4/OT and N opens in Q1, or either score going down -> new game;
      4. otherwise the v1.0 time rule decides (restart within RESUME_GAP_S of the last close, or within
         MERGE_GAP_MIN with the score carried over). Missing quarter/score is no evidence either way.
    Empty sessions (zero logged snaps, either side) are never games and never bridge: they are skipped when pairing
    P with N. The restart clock runs from P's close, not from an empty session's. An empty session may only donate an
    explicit final to the game just before them when it is consistent with that game's last logged score (the 'final recorded in a
    follow-up empty session' case)."""
    by: dict[str, list[dict[str, Any]]] = {}
    for r in snaps:
        by.setdefault(r["session_id"], []).append(r)
    for v in by.values():
        v.sort(key=lambda r: r["snap_seq"] or 0)
    order = sorted(sessions, key=lambda s: str(sessions[s]["started_ts"]))
    empties = [s for s in order if not by.get(s)]
    game_of: dict[str, str] = {}
    merges: list[tuple[str, str]] = []
    boundaries: list[dict[str, Any]] = []
    donated: dict[str, str] = {}          # game_id -> empty session whose explicit final belongs to it
    prev: str | None = None
    between: list[str] = []

    def end_of(s: str) -> datetime | None:
        return _ts(sessions[s].get("ended_ts") or sessions[s].get("heartbeat_ts"))

    def first_known(rows, f):
        return next((f(r) for r in rows if f(r) is not None), None)

    def last_known(rows, f):
        return next((f(r) for r in reversed(rows) if f(r) is not None), None)

    for s in order:
        if not by.get(s):
            if prev is not None:
                between.append(s)
            continue
        g, reasons, decision = s, [], "new_game"
        if prev is not None and sessions[prev]["opponent_id"] == sessions[s]["opponent_id"]:
            P, N = sessions[prev], sessions[s]
            ps, ns = by[prev], by[s]
            same_opp_between = [e for e in between if sessions[e]["opponent_id"] == P["opponent_id"]]
            final_empties = [e for e in same_opp_between if explicit_final(sessions[e])]
            kp, kn = P.get("game_key"), N.get("game_key")
            if kp is not None and kn is not None:
                decision = "merge" if kp == kn else "new_game"
                reasons.append(f"game_key {'equal' if kp == kn else 'differs'}")
            else:
                if explicit_final(P):
                    reasons.append("previous session recorded an explicit final")
                if final_empties:
                    reasons.append(f"explicit final recorded in empty session {final_empties[0]}")
                pq, nq = last_known(ps, _q), first_known(ns, _q)
                if pq is not None and nq is not None and nq < pq:
                    reasons.append(f"quarter regressed Q{pq}->Q{nq}")
                if pq is not None and nq is not None and pq >= 4 and nq == 1:
                    reasons.append("previous ended in Q4/OT, next opens in Q1")
                psc, nsc = last_known(ps, _sc), first_known(ns, _sc)
                if psc and nsc and (nsc[0] < psc[0] or nsc[1] < psc[1]):
                    reasons.append(f"score regressed {psc[0]}-{psc[1]}->{nsc[0]}-{nsc[1]}")
                if not reasons:
                    end, start = end_of(prev), _ts(N["started_ts"])     # empties never extend the clock

                    def tot(r):
                        return (r.get("score_for") or 0) + (r.get("score_against") or 0)
                    carried = bool(tot(ns[0]) > 0 and tot(ns[0]) >= tot(ps[-1]))
                    quick = bool(end and start and timedelta(0) <= start - end <= timedelta(seconds=RESUME_GAP_S))
                    slow = bool(end and start and timedelta(0) <= start - end <= timedelta(minutes=MERGE_GAP_MIN) and carried)
                    if quick or slow:
                        decision = "merge"
                        reasons.append("restart within %ds" % RESUME_GAP_S if quick else
                                       "resumed within %d min with the score carried over" % MERGE_GAP_MIN)
                    else:
                        reasons.append("outside the restart window")
            if decision == "merge":
                g = game_of[prev]
                merges.append((prev, s))
            boundaries.append({"prev": prev, "next": s, "empty_between": list(same_opp_between),
                               "decision": decision, "reasons": reasons})
        # an explicit final in an empty session right after a game that has none of its own is that game's final
        if prev is not None:
            pg = game_of[prev]
            for e in between:
                E = sessions[e]
                if (E["opponent_id"] == sessions[prev]["opponent_id"] and explicit_final(E) and pg not in donated
                        and not explicit_final(sessions[prev])):
                    donated[pg] = e
                    break
        game_of[s] = g
        prev, between = s, []
    if prev is not None:      # trailing empties after the last game
        pg = game_of[prev]
        for e in between:
            if (sessions[e]["opponent_id"] == sessions[prev]["opponent_id"] and explicit_final(sessions[e])
                    and pg not in donated and not explicit_final(sessions[prev])):
                donated[pg] = e
                break

    finals: dict[str, dict[str, Any]] = {}
    for g in dict.fromkeys(game_of.values()):
        ss = [s for s in order if game_of.get(s) == g]
        last = ss[-1]
        exp = [s for s in ss if explicit_final(sessions[s])]
        rec: dict[str, Any] = {"session": last, "result": sessions[last].get("result_wl"),
                               "score": sessions[last].get("score"),
                               "source": "inferred_at_close" if sessions[last].get("result_wl") is not None else "none",
                               "candidate": None}
        if exp:
            rec.update(session=exp[-1], result=sessions[exp[-1]].get("result_wl"), score=sessions[exp[-1]].get("score"),
                       source="explicit_end_game")
        elif g in donated:
            e = donated[g]
            fin, lastsc = _final_us_them(sessions[e]), next((_sc(r) for r in reversed(by[last]) if _sc(r)), None)
            cand = {"session": e, "result": sessions[e].get("result_wl"), "score": sessions[e].get("score")}
            if fin is not None and (lastsc is None or (fin[0] >= lastsc[0] and fin[1] >= lastsc[1])):
                rec.update(session=e, result=cand["result"], score=cand["score"], source="explicit_followup_empty_session",
                           superseded={"session": last, "result": sessions[last].get("result_wl"),
                                       "score": sessions[last].get("score")})
            else:
                rec["candidate"] = {**cand, "rejected": "inconsistent with the last logged score"}
        finals[g] = rec
    return game_of, merges, boundaries, finals, empties


CIVIL_DYNASTIES = ("civil", "utah", "custom")
OPP_PREFIX = "cfb27civ_"


def is_civil_session(s: dict[str, Any]) -> bool:
    return str(s.get("dynasty") or "").lower() in CIVIL_DYNASTIES or str(s.get("opponent_id") or "").startswith(OPP_PREFIX)


def load(path: str, *, civil_only: bool = True, reconcile: str = DEFAULT_RECONCILE) -> Dataset:
    """Load a coach.db (opened read-only). civil_only keeps CFB 27 civil-dynasty sessions (Utah).

    reconcile="v1.0" (default) is the frozen CFB27-P3-EVAL v1.0 game reconciliation, byte-for-byte unchanged;
    reconcile="v1.1" applies the v1.1 amendment (explicit finals, quarter/score continuity, empty sessions)."""
    if reconcile not in RECONCILE_VERSIONS:
        raise ValueError(f"reconcile must be one of {RECONCILE_VERSIONS}, got {reconcile!r}")
    con = connect_ro(path)
    kb = kbm.load()
    sessions = {r["session_id"]: dict(r) for r in con.execute("SELECT * FROM game_sessions")}
    if civil_only:
        sessions = {k: v for k, v in sessions.items() if is_civil_session(v)}
    snaps = [dict(r) for r in con.execute("SELECT * FROM snaps WHERE session_id IS NOT NULL ORDER BY session_id, snap_seq")]
    marks = _execution_marks(con)
    con.close()
    snaps = [r for r in snaps if r["session_id"] in sessions]
    boundaries: list[dict[str, Any]] = []
    finals: dict[str, dict[str, Any]] = {}
    empties: list[str] = []
    if reconcile == "v1.0":
        game_of, merges = reconcile_games(sessions, snaps)
    else:
        game_of, merges, boundaries, finals, empties = reconcile_games_v11(sessions, snaps)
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
        if reconcile != "v1.0":
            fz = finals[g]
            games[-1].update(result=fz["result"], score=fz["score"], final_source=fz["source"],
                             final_session=fz["session"], final_superseded=fz.get("superseded"),
                             final_candidate=fz.get("candidate"))
    if reconcile == "v1.0":
        notes = [f"merged split session {b} into game {game_of[a]} (same opponent; restarted within {RESUME_GAP_S}s, "
                 f"or within {MERGE_GAP_MIN} min with the score carried over)" for a, b in merges]
    else:
        notes = [f"v1.1: {b['decision']} {b['prev']} -> {b['next']}: {'; '.join(b['reasons'])}" for b in boundaries]
        notes += [f"v1.1: empty session {e} (no snaps) is not a game" for e in empties]
    return Dataset(obs, sessions, games, game_of, merges, notes, reconcile, boundaries, empties)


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
