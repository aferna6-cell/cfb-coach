"""CPU-lab experiment tracking v2 (CFB27-P3-EVAL v1.2 lab amendment, policy "cpu-lab v2").

Fixes the five tracking defects of docs/cfb27_cpu_lab_experiment_audit.md without touching the engine, priors,
hyperparameters, the CpuLabPolicy draw (beta, floors, queue mix), build_queue's item generation or the STOP numbers:

1. cumulative per-arm progress across sessions (recomputed from the DB, never from this session only);
2. stopping decisions persist: a stopped experiment stays stopped across every queue rebuild (append-only history);
3. situation-claim items count an observation toward their budget only when the snap is in the claimed situation;
4. stable experiment ids: exp_key = "x" + sha1(type | title)[:10] (the title names the formation / play / claim tag;
   the arm set of one experiment may evolve between rebuilds, so per-arm counts are kept per (exp_key, setup));
5. historical observations, pre-amendment lab observations (lab_v1) and newly randomized v2 lab observations
   (lab_v2) are counted separately; only lab_v2 randomized snaps feed the budget rule.

Additive tables only (nothing existing is altered):
  cfb27_lab_experiments        one row per stable experiment: first/last seen, current status, stop reason
  cfb27_lab_experiment_events  append-only history (registered / seen / stopped)
  cfb27_lab_arm_progress       derived per-(experiment, arm) counts (recomputable; upserted)
Game counts use the v1.1 session reconciliation (empty sessions are not games; genuine restarts merge).
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Iterable

from cfb_coach.cfb_bayes import experiments as ex

LAB_POLICY_VERSION = "cpu-lab v2"
LAB_PROTOCOL_ID = "CFB27-P3-EVAL v1.2 (CPU-lab tracking amendment)"
TRACKING_VERSIONS = ("v1", "v2")
DEFAULT_TRACKING = "v2"
# v1.2 lab sequence = cpu-lab games after this instant whose decisions carry lab_tracking "v2" (deployment time).
LAB_V12_EFFECTIVE_UTC = "2026-12-14T17:00:00+00:00"

DDL = """
CREATE TABLE IF NOT EXISTS cfb27_lab_experiments (
    exp_key TEXT PRIMARY KEY, type TEXT NOT NULL, title TEXT NOT NULL, situation_json TEXT,
    first_seen_ts TEXT NOT NULL, first_seen_session TEXT, last_seen_ts TEXT, last_seen_session TEXT,
    status TEXT NOT NULL, stop_reason TEXT, stopped_ts TEXT, stopped_session TEXT,
    policy_version TEXT NOT NULL, spec_json TEXT
);
CREATE TABLE IF NOT EXISTS cfb27_lab_experiment_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, exp_key TEXT NOT NULL, session_id TEXT,
    event TEXT NOT NULL, status TEXT, detail_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_cfb27_lab_experiment_events_key ON cfb27_lab_experiment_events(exp_key);
CREATE TABLE IF NOT EXISTS cfb27_lab_arm_progress (
    exp_key TEXT NOT NULL, setup_id TEXT NOT NULL, updated_ts TEXT NOT NULL,
    historical_n INTEGER NOT NULL DEFAULT 0, historical_in_sit_n INTEGER NOT NULL DEFAULT 0,
    lab_v1_n INTEGER NOT NULL DEFAULT 0, lab_v1_in_sit_n INTEGER NOT NULL DEFAULT 0,
    lab_v2_n INTEGER NOT NULL DEFAULT 0, lab_v2_in_sit_n INTEGER NOT NULL DEFAULT 0,
    lab_nonrandom_n INTEGER NOT NULL DEFAULT 0, lab_v2_games INTEGER NOT NULL DEFAULT 0,
    counted_n INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (exp_key, setup_id)
);
"""
CLAIM_TYPE = "ebook_situation_claim"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_schema(conn: Any) -> None:
    conn.executescript(DDL)
    conn.commit()


def exp_key(item: dict[str, Any]) -> str:
    raw = f"{item.get('type')}|{item.get('title')}"
    return "x" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


def in_situation(flt: dict[str, Any] | None, down: Any, distance: Any, yardline: Any) -> bool:
    """Same filter build_queue uses for ebook situation claims; {'any': True} / no filter = every snap."""
    if not flt or flt.get("any"):
        return True
    if "dd_band" in flt:
        return False
    if down is None or distance is None or yardline is None:
        return False
    d, x, y = int(down), float(distance), float(yardline)
    return ((not flt.get("down") or d in flt["down"]) and x >= flt.get("distance_min", -99)
            and x <= flt.get("distance_max", 999) and y >= flt.get("yardline_min", -99) and y <= flt.get("yardline_max", 999))


def _policy_tag(policy_json: Any) -> str:
    try:
        pj = json.loads(policy_json) if isinstance(policy_json, str) else (policy_json or {})
    except (TypeError, ValueError):
        pj = {}
    return "v2" if pj.get("lab_tracking") == "v2" else "v1"


def lab_observations(conn: Any) -> list[dict[str, Any]]:
    """Every linked cpu-lab offensive decision with the snap's own situation.

    kind: lab_v2 (randomized under policy v2: shown by the policy and executed as shown), lab_v1 (same, logged
    before the amendment), nonrandom (live call kept, override, or executed setup unknown — not a randomized arm)."""
    try:
        rows = conn.execute(
            "SELECT d.id, d.session_id, d.active, d.shown_variant_id, d.executed_variant_id, d.policy_json, d.snap_id,"
            " s.down, s.distance, s.yardline, d.success FROM cfb27_bayes_decisions d JOIN snaps s ON s.id = d.snap_id"
            " WHERE d.mode = 'cpu-lab' AND d.side = 'offense' AND d.error IS NULL AND d.snap_id IS NOT NULL"
            " ORDER BY d.id").fetchall()
    except Exception:  # noqa: BLE001 — table absent on an old DB
        return []
    out = []
    for r in rows:
        did, sid, active, shown, exv, pj, snap, down, dist, yl, succ = tuple(r)
        tag = _policy_tag(pj)
        randomized = bool(active) and exv is not None and exv == shown
        out.append({"decision_id": did, "session_id": sid, "snap_id": snap, "setup_id": exv or shown,
                    "kind": (f"lab_{tag}" if randomized else "nonrandom"), "down": down, "distance": dist,
                    "yardline": yl, "success": succ})
    return out


def count_progress(items: Iterable[dict[str, Any]], hist_obs: Iterable[dict[str, Any]], lab_obs: list[dict[str, Any]],
                   game_of: dict[str, str] | None = None) -> dict[str, dict[str, dict[str, int]]]:
    """Per experiment key -> per arm -> separated counts. counted_n (the budget count) = lab_v2 randomized snaps,
    in the claimed situation only for situation-claim items."""
    game_of = game_of or {}
    lab_snaps = {o["snap_id"] for o in lab_obs}
    hist_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in hist_obs:
        if o.get("setup_id") and o.get("snap_id") not in lab_snaps:
            hist_by_arm[o["setup_id"]].append(o)
    lab_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in lab_obs:
        if o.get("setup_id"):
            lab_by_arm[o["setup_id"]].append(o)
    out: dict[str, dict[str, dict[str, int]]] = {}
    for it in items:
        if not it.get("arms"):
            continue
        key = it.get("exp_key") or exp_key(it)
        claim = it.get("type") == CLAIM_TYPE
        flt = it.get("situation") if claim else None
        per = {}
        for a in it["arms"]:
            sid = a["setup_id"]
            c = {"historical_n": 0, "historical_in_sit_n": 0, "lab_v1_n": 0, "lab_v1_in_sit_n": 0, "lab_v2_n": 0,
                 "lab_v2_in_sit_n": 0, "lab_nonrandom_n": 0, "lab_v2_games": 0, "counted_n": 0}
            for o in hist_by_arm.get(sid, []):
                c["historical_n"] += 1
                c["historical_in_sit_n"] += int(in_situation(flt, o.get("down"), o.get("distance"), o.get("yardline")))
            games = set()
            for o in lab_by_arm.get(sid, []):
                ins = in_situation(flt, o.get("down"), o.get("distance"), o.get("yardline"))
                if o["kind"] == "nonrandom":
                    c["lab_nonrandom_n"] += 1
                    continue
                v = o["kind"][4:]
                c[f"lab_{v}_n"] += 1
                c[f"lab_{v}_in_sit_n"] += int(ins)
                if v == "v2" and ins:
                    c["counted_n"] += 1
                    games.add(game_of.get(o["session_id"], f"live:{o['session_id']}"))
            c["lab_v2_games"] = len(games)
            per[sid] = c
        out[key] = per
    return out


def stop_check(item: dict[str, Any], engine: Any, counts: dict[str, dict[str, int]]) -> str | None:
    """The unchanged STOP rules (P(best) 0.95, every arm's 90% width <= 0.20, >= 20 snaps per arm), with the budget
    counted cumulatively (lab_v2, claimed situation only for claims). Returns a stop reason or None."""
    if not item.get("arms"):
        return None
    arms = [ex._arm(engine, a["setup_id"]) for a in item["arms"]]
    pb = ex.p_best(arms) if len(arms) > 1 else {}
    widths = [a["ci90"][1] - a["ci90"][0] for a in arms]
    n = [counts.get(a["setup_id"], {}).get("counted_n", 0) for a in arms]
    if pb and max(pb.values()) >= ex.STOP["p_best"]:
        return f"P(best) {max(pb.values()):.2f} >= {ex.STOP['p_best']}"
    if widths and max(widths) <= ex.STOP["ci90_width"]:
        return "every arm's 90% interval is narrow enough"
    if n and min(n) >= ex.STOP["max_snaps_per_arm"]:
        return "max snaps per arm reached (cumulative, inconclusive: report, do not keep testing)"
    return None


def _event(conn: Any, key: str, session_id: str | None, event: str, status: str | None, detail: Any = None) -> None:
    conn.execute("INSERT INTO cfb27_lab_experiment_events (ts, exp_key, session_id, event, status, detail_json)"
                 " VALUES (?,?,?,?,?,?)", (now_utc(), key, session_id, event, status,
                                          None if detail is None else json.dumps(detail, default=str)))


def stored_status(conn: Any) -> dict[str, dict[str, Any]]:
    ensure_schema(conn)
    rows = conn.execute("SELECT exp_key, status, stop_reason, stopped_ts FROM cfb27_lab_experiments").fetchall()
    return {r[0]: {"status": r[1], "stop_reason": r[2], "stopped_ts": r[3]} for r in rows}


def register(conn: Any, queue: dict[str, Any], session_id: str | None) -> dict[str, Any]:
    """Give every rebuilt item its stable key, apply persisted stops (stopped stays stopped), upsert, log events."""
    ensure_schema(conn)
    prev = stored_status(conn)
    now = now_utc()
    for it in queue.get("items", []):
        key = exp_key(it)
        it["exp_rank"] = it.get("exp_id")
        it["exp_id"] = it["exp_key"] = key
        it["policy_version"] = LAB_POLICY_VERSION
        p = prev.get(key)
        if p is not None and p["status"] == "done":
            it["status"], it["stop_reason"] = "done", p["stop_reason"]
        if p is None:
            conn.execute("INSERT INTO cfb27_lab_experiments (exp_key, type, title, situation_json, first_seen_ts,"
                         " first_seen_session, last_seen_ts, last_seen_session, status, stop_reason, policy_version,"
                         " spec_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                         (key, it.get("type"), it.get("title"), json.dumps(it.get("situation"), default=str), now,
                          session_id, now, session_id, it.get("status", "active"), it.get("stop_reason"),
                          LAB_POLICY_VERSION, json.dumps(it, default=str)))
            _event(conn, key, session_id, "registered", it.get("status", "active"))
        else:
            conn.execute("UPDATE cfb27_lab_experiments SET last_seen_ts=?, last_seen_session=?, spec_json=?,"
                         " status=CASE WHEN status='done' THEN 'done' ELSE ? END WHERE exp_key=?",
                         (now, session_id, json.dumps(it, default=str), it.get("status", "active"), key))
            _event(conn, key, session_id, "seen", it.get("status", "active"))
    conn.commit()
    return queue


def persist_stop(conn: Any, key: str, reason: str, session_id: str | None, counts: Any = None) -> None:
    cur = conn.execute("UPDATE cfb27_lab_experiments SET status='done', stop_reason=?, stopped_ts=?, stopped_session=?"
                       " WHERE exp_key=? AND status != 'done'", (reason, now_utc(), session_id, key))
    if cur.rowcount:
        _event(conn, key, session_id, "stopped", "done", {"reason": reason, "counts": counts})
    conn.commit()


def save_progress(conn: Any, progress: dict[str, dict[str, dict[str, int]]]) -> None:
    now = now_utc()
    cols = ("historical_n", "historical_in_sit_n", "lab_v1_n", "lab_v1_in_sit_n", "lab_v2_n", "lab_v2_in_sit_n",
            "lab_nonrandom_n", "lab_v2_games", "counted_n")
    for key, per in progress.items():
        for sid, c in per.items():
            conn.execute(f"INSERT INTO cfb27_lab_arm_progress (exp_key, setup_id, updated_ts, {', '.join(cols)})"
                         f" VALUES (?,?,?,{', '.join('?' * len(cols))}) ON CONFLICT(exp_key, setup_id) DO UPDATE SET"
                         " updated_ts=excluded.updated_ts, " + ", ".join(f"{k}=excluded.{k}" for k in cols),
                         (key, sid, now, *(c[k] for k in cols)))
    conn.commit()


def advance(conn: Any, queue: dict[str, Any], engine: Any, hist_obs: list[dict[str, Any]], session_id: str | None,
            game_of: dict[str, str] | None = None) -> dict[str, Any]:
    """Recount cumulative progress from the DB, apply the stopping rules, persist stops + progress."""
    lab = lab_observations(conn)
    prog = count_progress(queue.get("items", []), hist_obs, lab, game_of)
    for it in queue.get("items", []):
        key = it.get("exp_key") or exp_key(it)
        per = prog.get(key)
        if per is None:
            continue
        it["progress"] = {"counts": per, "counted_n": {k: v["counted_n"] for k, v in per.items()}}
        if it.get("status") != "active":
            continue
        reason = stop_check(it, engine, per)
        if reason:
            it["status"], it["stop_reason"] = "done", reason
            persist_stop(conn, key, reason, session_id, it["progress"]["counted_n"])
    save_progress(conn, prog)
    return queue


def summary(queue: dict[str, Any] | None) -> dict[str, int]:
    items = (queue or {}).get("items", [])
    return {"active": sum(1 for i in items if i.get("status") == "active" and i.get("arms")),
            "stopped": sum(1 for i in items if i.get("status") == "done"), "items": len(items)}
