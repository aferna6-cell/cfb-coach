"""Additive, backward-compatible decision telemetry (new tables only; no existing table or column changes).

cfb27_bayes_decisions: one row per offensive call while the sidecar runs. It records the live coach's pick and its
logged probability, the Bayes pick and its exact policy probability, what was SHOWN, the full candidate set with
probabilities, the situation (down, distance, field position, score, quarter, clock, drive), opponent / CPU
difficulty / season / roster / game + code version, an OPTIONAL pre-snap shell, and — once the live page logs the
snap — what was actually executed, how that was established, and the outcome (yards, turnover, sack, TD, bucket,
success, drive outcome).

execution_status: confirmed (explicitly verified, no standing attestation) | override (executed setup differs from
the shown one) | attested_default (equal to the shown setup only because the standing attestation was on — NOT an
independent confirmation) | unknown.

Phase 3 (additive columns on this Phase 2 table only, added in place on older DBs):
  execution_source     per_snap_confirm | per_snap_override | standing_attestation | none — HOW the executed play
                       was established (written by the live page the moment the result is logged)
  execution_confirmed  1 only when Aidan explicitly told us what ran on this snap (confirm or override); 0 otherwise
  override_flag        1 when he flagged that he ran something other than the shown call (audible / changed play)
  executed_formation / executed_play  what he said he ran on an override (free text or the quick picker)
  presnap_shell        OPTIONAL safety shell he saw before the snap: one_high | two_high | zero_high | NULL (never
                       guessed, never imputed from the outcome); presnap_shell_source = user_chip | NULL
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from cfb_coach.cfb_bayes import outcomes as oc

DECISIONS_DDL = """
CREATE TABLE IF NOT EXISTS cfb27_bayes_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    session_id TEXT, opponent_id TEXT, game_type TEXT, side TEXT,
    mode TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 0,
    engine_version TEXT, code_version TEXT, game_version TEXT, season TEXT, roster_context TEXT,
    cpu_difficulty TEXT, team TEXT,
    down INTEGER, distance INTEGER, yardline INTEGER, quarter INTEGER, score_us INTEGER, score_them INTEGER,
    game_clock TEXT, drive_id TEXT, shell_observed TEXT,
    live_variant_id TEXT, live_propensity REAL,
    bayes_variant_id TEXT, bayes_propensity REAL, bayes_prob_of_live REAL,
    shown_variant_id TEXT, shown_propensity REAL,
    candidates_json TEXT, policy_json TEXT, latency_ms REAL, error TEXT,
    snap_id INTEGER, executed_variant_id TEXT, execution_status TEXT,
    result_kind TEXT, yards INTEGER, turnover INTEGER, sack INTEGER, touchdown INTEGER, success INTEGER,
    outcome_bucket TEXT, drive_outcome TEXT, reconciled_ts TEXT
);
CREATE INDEX IF NOT EXISTS idx_cfb27_bayes_decisions_session ON cfb27_bayes_decisions(session_id);
CREATE TABLE IF NOT EXISTS cfb27_bayes_experiments (
    exp_id TEXT PRIMARY KEY, created_ts TEXT NOT NULL, updated_ts TEXT NOT NULL, status TEXT NOT NULL,
    spec_json TEXT NOT NULL
);
"""

PHASE3_COLUMNS = {
    "execution_source": "TEXT", "execution_confirmed": "INTEGER", "override_flag": "INTEGER",
    "executed_formation": "TEXT", "executed_play": "TEXT", "presnap_shell": "TEXT", "presnap_shell_source": "TEXT",
}
SHELLS = ("one_high", "two_high", "zero_high")
EXEC_SOURCES = ("per_snap_confirm", "per_snap_override", "standing_attestation", "none")

SLACK = timedelta(seconds=5)
COLUMNS = ("ts", "session_id", "opponent_id", "game_type", "side", "mode", "active", "engine_version", "code_version",
           "game_version", "season", "roster_context", "cpu_difficulty", "team", "down", "distance", "yardline",
           "quarter", "score_us", "score_them", "game_clock", "drive_id", "shell_observed", "live_variant_id",
           "live_propensity", "bayes_variant_id", "bayes_propensity", "bayes_prob_of_live", "shown_variant_id",
           "shown_propensity", "candidates_json", "policy_json", "latency_ms", "error")


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_schema(conn: Any) -> None:
    conn.executescript(DECISIONS_DDL)
    have = {r[1] for r in conn.execute("PRAGMA table_info(cfb27_bayes_decisions)").fetchall()}
    for col, typ in PHASE3_COLUMNS.items():          # Phase 2 DBs: add the Phase 3 columns in place (additive)
        if col not in have:
            conn.execute(f"ALTER TABLE cfb27_bayes_decisions ADD COLUMN {col} {typ}")
    conn.commit()


def normalize_shell(raw: Any) -> str | None:
    """'1-High' / '1hi' / 'one_high' -> one_high … ; anything else (incl. 'unknown', 'skip', '') -> None."""
    s = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not s:
        return None
    table = {"one_high": ("one_high", "1_high", "1high", "1hi", "1h", "single_high", "mofc"),
             "two_high": ("two_high", "2_high", "2high", "2hi", "2h", "mofo"),
             "zero_high": ("zero_high", "0_high", "0high", "0hi", "0h", "no_safety")}
    for k, alts in table.items():
        if s in alts:
            return k
    return None


def mark_execution(conn: Any, decision_id: int, *, source: str, executed_variant_id: str | None,
                   executed_formation: str | None = None, executed_play: str | None = None,
                   presnap_shell: str | None = None) -> None:
    """How the executed play was established for one decision (written when the result is logged)."""
    if source not in EXEC_SOURCES:
        raise ValueError(f"execution source must be one of {EXEC_SOURCES}")
    shell = normalize_shell(presnap_shell)
    conn.execute("UPDATE cfb27_bayes_decisions SET execution_source=?, execution_confirmed=?, override_flag=?,"
                 " executed_variant_id=COALESCE(?, executed_variant_id), executed_formation=?, executed_play=?,"
                 " presnap_shell=?, presnap_shell_source=? WHERE id=?",
                 (source, int(source in ("per_snap_confirm", "per_snap_override")), int(source == "per_snap_override"),
                  executed_variant_id, executed_formation, executed_play, shell, "user_chip" if shell else None,
                  decision_id))
    conn.commit()


def _shown_fp(shown: str | None) -> tuple[str, str] | None:
    from cfb_coach.cfb_bayes import kb as kbm
    s = kbm.load().get(shown) if shown else None
    return (s.formation, s.base_play) if s else None


def resolve_setup(formation: str | None, play: str | None, setup_id: str | None = None) -> str | None:
    """Exact book setup for an override: the picked setup id, else the ONE setup of that formation + play.
    None when it is ambiguous (several setups) or not in the book — never guessed."""
    from cfb_coach.cfb_bayes import kb as kbm
    kb = kbm.load()
    if setup_id and kb.get(setup_id):
        return setup_id
    f, p = (formation or "").strip().lower(), (play or "").strip().lower()
    if not f or not p:
        return None
    hits = [s.setup_id for s in kb.setups.values() if s.formation.lower() == f and s.base_play.lower() == p]
    return hits[0] if len(hits) == 1 else None


def log_decision(conn: Any, rec: dict[str, Any]) -> int:
    rec = dict(rec)
    rec.setdefault("ts", now_utc())
    for k in ("candidates_json", "policy_json"):
        if k in rec and not isinstance(rec[k], (str, type(None))):
            rec[k] = json.dumps(rec[k], default=str, separators=(",", ":"))
    cols = [c for c in COLUMNS if c in rec]
    cur = conn.execute(f"INSERT INTO cfb27_bayes_decisions ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                       [rec[c] for c in cols])
    conn.commit()
    return int(cur.lastrowid)


def live_propensity(sv: dict[str, Any]) -> float | None:
    """Probability the live coach's seeded mix gave its own pick (family draw x pool draw x sibling draw).
    None when the trace does not carry enough to compute it (never guessed)."""
    m = (sv or {}).get("mix") or {}
    vid = (sv or {}).get("variant_id")
    pool = m.get("pool") if isinstance(m, dict) else None
    if not pool:
        return None
    sib = m.get("sibling_mix") or {}
    drawn = sib.get("play_drawn") or vid
    pw = {k: float(w) for k, w in pool}
    if drawn not in pw or sum(pw.values()) <= 0:
        return None
    p = pw[drawn] / sum(pw.values())
    if sib.get("pool"):
        sw = {k: float(w) for k, w in sib["pool"]}
        if vid not in sw:
            return None
        p *= sw[vid] / sum(sw.values())
    fam = m.get("family")
    if fam and m.get("p_run") is not None:
        p *= float(m["p_run"]) if fam == "run" else 1 - float(m["p_run"])
    return p


def _dt(s: Any) -> datetime | None:
    try:
        d = datetime.fromisoformat(str(s))
    except (TypeError, ValueError):
        return None
    return d if d.tzinfo else d.astimezone(timezone.utc)


def _drive_outcome(snaps: list[dict[str, Any]], drive_id: Any, idx: int) -> str | None:
    if not drive_id:
        return None
    rows = [r for r in snaps if r["drive_id"] == drive_id and r["side"] == "offense"]
    later_other = any(r["drive_id"] != drive_id for r in snaps[idx + 1:])
    if not rows:
        return None
    last = rows[-1]
    k = oc.kind_of(last["result"])
    if k == "td":
        return "td"
    if k in ("int", "fumble"):
        return "turnover"
    if not later_other:
        return None                       # drive still open
    if last["down"] == 4 and oc.success_of(k, last["yards"], last["down"], last["distance"]) == 0:
        return "downs"
    return "ended_other"                  # punt / FG / half are not logged by the live page


def reconcile(conn: Any, session_id: str | None, *, attestation: bool) -> list[dict[str, Any]]:
    """Attach logged snaps to pending decisions of this session. Returns new labelled observations."""
    if not session_id:
        return []
    ensure_schema(conn)
    dec = conn.execute("SELECT id, ts, shown_variant_id, snap_id, execution_source, executed_variant_id, presnap_shell "
                       "FROM cfb27_bayes_decisions WHERE session_id = ? AND side = 'offense' AND error IS NULL "
                       "ORDER BY id", (session_id,)).fetchall()
    if not dec:
        return []
    snaps = [dict(zip([c[0] for c in cur.description], r)) for cur in
             [conn.execute("SELECT * FROM snaps WHERE session_id = ? ORDER BY snap_seq, id", (session_id,))] for r in cur.fetchall()]
    used = {r[3] for r in dec if r[3] is not None}
    out = []
    for i, (did, ts, shown, sid, src, pre_exv, shell) in enumerate(dec):
        if sid is not None:
            continue
        t0 = _dt(ts)
        t1 = _dt(dec[i + 1][1]) if i + 1 < len(dec) else None
        pick = None
        for j, s in enumerate(snaps):
            st = _dt(s["ts"])
            if s["side"] != "offense" or s["id"] in used or st is None or t0 is None or st < t0 - SLACK:
                continue
            if t1 is not None and st >= t1:
                break
            pick = (j, s)
            break
        if pick is None:
            continue
        j, s = pick
        used.add(s["id"])
        ex = s.get("executed_adjustment_id") or ""
        exv = ex[len("scheme:"):] if (s.get("executed_status") == "identified" and ex.startswith("scheme:")) else None
        if src == "per_snap_override":            # Phase 3: Aidan flagged a different play on this snap
            exv, status = pre_exv, "override"
            if exv == shown:                       # he picked the shown setup after all = an explicit confirmation
                status = "confirmed"
        elif src == "per_snap_confirm":
            exv, status = shown, "confirmed"
        elif src == "standing_attestation":
            exv, status = shown, "attested_default"
        else:                                      # no Phase 3 mark (older page / CLI): Phase 2 rule + play mismatch
            fp = _shown_fp(shown)
            said = (s.get("executed_formation"), s.get("executed_play"))
            mismatch = bool(s.get("executed_status") == "identified" and fp and all(said)
                            and (str(said[0]).lower(), str(said[1]).lower()) != (fp[0].lower(), fp[1].lower()))
            if mismatch:
                exv, status = resolve_setup(*said), "override"
            elif exv is None:
                status = "unknown"
            elif exv != shown:
                status = "override"
            else:
                status = "attested_default" if attestation else ("confirmed" if s.get("executed_verification") == "verified" else "unknown")
        k = oc.kind_of(s["result"])
        y = s["yards"] if s["yards"] is not None else (0 if k in ("incomplete", "stop") else None)
        succ = oc.success_of(k, y, s["down"], s["distance"])
        b = oc.bucket_of(k, y)
        conn.execute("UPDATE cfb27_bayes_decisions SET snap_id=?, executed_variant_id=?, execution_status=?, result_kind=?,"
                     " yards=?, turnover=?, sack=?, touchdown=?, success=?, outcome_bucket=?, drive_outcome=?, reconciled_ts=?"
                     " WHERE id=?", (s["id"], exv, status, k, y, int(k in ("int", "fumble")), int(k == "sack"),
                                     int(k == "td"), succ, b, _drive_outcome(snaps, s.get("drive_id"), j), now_utc(), did))
        out.append({"setup_id": exv, "success": succ, "bucket": b, "yards": y, "down": s["down"],
                    "distance": s["distance"], "yardline": s["yardline"], "quarter": s["quarter"],
                    "score_us": s.get("score_for"), "score_them": s.get("score_against"),
                    "opponent_id": s["opponent_id"], "env": "cpu" if s["opponent_id"] == "cpu" else "human",
                    "formation": s["formation"], "play": s["play"], "decision_id": did, "execution_status": status,
                    "shell": shell, "snap_id": s["id"]})
    conn.commit()
    return out


def save_queue(conn: Any, queue: dict[str, Any]) -> None:
    ensure_schema(conn)
    now = now_utc()
    for it in queue.get("items", []):
        conn.execute("INSERT INTO cfb27_bayes_experiments (exp_id, created_ts, updated_ts, status, spec_json) VALUES (?,?,?,?,?)"
                     " ON CONFLICT(exp_id) DO UPDATE SET updated_ts=excluded.updated_ts, status=excluded.status,"
                     " spec_json=excluded.spec_json", (it["exp_id"], it.get("created_ts") or now, now, it.get("status", "active"),
                                                      json.dumps(it, default=str)))
    conn.commit()


def load_queue(conn: Any) -> dict[str, Any] | None:
    try:
        rows = conn.execute("SELECT spec_json FROM cfb27_bayes_experiments ORDER BY exp_id").fetchall()
    except Exception:  # noqa: BLE001 — table absent on an old DB
        return None
    return {"items": [json.loads(r[0]) for r in rows]} if rows else None
