"""CFB27-DEF2-NWT snap log for the future CFB27-DEF-P2-EVAL protocol.

One additive table, cfb27_def2_nwt_snaps, created lazily with CREATE TABLE IF NOT EXISTS (no migration, no change to any existing table).
It is deliberately separate from cfb27_civil_calls / cfb27_def_shadow_decisions (the 4-2-5 scheme's tables) and from the
279-snap CFB27-DEF-P1-EVAL benchmark: P2-EVAL joins on session_id and never pools with P1 rows. Logging never blocks a live call.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import Any

TABLE = "cfb27_def2_nwt_snaps"
_DDL = f"""CREATE TABLE IF NOT EXISTS {TABLE} (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL, scheme_id TEXT NOT NULL, catalog_version TEXT NOT NULL, rules_version TEXT, label TEXT NOT NULL,
  session_id TEXT, game_type TEXT, opponent_id TEXT, dynasty TEXT, team TEXT, snap_no INTEGER,
  down INTEGER, distance INTEGER, yardline INTEGER, quarter INTEGER, score_us INTEGER, score_them INTEGER,
  situation_raw TEXT, obs_json TEXT, rule_id TEXT, rule_reason TEXT, candidates_json TEXT,
  setup_id TEXT NOT NULL, formation TEXT, play TEXT, macro TEXT, card_json TEXT,
  executed_status TEXT, executed_setup_id TEXT, executed_formation TEXT, executed_play TEXT,
  standing_attested INTEGER, verify_touched INTEGER, executed_ts TEXT
)"""


def ensure_table(db: Any) -> None:
    db.conn.execute(_DDL)
    cols = {r[1] for r in db.conn.execute(f"PRAGMA table_info({TABLE})")}
    if "rules_version" not in cols:                       # tables created before rules_version existed
        db.conn.execute(f"ALTER TABLE {TABLE} ADD COLUMN rules_version TEXT")
    db.conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_session ON {TABLE}(session_id, id)")
    db.conn.commit()


def log_call(db: Any, row: dict[str, Any]) -> int | None:
    if db is None:
        return None
    try:
        row = dict(row)
        row.setdefault("ts", datetime.now().isoformat(timespec="seconds"))
        for k in ("obs_json", "candidates_json", "card_json"):
            if not isinstance(row.get(k), str):
                row[k] = json.dumps(row.get(k), default=str)
        cols = list(row)
        cur = db.conn.execute(f"INSERT INTO {TABLE} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", [row[c] for c in cols])
        db.conn.commit()
        return cur.lastrowid
    except Exception:  # noqa: BLE001 — logging never blocks a live call
        return None


def mark_execution(db: Any, session_id: str | None, **kw: Any) -> dict[str, Any] | None:
    """Attach the per-snap execution evidence (confirm / override / standing attestation) to this session's latest open call."""
    if db is None or not session_id:
        return None
    try:
        row = db.conn.execute(f"SELECT id, setup_id FROM {TABLE} WHERE session_id=? AND executed_ts IS NULL ORDER BY id DESC LIMIT 1",
                              (session_id,)).fetchone()
        if row is None:
            return None
        rid = row[0]
        status = str(kw.get("executed_status") or "unknown")
        db.conn.execute(
            f"UPDATE {TABLE} SET executed_status=?, executed_setup_id=?, executed_formation=?, executed_play=?,"
            " standing_attested=?, verify_touched=?, executed_ts=? WHERE id=?",
            (status, kw.get("executed_setup_id"), kw.get("executed_formation"), kw.get("executed_play"),
             int(bool(kw.get("standing_attested"))), int(bool(kw.get("verify_touched"))),
             datetime.now().isoformat(timespec="seconds"), rid))
        db.conn.commit()
        return {"row_id": rid, "executed_status": status}
    except Exception:  # noqa: BLE001
        return None


def eval_rows(db_path: str) -> list[dict[str, Any]]:
    """Read-only loader for P2-EVAL: this scheme's calls joined (best effort) to the snap each one closed.
    Joined by session_id + situation + shown formation/play; never touches the 4-2-5 tables."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        calls = [dict(r) for r in con.execute(f"SELECT * FROM {TABLE} ORDER BY id")]
        snaps = [dict(r) for r in con.execute("SELECT * FROM snaps WHERE side='defense' ORDER BY id")]
    finally:
        con.close()
    used: set[int] = set()
    for c in calls:
        for s in snaps:
            if s["id"] in used or s.get("session_id") != c["session_id"] or str(s.get("ts") or "") < str(c["ts"]):
                continue
            if (s.get("down"), s.get("distance")) != (c["down"], c["distance"]) or s.get("formation") != c["formation"] or s.get("play") != c["play"]:
                continue
            c["snap_id"] = s["id"]
            c["result"], c["yards"] = s.get("result"), s.get("yards")
            used.add(s["id"])
            break
    return calls
