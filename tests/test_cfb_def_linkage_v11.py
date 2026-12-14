"""CFB27-DEF-P1-EVAL v1.1 clarification: snap-level linkage (primary), decision-level (retained), unlinked audit,
prospective cutoff, and v1.0 untouched. Synthetic temp DB only."""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cfb_coach.cfb_def_bayes import PROTOCOL_ID
from cfb_coach.cfb_def_bayes import linkage as lk
from cfb_coach.cfb_def_bayes import telemetry as tm
from cfb_coach.db import CoachDB

ROOT = Path(__file__).resolve().parents[1]
T = datetime(2026, 12, 21, 1, 0, tzinfo=timezone.utc)
FULL = {"live_p_d0": 0.6, "live_p_d1": 0.6, "live_p_d2": 0.6, "live_p_d3": 0.6, "live_p_d4": 0.6, "live_p_d4_lo": 0.4,
        "live_p_d4_hi": 0.8, "live_p_d5": 0.6}


def _dec(db, sid, sec, sit, **over):
    rec = {"ts": (T + timedelta(seconds=sec)).isoformat(), "session_id": sid, "mode": "shadow", "protocol_id": PROTOCOL_ID,
           "down": sit[0], "distance": sit[1], "yardline": sit[2], "live_call_id": "cfb_match_cover3", **FULL}
    rec.update(over)
    return tm.log_decision(db.conn, rec)


def _snap(db, sid, sec, side, sit, result):
    cur = db.conn.execute("INSERT INTO snaps (ts, opponent_id, side, down, distance, yardline, result, session_id, snap_seq,"
                          " score_for, score_against) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                          ((T + timedelta(seconds=sec)).isoformat(), "cfb27civ_x", side, *sit, result, sid, sec, 0, 0))
    db.conn.commit()
    return cur.lastrowid


def _game(tmp_path, start):
    db = CoachDB(tmp_path / "d.db")
    tm.ensure_schema(db.conn)
    sid = "dg1"
    db.conn.execute("INSERT INTO game_sessions (session_id, opponent_id, dynasty, started_ts) VALUES (?,?,?,?)",
                    (sid, "cfb27civ_x", "civil", start.isoformat()))
    _dec(db, sid, 0, (1, 10, 25))
    _snap(db, sid, 10, "defense", (1, 10, 25), "+4")                 # S1 ok
    _dec(db, sid, 11, (2, 5, 30))                                     # superseded (situation change)
    _dec(db, sid, 15, (1, 10, 40))
    _snap(db, sid, 25, "defense", (1, 10, 40), "+3")                 # S2 ok
    _dec(db, sid, 26, (1, 10, 45))
    _dec(db, sid, 30, (1, 10, 45), live_call_id="cfb_match_palms")    # same-situation re-issue
    _snap(db, sid, 40, "defense", (1, 10, 45), "int")                # S3 not unique
    _dec(db, sid, 41, (1, 10, 50))                                    # cancelled: possession ended
    _snap(db, sid, 60, "offense", (1, 10, 30), "+5")
    _dec(db, sid, 70, (2, 6, 40))                                     # next defensive snap differs: potential missing
    _snap(db, sid, 80, "defense", (3, 2, 30), "+2")                  # S4 no forecast
    _dec(db, sid, 81, (1, 10, 20), live_p_d5=None)                    # incomplete
    _snap(db, sid, 90, "defense", (1, 10, 20), "+1")                 # S5 incomplete forecast
    _dec(db, sid, 91, (2, 9, 21))                                     # post-final
    tm.reconcile(db.conn, sid)
    return db, sid


def test_snap_level_metric_and_reasons(tmp_path):
    db, sid = _game(tmp_path, T)
    sl = lk.snap_linkage(db.conn, sid)
    assert (sl["eligible"], sl["linked"]) == (5, 2)
    reasons = sorted(f["reason"] for f in sl["fails"])
    assert reasons == ["ambiguous_reissued_forecast", "incomplete_forecast", "no_linked_forecast"]


def test_decision_level_metric_retained_unchanged(tmp_path):
    db, sid = _game(tmp_path, T)
    assert lk.decision_linkage(db.conn, sid) == tm.link_rate(db.conn, sid)
    d = tm.link_rate(db.conn, sid)
    assert (d["decisions"], d["linked"]) == (9, 4)


def test_unlinked_decisions_are_all_classified(tmp_path):
    db, sid = _game(tmp_path, T)
    au = lk.audit_unlinked(db.conn, sid)
    cats = [a["category"] for a in au]
    assert cats == ["superseded_situation_change", "superseded_duplicate", "cancelled_possession_end",
                    "potential_missing_gameplay", "post_final"]
    assert set(cats) <= set(lk.CATEGORIES)


def test_validity_rules():
    good = {"mode": "shadow", "error": None, "protocol_id": PROTOCOL_ID, "live_call_id": "c", **FULL}
    assert lk.complete(good) and lk.valid(good)
    assert not lk.valid({**good, "live_p_d4_lo": 0.7})          # lo > p
    assert not lk.valid({**good, "mode": "active"})
    assert not lk.complete({**good, "live_p_d3": 1.0})
    assert not lk.complete({**good, "live_call_id": None})


def test_prospective_cutoff_classification(tmp_path):
    cut = datetime.fromisoformat(lk.DEF_V11_EFFECTIVE_UTC)
    db, sid = _game(tmp_path, cut - timedelta(minutes=1))
    r = lk.report(db.conn, sid)
    assert not r["prospective_v11"] and r["evidence_class"].startswith("v1.0")
    db.conn.execute("UPDATE game_sessions SET started_ts=? WHERE session_id=?", (cut.isoformat(), sid))
    assert lk.report(db.conn, sid)["prospective_v11"]


def test_v10_defensive_protocol_untouched_and_amendment_separate():
    v10 = (ROOT / "docs" / "cfb27_def_phase1_eval_protocol.md").read_bytes()
    assert hashlib.sha256(v10).hexdigest() == "a32024ecfb6b0510a267b549ea867a761153af511539c5b8b90a033ba9793cbb"
    amd = (ROOT / "docs" / "cfb27_def_phase1_eval_protocol_v1_1_amendment.md").read_text()
    assert lk.PROTOCOL_V11_ID in amd and lk.DEF_V11_EFFECTIVE_UTC in amd
    assert PROTOCOL_ID != lk.PROTOCOL_V11_ID

# ------------------------------------------------------------------ post-Ryan snapshot goldens (2026-12-14)
import json as _json
import os as _os
import sqlite3 as _sqlite3

import pytest as _pytest

# DB SHA-256 -> digests computed at d60cabc (before this change) and v1.1 linkage numbers on that snapshot.
RYAN_GOLDEN = {
    "31c195e3db61b46a": {"off_v10": "d046366d111bb1859b94d76ba578d246706a754832d9d619e7e631ccb4e39374",
                         "off_v11": "836b6ba91df46b9a25df80d30094522214a2b5a5eadd8f10b48f328198e3988f",
                         "def": "17e55f149fa96c23e451f4060190b06de484d3e09d89e9fb19199c8dbaf65ce0"},
}
RYAN_SNAP = _os.environ.get("CFB27_RYAN_SNAPSHOT", "")


@_pytest.mark.skipif(not RYAN_SNAP, reason="set CFB27_RYAN_SNAPSHOT to the post-Ryan coach.db snapshot copy")
def test_ryan_snapshot_v10_reproduces_and_v11_linkage_numbers():
    from tests.test_cfb_bayes_reconcile_v11 import _def_digest
    from cfb_coach.cfb_bayes import data as odm
    sha = hashlib.sha256(Path(RYAN_SNAP).read_bytes()).hexdigest()[:16]
    g = RYAN_GOLDEN[sha]

    def off(rec):
        ds = odm.load(RYAN_SNAP, reconcile=rec)
        payload = {"games": ds.games, "merges": [list(m) for m in ds.merges], "notes": ds.notes,
                   "obs": [(o["snap_id"], o["session_id"], o["game_id"]) for o in ds.obs],
                   "obs_full": hashlib.sha256(_json.dumps(ds.obs, sort_keys=True, default=str).encode()).hexdigest(),
                   "sessions": ds.sessions, "session_game": ds.session_game, "n_obs": len(ds.obs)}
        return hashlib.sha256(_json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    assert off("v1.0") == g["off_v10"] and off("v1.1") == g["off_v11"] and _def_digest(RYAN_SNAP) == g["def"]
    con = _sqlite3.connect(f"file:{RYAN_SNAP}?mode=ro", uri=True)
    r = lk.report(con, "7b54a5fbad4b444c")
    assert (r["decision_level"]["decisions"], r["decision_level"]["linked"]) == (63, 49)          # v1.0: 77.8 %
    assert (r["snap_level"]["eligible"], r["snap_level"]["linked"]) == (49, 48)                    # v1.1: 98.0 %
    assert r["unlinked_by_category"] == {"cancelled_possession_end": 8, "superseded_situation_change": 4,
                                         "superseded_duplicate": 1, "post_final": 1}
    assert not r["prospective_v11"]
