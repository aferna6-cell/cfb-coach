"""CFB27-DEF-P1-EVAL v1.1.1 forecast-matching rule (displayed-decision link + guarded fallback), the read-only lab
boost monitor, and v1.1 / v1.0 results still reproducing. Synthetic temp DBs only."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import timedelta
from pathlib import Path

import pytest

from cfb_coach.cfb_bayes import lab_monitor as lm
from cfb_coach.cfb_def_bayes import PROTOCOL_ID
from cfb_coach.cfb_def_bayes import linkage as lk
from cfb_coach.cfb_def_bayes import telemetry as tm
from cfb_coach.cfb_def_bayes.shadow import DefBayesSidecar
from cfb_coach.cfb_scheme.live import CivilSchemeSession
from cfb_coach.db import CoachDB
from tests.test_cfb_def_bayes import _human_ctrl, _obs, db  # noqa: F401  (db is a fixture)
from tests.test_cfb_def_linkage_v11 import FULL, T, _dec, _snap

ROOT = Path(__file__).resolve().parents[1]


def _mk(tmp_path, start=None):
    d = CoachDB(tmp_path / "x.db")
    tm.ensure_schema(d.conn)
    d.conn.execute("INSERT INTO game_sessions (session_id, opponent_id, dynasty, started_ts) VALUES (?,?,?,?)",
                   ("s1", "cfb27civ_x", "civil", (start or T).isoformat()))
    return d


def test_schema_migration_is_additive_for_the_new_columns(tmp_path):
    d = CoachDB(tmp_path / "m.db")
    d.conn.executescript(tm.DDL)                       # an older table without the v1.1.1 columns
    tm.ensure_schema(d.conn)
    have = {r[1] for r in d.conn.execute(f"PRAGMA table_info({tm.TABLE})")}
    assert {"displayed_snap_id", "superseded_by", "live_p_d3"} <= have
    tm.ensure_schema(d.conn)                           # idempotent


def test_link_displayed_prefers_the_displayed_decision_and_supersedes_the_stale_one(tmp_path):
    d = _mk(tmp_path)
    a = _dec(d, "s1", 0, (1, 10, 53), live_call_id="cfb_match_cover3")
    b = _dec(d, "s1", 3, (1, 10, 53), live_call_id="h3_base_c3_cover4_quarters")      # re-issued, this one was displayed
    sn = _snap(d, "s1", 30, "defense", (1, 10, 53), "int")
    assert tm.link_displayed(d.conn, b, "s1") == sn
    assert tm.link_displayed(d.conn, a, "s1") is None                                  # snap already claimed
    tm.reconcile(d.conn, "s1")
    rows = {r["id"]: dict(r) for r in d.conn.execute(f"SELECT * FROM {tm.TABLE}")}
    assert rows[b]["snap_id"] == sn and rows[b]["displayed_snap_id"] == sn
    assert rows[a]["snap_id"] is None and rows[a]["superseded_by"] == b
    sl = lk.snap_linkage_v111(d.conn, "s1")
    assert (sl["eligible"], sl["linked"], sl["linked_by"]["direct"], sl["linked_decisions"]) == (1, 1, 1, [b])


def test_link_displayed_requires_matching_situation_and_timing(tmp_path):
    d = _mk(tmp_path)
    a = _dec(d, "s1", 0, (1, 10, 53))
    _snap(d, "s1", 30, "defense", (2, 4, 60), "+3")                                    # snap for a different situation
    assert tm.link_displayed(d.conn, a, "s1") is None
    assert d.conn.execute(f"SELECT displayed_snap_id, superseded_by FROM {tm.TABLE}").fetchone()[0:2] == (None, None)


def test_fallback_single_candidate_and_guarded_cases(tmp_path):
    d = _mk(tmp_path)
    _dec(d, "s1", 0, (1, 10, 25)); _snap(d, "s1", 10, "defense", (1, 10, 25), "+4")      # single -> linked
    _dec(d, "s1", 11, (2, 5, 30)); _dec(d, "s1", 12, (1, 10, 40))
    _snap(d, "s1", 20, "defense", (2, 5, 30), "+1")                                     # superseded by a different situation
    _dec(d, "s1", 21, (3, 9, 31), live_p_d5=None); _snap(d, "s1", 30, "defense", (3, 9, 31), "+2")  # incomplete
    _snap(d, "s1", 40, "defense", (4, 1, 20), "+2")                                     # no decision at all
    sl = lk.snap_linkage_v111(d.conn, "s1")
    assert (sl["eligible"], sl["linked"]) == (4, 1)
    assert [f["reason"] for f in sl["fails"]] == ["superseded_no_match", "incomplete_forecast", "no_linked_forecast"]


def test_fallback_reissues_execution_evidence_same_call_and_ambiguity(tmp_path):
    d = _mk(tmp_path)
    # (a) two re-issues, different calls, the snap says Cover 4 Quarters + 3 High C3/C4 -> the matching decision
    _dec(d, "s1", 0, (1, 10, 53), live_call_id="cfb_match_cover3"); _dec(d, "s1", 2, (1, 10, 53), live_call_id="h3_base_c3_cover4_quarters")
    s1 = _snap(d, "s1", 20, "defense", (1, 10, 53), "int")
    d.conn.execute("UPDATE snaps SET executed_status='identified', executed_formation='4-2-5 3 High', executed_play='Cover 4 Quarters',"
                   " executed_macro='3 High C3 / C4' WHERE id=?", (s1,))
    # (b) two re-issues of the same call, no evidence -> the latest
    _dec(d, "s1", 21, (2, 6, 40), live_call_id="cfb_match_palms"); _dec(d, "s1", 23, (2, 6, 40), live_call_id="cfb_match_palms")
    _snap(d, "s1", 40, "defense", (2, 6, 40), "+3")
    # (c) two re-issues of different calls, no execution evidence -> ambiguous, left unlinked
    _dec(d, "s1", 41, (3, 2, 30), live_call_id="cfb_match_palms"); _dec(d, "s1", 43, (3, 2, 30), live_call_id="cfb_match_cover6")
    _snap(d, "s1", 60, "defense", (3, 2, 30), "+3")
    # (d) a different executed play that matches neither candidate -> still ambiguous
    _dec(d, "s1", 61, (1, 10, 20), live_call_id="cfb_match_palms"); _dec(d, "s1", 63, (1, 10, 20), live_call_id="cfb_match_cover6")
    s4 = _snap(d, "s1", 80, "defense", (1, 10, 20), "+3")
    d.conn.execute("UPDATE snaps SET executed_status='identified', executed_formation='4-2-5 3 High', executed_play='Cover 4 Quarters',"
                   " executed_macro='3 High C3 / C4' WHERE id=?", (s4,))
    d.conn.commit()
    sl = lk.snap_linkage_v111(d.conn, "s1")
    assert sl["linked_by"] == {"direct": 0, "fallback_single": 0, "fallback_execution": 1, "fallback_same_call": 1}
    assert [f["reason"] for f in sl["fails"]] == ["ambiguous", "ambiguous"]
    ids = {r["live_call_id"]: r["id"] for r in d.conn.execute(f"SELECT id, live_call_id FROM {tm.TABLE} WHERE id IN (2, 4)")}
    assert 2 in sl["linked_decisions"] and 4 in sl["linked_decisions"]
    old = lk.snap_linkage(d.conn, "s1")                  # the v1.1 rule stays selectable and does not use the new columns
    assert old["linked"] == 0 and old["eligible"] == 4


def test_two_decisions_claiming_one_snap_is_ambiguous(tmp_path):
    d = _mk(tmp_path)
    a = _dec(d, "s1", 0, (1, 10, 25)); b = _dec(d, "s1", 1, (1, 10, 25))
    sn = _snap(d, "s1", 10, "defense", (1, 10, 25), "+4")
    d.conn.execute(f"UPDATE {tm.TABLE} SET displayed_snap_id=?", (sn,))
    d.conn.commit()
    assert [f["reason"] for f in lk.snap_linkage_v111(d.conn, "s1")["fails"]] == ["ambiguous"]


def test_report_v111_prospective_cutoff_and_audit(tmp_path):
    cut = lk._ts(lk.DEF_V111_EFFECTIVE_UTC)
    d = _mk(tmp_path, cut - timedelta(minutes=1))
    _dec(d, "s1", 0, (1, 10, 25)); _snap(d, "s1", 10, "defense", (1, 10, 25), "+4"); _dec(d, "s1", 11, (2, 6, 29))
    r = lk.report_v111(d.conn, "s1")
    assert not r["prospective_v111"] and "exploratory" in r["evidence_class"]
    assert r["unlinked_by_category"] == {"post_final": 1}
    d.conn.execute("UPDATE game_sessions SET started_ts=?", (cut.isoformat(),))
    assert lk.report_v111(d.conn, "s1")["prospective_v111"]
    assert lk.PROTOCOL_V111_ID not in (PROTOCOL_ID, lk.PROTOCOL_V11_ID)


def test_live_page_reissued_call_links_the_displayed_decision_directly(db):  # noqa: F811
    side = DefBayesSidecar(db, opponent_id="cfb27civ_a", game_type="human", obs=_obs())
    sess = CivilSchemeSession(db, "cfb27civ_a", def_bayes=side)
    ctrl = _human_ctrl(db, sess)
    assert ctrl.call_only("1&10 opp 25", side="defense")["ok"]
    assert ctrl.call_only("1&10 opp 25", side="defense")["ok"]                 # re-issued before the snap
    out = ctrl.result_and_call(outcome="+4", sit_raw="2&6 opp 29", side="defense")
    assert out["ok"]
    rows = [dict(r) for r in db.conn.execute(f"SELECT * FROM {tm.TABLE} ORDER BY id")]
    assert len(rows) == 3
    assert rows[0]["snap_id"] is None and rows[0]["superseded_by"] == rows[1]["id"]
    assert rows[1]["snap_id"] is not None and rows[1]["displayed_snap_id"] == rows[1]["snap_id"]
    sid = ctrl.session_id
    sl = lk.snap_linkage_v111(db.conn, sid)
    assert (sl["eligible"], sl["linked"], sl["linked_by"]["direct"]) == (1, 1, 1)
    assert not side.disabled and side.error is None
    # shadow only: defaults untouched
    assert side.mode == "shadow" and "SHADOW" in side.banner()


def test_amendment_doc_pins_and_older_docs_are_byte_identical():
    for name, sha in (("cfb27_def_phase1_eval_protocol.md", "a32024ecfb6b0510a267b549ea867a761153af511539c5b8b90a033ba9793cbb"),
                      ("cfb27_phase3_eval_protocol.md", "41254afe8551e18a5efa78ea88e58f3ea538212e753257667e4cf5a6e6126b25"),
                      ("cfb27_phase3_eval_protocol_v1_1_amendment.md", "3bab84b9ba809464c4d587094269a7b5d51f085693295722a2893b3dc0417f06")):
        assert hashlib.sha256((ROOT / "docs" / name).read_bytes()).hexdigest() == sha, name
    amd = (ROOT / "docs" / "cfb27_def_phase1_eval_protocol_v1_1_1_amendment.md").read_text()
    assert lk.PROTOCOL_V111_ID in amd and lk.DEF_V111_EFFECTIVE_UTC in amd


# ------------------------------------------------------------------ read-only lab boost monitor
def test_lab_monitor_counts_in_vs_off_situation_and_never_writes(tmp_path):
    from cfb_coach.cfb_bayes import telemetry as btm
    d = CoachDB(tmp_path / "lab.db")
    btm.ensure_schema(d.conn)
    spec = {"type": "ebook_situation_claim", "title": "Ebook claim: 'Short Yardage'", "status": "active",
            "situation": {"down": [2, 3, 4], "distance_max": 3}, "arms": [{"setup_id": "A"}]}
    d.conn.execute("INSERT INTO cfb27_bayes_experiments (exp_id, created_ts, updated_ts, status, spec_json) VALUES (?,?,?,?,?)",
                   ("e1", "t", "t", "active", json.dumps(spec)))
    def dec(i, shown, down, dist, mix=0.35, arms=("A",)):
        btm.log_decision(d.conn, {"ts": f"2026-12-20T15:00:{i:02d}+00:00", "session_id": "S", "opponent_id": "cpu", "game_type": "cpu",
                                  "side": "offense", "mode": "cpu-lab", "active": 1, "shown_variant_id": shown, "down": down,
                                  "distance": dist, "yardline": 40,
                                  "policy_json": {"queue_mix": mix, "queue_arms_in_play": list(arms)}})
    dec(1, "A", 3, 2); dec(2, "A", 1, 10); dec(3, "B", 1, 10); dec(4, "A", 1, 10, mix=0.0, arms=())
    d.conn.commit()
    before = d.conn.execute("SELECT COUNT(*) FROM cfb27_bayes_decisions").fetchone()[0]
    rep = lm.report(str(tmp_path / "lab.db"), game_of={"S": "G1"})
    g = rep["games"][0]
    assert (g["lab_decisions"], g["boost_on"], g["shown_in_boosted_arms"], g["shown_claim_arm"]) == (4, 3, 2, 2)
    assert (g["claim_arm_in_claimed_situation"], g["claim_arm_off_situation"]) == (1, 1)
    assert d.conn.execute("SELECT COUNT(*) FROM cfb27_bayes_decisions").fetchone()[0] == before
    src = (ROOT / "cfb_coach" / "cfb_bayes" / "lab_monitor.py").read_text()
    assert "mode=ro" in src and "INSERT" not in src and "UPDATE" not in src


def test_cpu_lab_policy_and_stop_constants_unchanged():
    from cfb_coach.cfb_bayes import experiments as ex
    from cfb_coach.cfb_bayes.policy import CpuLabPolicy
    p = CpuLabPolicy()
    assert (p.beta, p.floor, p.tight_floor, p.draws, p.queue_mix) == (0.5, 0.6, 0.2, 400, 0.35)
    assert ex.STOP == {"max_snaps_per_arm": 20, "p_best": 0.95, "ci90_width": 0.20}


RYAN = os.environ.get("CFB27_RYAN_SNAPSHOT", "")


@pytest.mark.skipif(not RYAN, reason="set CFB27_RYAN_SNAPSHOT")
def test_ryan_under_old_and_new_rule():
    con = sqlite3.connect(f"file:{RYAN}?mode=ro", uri=True)
    old = lk.report(con, "7b54a5fbad4b444c")
    assert (old["snap_level"]["linked"], old["snap_level"]["eligible"]) == (48, 49)            # v1.1: unchanged
    assert (old["decision_level"]["linked"], old["decision_level"]["decisions"]) == (49, 63)   # v1.0: unchanged
    new = lk.report_v111(con, "7b54a5fbad4b444c")
    assert (new["snap_level"]["linked"], new["snap_level"]["eligible"]) == (49, 49)
    assert new["snap_level"]["linked_by"]["fallback_execution"] == 1 and not new["snap_level"]["fails"]
    assert not new["prospective_v111"]
