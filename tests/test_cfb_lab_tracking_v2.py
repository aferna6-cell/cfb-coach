"""CPU-lab tracking v2 (CFB27-P3-EVAL v1.2 lab amendment): stable ids, persisted stops, cumulative + claim-situation
counting, historical vs randomized separation, v1.1 game counting, legacy v1 path, and the halftime reminder.
Synthetic temp DBs only."""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone

from cfb_coach.cfb_bayes import data as dm
from cfb_coach.cfb_bayes import experiments as ex
from cfb_coach.cfb_bayes import lab_tracking as lt
from cfb_coach.cfb_bayes import telemetry as tm
from cfb_coach.cfb_bayes.policy import CpuLabPolicy
from cfb_coach.cfb_bayes.shadow import BayesSidecar
from cfb_coach.cfb_scheme.live import CivilSchemeSession
from cfb_coach.db import CoachDB
from cfb_coach.live_server import HALFTIME_HINT_SNAPS, LivePlayController
from cfb_coach.situation import parse_situation

from tests.test_cfb_bayes_sidecar import SITS, _seed_games

T1 = datetime(2026, 12, 20, 15, 0, tzinfo=timezone.utc)


def _db(tmp_path):
    db = CoachDB(tmp_path / "lab.db")
    _seed_games(db)
    tm.ensure_schema(db.conn)
    return db


def _lab_snap(db, sid, i, setup, *, down=1, dist=10, yl=35, tag="v2", active=1, executed=None, t=T1, ok=True):
    ts = t + timedelta(seconds=30 * i)
    did = tm.log_decision(db.conn, {"ts": ts.isoformat(), "session_id": sid, "opponent_id": "cpu", "game_type": "cpu",
                                    "side": "offense", "mode": "cpu-lab", "active": active, "shown_variant_id": setup,
                                    "policy_json": {"policy": "cpu-lab", "lab_tracking": tag} if tag else {"policy": "cpu-lab"}})
    cur = db.conn.execute("INSERT INTO snaps (ts, opponent_id, side, down, distance, yardline, result, yards, session_id,"
                          " snap_seq, quarter) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                          ((ts + timedelta(seconds=5)).isoformat(), "cpu", "offense", down, dist, yl,
                           "+9" if ok else "+1", 9 if ok else 1, sid, i + 1, 1))
    db.conn.execute("UPDATE cfb27_bayes_decisions SET snap_id=?, executed_variant_id=?, success=? WHERE id=?",
                    (cur.lastrowid, executed or setup, int(ok), did))
    db.conn.commit()


def _sessions(db, *sids, gap_min=60):
    for k, sid in enumerate(sids):
        s0 = T1 + timedelta(minutes=gap_min * k)
        db.conn.execute("INSERT INTO game_sessions (session_id, opponent_id, dynasty, started_ts, ended_ts) VALUES (?,?,?,?,?)",
                        (sid, "cpu", "civil", s0.isoformat(), (s0 + timedelta(minutes=40)).isoformat()))
    db.conn.commit()


def test_exp_key_is_stable_and_ignores_rank_and_arms():
    a = {"type": "setup_comparison", "title": "Gun Bunch — Mesh: which setup?", "exp_id": "exp001", "arms": [{"setup_id": "a"}]}
    b = dict(a, exp_id="exp017", arms=[{"setup_id": "a"}, {"setup_id": "b"}], priority=0.1)
    assert lt.exp_key(a) == lt.exp_key(b) and lt.exp_key(a).startswith("x") and len(lt.exp_key(a)) == 11
    assert lt.exp_key(a) != lt.exp_key(dict(a, type="untested_formation"))


def test_v2_rebuilds_keep_ids_and_stopped_stays_stopped(tmp_path):
    db = _db(tmp_path)
    s1 = BayesSidecar(db, opponent_id="cpu", game_type="cpu", mode="cpu-lab", rng=random.Random(1))
    assert s1.queue_error is None
    keys1 = {it["exp_key"] for it in s1.queue["items"]}
    assert keys1 and all(it["exp_id"] == it["exp_key"] for it in s1.queue["items"])
    stored = {r[0] for r in db.conn.execute("SELECT exp_key FROM cfb27_lab_experiments")}
    assert keys1 <= stored
    victim = next(it for it in s1.queue["items"] if it.get("arms") and it["status"] == "active")
    lt.persist_stop(db.conn, victim["exp_key"], "manual test stop", "t")
    s2 = BayesSidecar(db, opponent_id="cpu", game_type="cpu", mode="cpu-lab", rng=random.Random(1))
    again = next(it for it in s2.queue["items"] if it["exp_key"] == victim["exp_key"])
    assert again["status"] == "done" and again["stop_reason"] == "manual test stop"
    assert {it["exp_key"] for it in s2.queue["items"]} == keys1
    others = set().union(*({a["setup_id"] for a in it["arms"]} for it in s2.queue["items"]
                           if it["status"] == "active" and it["exp_key"] != victim["exp_key"]))
    only_victim = {a["setup_id"] for a in victim["arms"]} - others
    assert not (only_victim & ex.active_arms(s2.queue))
    ev = db.conn.execute("SELECT event FROM cfb27_lab_experiment_events WHERE exp_key=? ORDER BY id", (victim["exp_key"],)).fetchall()
    assert [r[0] for r in ev] == ["registered", "stopped", "seen"]
    # the stored row can never be re-activated by a later rebuild
    assert db.conn.execute("SELECT status FROM cfb27_lab_experiments WHERE exp_key=?", (victim["exp_key"],)).fetchone()[0] == "done"


def test_cumulative_counts_across_sessions_split_by_source_and_claim_situation(tmp_path):
    db = _db(tmp_path)
    _sessions(db, "L1", "L2")
    setup = next(iter(dm.load(str(tmp_path / "lab.db")).obs))["setup_id"]
    for i in range(3):
        _lab_snap(db, "L1", i, setup, down=3, dist=2)                    # in 'Short Yardage'
    for i in range(2):
        _lab_snap(db, "L2", i, setup, down=1, dist=10, t=T1 + timedelta(hours=1))   # outside the claim
    _lab_snap(db, "L2", 5, setup, down=3, dist=1, t=T1 + timedelta(hours=1))
    _lab_snap(db, "L2", 6, setup, down=3, dist=1, tag=None, t=T1 + timedelta(hours=1))         # pre-amendment lab
    _lab_snap(db, "L2", 7, setup, down=3, dist=1, active=0, t=T1 + timedelta(hours=1))         # live call kept
    _lab_snap(db, "L2", 8, setup, down=3, dist=1, executed="other__x", t=T1 + timedelta(hours=1))  # override
    claim = {"type": lt.CLAIM_TYPE, "title": "Ebook claim: 'Short Yardage'", "situation": ex.CLAIM_TAGS["Short Yardage"],
             "arms": [{"setup_id": setup}]}
    comp = {"type": "setup_comparison", "title": "t", "situation": {"any": True}, "arms": [{"setup_id": setup}]}
    hist = dm.modelable(dm.load(str(tmp_path / "lab.db")).obs)
    lab = lt.lab_observations(db.conn)
    prog = lt.count_progress([claim, comp], hist, lab, {"L1": "g1", "L2": "g2"})
    c = prog[lt.exp_key(claim)][setup]
    assert (c["lab_v2_n"], c["lab_v2_in_sit_n"], c["counted_n"], c["lab_v1_n"], c["lab_nonrandom_n"]) == (6, 4, 4, 1, 1)
    assert c["lab_v2_games"] == 2
    assert c["historical_n"] == sum(1 for o in hist if o.get("setup_id") == setup) - 0
    g = prog[lt.exp_key(comp)][setup]
    assert g["counted_n"] == 6 and g["lab_v2_in_sit_n"] == 6       # situation 'any': every randomized snap counts
    other = [o for o in lab if o["setup_id"] == "other__x"]
    assert other and other[0]["kind"] == "nonrandom"


def test_budget_stop_uses_cumulative_counts_and_unchanged_thresholds(tmp_path):
    db = _db(tmp_path)
    side = BayesSidecar(db, opponent_id="cpu", game_type="cpu", mode="cpu-lab", rng=random.Random(2))
    assert ex.STOP == {"max_snaps_per_arm": 20, "p_best": 0.95, "ci90_width": 0.20}
    untested = next(s for s in side.engine.kb.setups if side.engine.predict(s, ex.REF_CTX["pass"]).n_setup == 0)
    item = {"type": "untested_formation", "title": "synthetic budget item", "situation": {"any": True},
            "arms": [{"setup_id": untested}], "status": "active"}
    q = lt.register(db.conn, {"items": [item]}, None)
    _sessions(db, "B1", "B2")
    for i in range(12):
        _lab_snap(db, "B1", i, untested)
    lt.advance(db.conn, q, side.engine, [], "B1")
    assert item["status"] == "active" and item["progress"]["counted_n"][untested] == 12
    for i in range(8):
        _lab_snap(db, "B2", i, untested, t=T1 + timedelta(hours=1))
    lt.advance(db.conn, q, side.engine, [], "B2")
    assert item["status"] == "done" and "cumulative" in item["stop_reason"]
    row = db.conn.execute("SELECT status, stopped_session FROM cfb27_lab_experiments WHERE exp_key=?", (item["exp_key"],)).fetchone()
    assert tuple(row) == ("done", "B2")
    assert db.conn.execute("SELECT counted_n FROM cfb27_lab_arm_progress WHERE exp_key=?", (item["exp_key"],)).fetchone()[0] == 20


def test_v2_policy_draw_parameters_unchanged_and_decisions_tagged(tmp_path):
    db = _db(tmp_path)
    side = BayesSidecar(db, opponent_id="cpu", game_type="cpu", mode="cpu-lab", rng=random.Random(3))
    p = side.policy
    assert isinstance(p, CpuLabPolicy) and (p.beta, p.floor, p.tight_floor, p.draws, p.queue_mix) == (0.5, 0.6, 0.2, 400, 0.35)
    sess = CivilSchemeSession(db, "cpu", bayes=side, defense_on=False)
    sit = parse_situation(SITS[0])
    sit.extras["session_id"] = "tag1"
    sess(sit)
    pj = json.loads(db.conn.execute("SELECT policy_json FROM cfb27_bayes_decisions ORDER BY id DESC LIMIT 1").fetchone()[0])
    assert pj["lab_tracking"] == "v2" and pj["lab_policy_version"] == lt.LAB_POLICY_VERSION
    assert "cpu-lab v2" in side.banner() and "stopped" in side.banner()


def test_legacy_v1_tracking_still_available_and_writes_no_v2_tables(tmp_path):
    db = _db(tmp_path)
    side = BayesSidecar(db, opponent_id="cpu", game_type="cpu", mode="cpu-lab", rng=random.Random(1), lab_tracking="v1")
    assert side.queue and all(it["exp_id"].startswith("exp") for it in side.queue["items"])
    have = {r[0] for r in db.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "cfb27_lab_experiments" not in have
    assert "cpu-lab v1" in side.banner()


def test_v2_and_v1_rebuild_the_same_items(tmp_path):
    db = _db(tmp_path)
    a = BayesSidecar(db, opponent_id="cpu", game_type="cpu", mode="cpu-lab", rng=random.Random(1), lab_tracking="v1")
    b = BayesSidecar(db, opponent_id="cpu", game_type="cpu", mode="cpu-lab", rng=random.Random(1))
    strip = lambda q: [(i["type"], i["title"], [x["setup_id"] for x in i["arms"]]) for i in q["items"]]
    assert strip(a.queue) == strip(b.queue)


def test_shadow_human_defaults_untouched(tmp_path):
    from cfb_coach.cli import build_parser
    a = build_parser().parse_args(["play", "--game", "cfb27", "--civil-scheme-only", "-o", "ryan"])
    assert a.bayes_policy == "shadow" and (getattr(a, "def_bayes_policy", None) or "shadow") == "shadow"


# ------------------------------------------------------------------ halftime reminder (display only)
class _Ctl:
    brand = "CFB 27 civil book"
    ended = False
    session_id = "h1"
    opponent_id = "cpu"

    def __init__(self, db, q):
        self.db, self.quarter = db, q


def test_halftime_hint_appears_only_after_threshold_and_never_blocks(tmp_path):
    db = CoachDB(tmp_path / "h.db")
    ctl = _Ctl(db, 2)
    assert LivePlayController._halftime_hint(ctl) is None
    for i in range(HALFTIME_HINT_SNAPS["cpu"]):
        db.conn.execute("INSERT INTO snaps (ts, opponent_id, side, down, distance, yardline, result, session_id, snap_seq,"
                        " quarter) VALUES (?,?,?,?,?,?,?,?,?,?)", (T1.isoformat(), "cpu", "offense", 1, 10, 25, "+1", "h1", i, 2))
    db.conn.commit()
    hint = LivePlayController._halftime_hint(ctl)
    assert hint and "Q2" in hint and "3rd" in hint
    ctl.quarter = 3
    assert LivePlayController._halftime_hint(ctl) is None
    ctl.quarter, ctl.brand = 2, "Madden 27"
    assert LivePlayController._halftime_hint(ctl) is None
    ctl.brand, ctl.db = "CFB 27", None            # broken DB handle: silently no hint
    assert LivePlayController._halftime_hint(ctl) is None
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "cfb_coach" / "live_server.py").read_text()
    assert 'id="halftime-hint"' in src and "st.halftime_hint" in src
