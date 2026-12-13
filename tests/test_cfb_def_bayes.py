"""CFB 27 Defensive Phase 1: defensive audit loader + v2 session reconciliation, D0-D5, chronological validation,
the SHADOW-only defensive sidecar + telemetry, the live-page defensive execution hook, and non-interference with the
live defensive caller, the offensive Phase 3 engine and Madden. Temp SQLite DBs with synthetic data only."""
from __future__ import annotations

import argparse
import copy
import hashlib
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cfb_coach.cfb_bayes import data as off_dm
from cfb_coach.cfb_def_bayes import PROTOCOL_ID
from cfb_coach.cfb_def_bayes import data as dm
from cfb_coach.cfb_def_bayes import models as mm
from cfb_coach.cfb_def_bayes import protocol as pr
from cfb_coach.cfb_def_bayes import telemetry as tm
from cfb_coach.cfb_def_bayes import validate as vv
from cfb_coach.cfb_def_bayes.shadow import DefBayesSidecar, check_mode
from cfb_coach.cfb_scheme import book as bk
from cfb_coach.cfb_scheme.live import CivilSchemeSession, ensure_opponent
from cfb_coach.db import CoachDB
from cfb_coach.live_server import LivePlayController
from cfb_coach.situation import parse_situation

ROOT = Path(__file__).resolve().parents[1]
T0 = datetime(2026, 11, 2, 20, 0, tzinfo=timezone.utc)
CALLS = [c.call_id for c in bk.load().defense]


# ------------------------------------------------------------------ synthetic data helpers
def _obs(n=120, seed=3, effect=None, opp=("cfb27civ_a", "cfb27civ_b")):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        c = CALLS[i % len(CALLS)]
        p = 0.5 + (effect or {}).get(c, 0.0)
        down = 1 + i % 3
        out.append({"success": int(rng.random() < p), "down": down, "distance": 10 - 3 * (i % 3), "yardline": 20 + i % 60,
                    "quarter": 1 + i % 4, "score_diff": (i % 5) - 2, "call_id": c if i % 9 else None,
                    "opponent_id": opp[i % len(opp)], "game_id": f"g{i // 30}", "snap_id": i})
    return out


def _session(db, sid, opp, start, end, rows, *, calls=True, bracket=False):
    """rows: (down, dist, yl, q, sf, sa, call_id, result, executed_status)"""
    db.conn.execute("INSERT INTO game_sessions (session_id, opponent_id, dynasty, started_ts, ended_ts) VALUES (?,?,?,?,?)",
                    (sid, opp, "civil", start.isoformat(), end.isoformat()))
    book = {c.call_id: c for c in bk.load().defense}
    for i, (d, t, yl, q, sf, sa, cid, res, st) in enumerate(rows):
        c = book[cid]
        play = "3 Double Cloud" if cid == "h3_run_d" else c.play
        mac = " / ".join(c.macros) or "none"
        ts = start + timedelta(seconds=30 * i + 20)
        our = f"DEFENSE — {c.formation}: {play}  [{cid}]" if bracket else f"PLAY: {c.formation} — {play}"
        y = int(res) if res.lstrip("+-").isdigit() else None
        db.conn.execute(
            "INSERT INTO snaps (ts, opponent_id, side, down, distance, yardline, quarter, situation_raw, our_call, formation,"
            " play, macro, result, yards, session_id, snap_seq, executed_status, executed_formation, executed_play,"
            " executed_macro, executed_verification, accepted, score_for, score_against, data_source)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (ts.isoformat(), opp, "defense", d, t, yl, q, f"{d}&{t}", our, c.formation, play, mac, res, y, sid, i + 1, st,
             c.formation if st == "identified" else None, play if st == "identified" else None,
             mac if st == "identified" else None, "verified" if st == "identified" else "unknown",
             "true" if st == "identified" else "unknown", sf, sa, "live"))
        if calls:
            lt = (ts - timedelta(seconds=10)).astimezone(dm._et()).replace(tzinfo=None)
            db.conn.execute("INSERT INTO cfb27_civil_calls (ts, game_type, opponent_id, dynasty, side, down, distance, yardline,"
                            " quarter, call_id, formation, play, session_id, trace_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (lt.isoformat(timespec="seconds"), "human", opp, "civil", "defense", d, t, yl, q, cid,
                             c.formation, play, sid,
                             '{"ranked": [{"candidate_id": "%s", "predicted_offense_success": 0.497}], "mixed": {"in_band": ["%s"]}}' % (cid, cid)))
    db.conn.commit()


@pytest.fixture
def db(tmp_path):
    d = CoachDB(tmp_path / "def.db")
    CivilSchemeSession(d, "cfb27civ_a")        # creates cfb27_civil_calls
    ensure_opponent(d, "cfb27civ_a", "A")
    ensure_opponent(d, "cfb27civ_b", "B")
    yield d
    d.close()


def _three_games(db):
    rows1 = [(1, 10, 75, 1, 7, 0, "h3_upd_cover3_match", "+4", "identified"), (2, 6, 71, 1, 7, 0, "cfb_match_palms", "+7", "identified"),
             (1, 10, 64, 1, 7, 0, "h3_run_d", "td", "identified")]
    rows1b = [(1, 10, 75, 1, 7, 7, "cfb_match_quarters", "incomplete", "identified"), (2, 10, 75, 2, 7, 7, "cfb_match_cover6", "+22", "identified")]
    rows2 = [(1, 10, 80, 1, 0, 0, "cfb_match_cover3", "+2", "identified"), (3, 8, 78, 1, 0, 0, "h3_adv_blitz2_lb_blitz0", "int", "identified"),
             (1, 10, 30, 2, 0, 3, "h3_upd_3dbl_cloud_base", "+3", "unknown")]
    rows3 = [(1, 10, 75, 1, None, None, "cfb_match_cover2", "-3", "identified"), (2, 13, 78, 1, None, None, "h3_base_c4_tampa2", "+15", "identified")]
    _session(db, "s1", "cfb27civ_a", T0, T0 + timedelta(minutes=10), rows1)
    _session(db, "s1b", "cfb27civ_a", T0 + timedelta(minutes=10, seconds=40), T0 + timedelta(minutes=40), rows1b)  # true restart
    _session(db, "s2", "cfb27civ_b", T0 + timedelta(days=1), T0 + timedelta(days=1, minutes=40), rows2, bracket=True, calls=False)
    _session(db, "s3", "cfb27civ_a", T0 + timedelta(days=2), T0 + timedelta(days=2, minutes=40), rows3)


# ------------------------------------------------------------------ reconciliation v2
def _sess(sid, opp, start, end):
    return {"session_id": sid, "opponent_id": opp, "started_ts": start.isoformat(), "ended_ts": end.isoformat()}


def _snaps(sid, qs_scores):
    return [{"session_id": sid, "snap_seq": i + 1, "quarter": q, "score_for": a, "score_against": b}
            for i, (q, a, b) in enumerate(qs_scores)]


def test_reconcile_v2_splits_dec11_style_restart_that_frozen_rule_merges():
    s = {"a": _sess("a", "cpu", T0, T0 + timedelta(minutes=25)), "b": _sess("b", "cpu", T0 + timedelta(minutes=25, seconds=15), T0 + timedelta(minutes=45))}
    sn = _snaps("a", [(1, None, None), (4, 17, 24)]) + _snaps("b", [(1, None, None), (1, 3, 7), (4, 26, 21)])
    g1, _ = off_dm.reconcile_games(s, sn)
    g2, bounds = dm.reconcile_v2(s, sn)
    assert g1["b"] == "a"                        # frozen offensive rule: merged (documented, NOT changed)
    assert g2["b"] == "b"                        # defensive v2: separate game
    b = bounds[0]
    assert b.decision == "split" and b.v1_decision == "merge"
    assert any("quarter regression" in r for r in b.reasons) and any("score regression" in r for r in b.reasons)


def test_reconcile_v2_keeps_genuine_restart_merged():
    s = {"a": _sess("a", "cfb27civ_r", T0, T0 + timedelta(minutes=20)), "b": _sess("b", "cfb27civ_r", T0 + timedelta(minutes=20, seconds=1), T0 + timedelta(minutes=50))}
    sn = _snaps("a", [(1, 7, 0), (1, 14, 0)]) + _snaps("b", [(1, None, None), (2, 14, 21)])
    g, bounds = dm.reconcile_v2(s, sn)
    assert g["b"] == "a" and bounds[0].decision == "merge" and bounds[0].v1_decision == "merge"


def test_reconcile_v2_score_regression_alone_splits_and_missing_data_is_no_evidence():
    s = {"a": _sess("a", "x", T0, T0 + timedelta(minutes=20)), "b": _sess("b", "x", T0 + timedelta(minutes=20, seconds=5), T0 + timedelta(minutes=50))}
    g, _ = dm.reconcile_v2(s, _snaps("a", [(2, 14, 7)]) + _snaps("b", [(2, 0, 0)]))
    assert g["b"] == "b"
    g, _ = dm.reconcile_v2(s, _snaps("a", [(None, None, None)]) + _snaps("b", [(None, None, None)]))
    assert g["b"] == "a"                         # quick restart, no contrary evidence -> merged (never imputed)


def test_reconcile_v2_never_merges_what_frozen_rule_splits():
    s = {"a": _sess("a", "x", T0, T0 + timedelta(minutes=20)), "b": _sess("b", "x", T0 + timedelta(hours=3), T0 + timedelta(hours=4))}
    g, b = dm.reconcile_v2(s, _snaps("a", [(1, 7, 0)]) + _snaps("b", [(2, 7, 0)]))
    assert g["b"] == "b" and b[0].v1_decision == "split"


def test_offensive_frozen_rule_untouched():
    assert off_dm.RESUME_GAP_S == 120 and off_dm.MERGE_GAP_MIN == 30
    doc = (ROOT / "docs" / "cfb27_phase3_eval_protocol.md").read_text()
    assert "CFB27-P3-EVAL v1.0" in doc


# ------------------------------------------------------------------ outcome coding
def test_code_outcome_defensive_conventions():
    td = dm.code_outcome("td", None, 1, 10, 34)
    assert td["yards"] == 34 and td["yards_derived"] and td["success"] == 1 and td["explosive20"] == 1 and td["first_down"] == 1
    inc = dm.code_outcome("incomplete", None, 3, 5, 60)
    assert inc["yards"] == 0 and inc["success"] == 0 and inc["first_down"] == 0
    it = dm.code_outcome("int", None, 2, 8, 60)
    assert it["turnover"] == 1 and it["yards"] is None and it["success"] == 0 and it["explosive20"] == 0
    g = dm.code_outcome("+4", 4, 1, 10, 75)
    assert g["success"] == 1 and g["first_down"] == 0          # 4 >= 40% of 10
    g = dm.code_outcome("+5", 5, 2, 10, 75)
    assert g["success"] == 0                                    # needs 60% on 2nd down
    assert dm.code_outcome("+17", 17, 1, 10, 75)["explosive15"] == 1 and dm.code_outcome("+17", 17, 1, 10, 75)["explosive20"] == 0
    assert dm.code_outcome("sack", None, 1, 10, 75)["sack"] == 1


# ------------------------------------------------------------------ loader / audit
def test_load_maps_calls_without_fabrication(db):
    _three_games(db)
    ds = dm.load(str(db.path))
    assert len(ds.obs) == 10 and all(o["env"] == "human" for o in ds.obs)
    by = {(o["session_id"], o["snap_seq"]): o for o in ds.obs}
    assert by[("s1", 1)]["rec_source"] == "calls_log" and by[("s1", 1)]["executed_call_id"] == "h3_upd_cover3_match"
    assert by[("s2", 1)]["rec_source"] == "our_call_bracket"
    unk = by[("s2", 3)]
    assert unk["executed_call_id"] is None and unk["call_id"] is None and unk["rec_call_id"] == "h3_upd_3dbl_cloud_base"
    assert unk["eligible_marginal"] and not unk["eligible_call"]          # unknown execution stays in marginal learning
    assert all(o["concept_raw"] is None and o["concept_class"] is None and o["run_pass_typed"] is None for o in ds.obs)
    assert by[("s1b", 1)]["pass_implied_by_result"] == 1 and by[("s1b", 1)]["run_pass_typed"] is None
    assert by[("s1", 3)]["yards"] == 64 and by[("s1", 3)]["yards_derived"]
    assert by[("s3", 1)]["score_diff"] is None
    assert ds.session_game["s1b"] == "s1" and len([g for g in ds.games if g["def_snaps"]]) == 3
    assert {e["snap_id"] for e in ds.excluded} == {unk["snap_id"]}
    assert by[("s1", 1)]["d5_logged"] == pytest.approx(0.497)


def test_ambiguous_book_match_is_none():
    _, book = dm.book_index()
    # 3 Double Cloud with no macro in 3 High = base defense, RPO D and QB RPO D -> ambiguous, never guessed
    assert len(dm.match_book(book, "4-2-5 3 High", "3 Double Cloud", "none")) == 3
    assert dm.match_book(book, "4-2-5 3 High", "3 Double Cloud", "3 High Run D") == ["h3_run_d"]
    assert dm.match_book(book, "4-2-5 Even", "Cover 3 Match", "none") == ["cfb_match_cover3"]


def test_family_covers_all_17_approved_calls():
    assert len(CALLS) == 17 and set(dm.FAMILY) == set(CALLS)
    groups = [c.group for c in bk.load().defense]
    assert groups.count("3_high") == 11 and groups.count("match_4_2_5_even") == 6


# ------------------------------------------------------------------ models
def test_d0_d1_d2():
    obs = _obs()
    p0 = mm.D0().fit(obs).p
    assert p0 == pytest.approx((sum(o["success"] for o in obs) + 0.5) / (len(obs) + 1))
    d1 = mm.D1().fit(obs)
    assert all(min(p0, v) - 1e-9 <= d1.cells[k] or True for k, v in d1.cells.items())
    for k, (s, n) in d1.counts.items():                      # shrunk between raw and global
        raw = s / n
        assert min(raw, d1.d0) - 1e-9 <= d1.cells[k] <= max(raw, d1.d0) + 1e-9
    d2 = mm.D2().fit(obs)
    assert 0 < d2.predict(obs[0]) < 1 and len(d2.beta) == len(mm.SIT_NAMES)


def test_d3_shrinks_homogeneous_calls_and_finds_large_effects():
    flat = mm.D3().fit(_obs(340, seed=1))
    assert flat.tau <= 0.2
    strong = mm.D3().fit(_obs(1360, seed=2, effect={"cfb_match_palms": 0.4, "cfb_match_cover3": -0.4}))
    assert strong.effects["cfb_match_palms"][0] > 0.5 and strong.effects["cfb_match_cover3"][0] < -0.5


def test_d4_unknown_call_rows_only_inform_situation_and_intervals_are_ordered():
    d4 = mm.D4(sigma_grid=(0.05, 0.3)).fit(_obs())
    x = d4.x({"down": 1, "distance": 10, "yardline": 75, "call_id": None})
    assert sum(x[len(mm.SIT_NAMES):]) == 0
    x = d4.x({"down": 1, "distance": 10, "yardline": 75, "call_id": "cfb_match_palms"})
    assert sum(x[len(mm.SIT_NAMES):]) == 3                    # formation + family + call
    p, s, lo, hi = d4.predict_dist({"down": 1, "distance": 10, "yardline": 75}, "cfb_match_palms")
    assert lo < p < hi and s > 0


def test_d5_reads_logged_forecast_and_recomputes_from_unchanged_coordinator():
    assert mm.D5().predict({"d5_logged": 0.501}) == pytest.approx(0.501)
    p = mm.d5_recompute("h3_upd_cover3_match", 1, 10, 75)
    assert p is not None and 0.4 < p < 0.6


def test_prequential_never_trains_on_current_or_future_games(db, monkeypatch):
    _three_games(db)
    ds = dm.load(str(db.path))
    seen = []
    orig = mm.D0.fit

    def spy(self, obs):
        seen.append({o["game_id"] for o in obs})
        return orig(self, obs)
    monkeypatch.setattr(mm.D0, "fit", spy)
    rows = vv.prequential(ds, min_train=1, models=("D0", "D1"))
    gs = vv.human_games(ds)
    for r in rows:
        k = gs.index(r["game_id"])
        assert r["n_train"] == sum(1 for o in dm.modelable(ds.obs) if o["game_id"] in gs[:k])
    for s, k in zip(seen, range(1, len(gs))):
        assert s <= set(gs[:k])
    summ = vv.summarize(rows, models=("D0", "D1"), reps=50)
    assert summ["models"]["D0"]["n"] == len(rows)


def test_metrics():
    assert vv.auc([0.9, 0.1], [1, 0]) == 1.0 and vv.auc([0.1, 0.9], [1, 0]) == 0.0
    assert vv.logloss([0.5, 0.5], [1, 0]) == pytest.approx(math.log(2))
    a, b = vv.calibration([0.2, 0.8] * 50, [0, 1] * 50)
    assert b > 1


# ------------------------------------------------------------------ shadow sidecar + telemetry
class _Sit:
    def __init__(self, sid, down=1, distance=10, yardline=75, quarter=1):
        self.side, self.down, self.distance, self.yardline = "defense", down, distance, yardline
        self.score_us, self.score_them, self.raw = 7, 0, f"{down}&{distance}"
        self.extras = {"session_id": sid, "quarter": quarter}


class _Call:
    def __init__(self, cid="h3_upd_cover3_match", side="defense"):
        self.side, self.formation, self.play = side, "4-2-5 3 High", "Cover 3 Match"
        self.ravens_defense = {"status": "CALL", "candidate": {"call_id": cid},
                               "ranked": [{"candidate_id": c, "predicted_offense_success": 0.5} for c in CALLS[:15]],
                               "mixed": {"in_band": CALLS[:5]}, "look": None}


def test_check_mode_has_no_active_policy():
    check_mode("shadow")
    check_mode("off")
    for m in ("cpu-lab", "human-compete", "active", "compete"):
        with pytest.raises(ValueError):
            check_mode(m)


def test_sidecar_logs_without_touching_the_call(db):
    side = DefBayesSidecar(db, opponent_id="cfb27civ_a", game_type="human", obs=_obs())
    call = _Call()
    before = copy.deepcopy(vars(call))
    assert side.after_call(_Sit("live1"), call) is None
    assert vars(call) == before
    row = dict(db.conn.execute(f"SELECT * FROM {tm.TABLE}").fetchone())
    assert row["live_call_id"] == "h3_upd_cover3_match" and row["mode"] == "shadow" and row["protocol_id"] == PROTOCOL_ID
    assert row["shadow_call_id"] in CALLS and row["live_p_d4"] is not None and row["live_p_d0"] is not None
    assert row["live_p_d5"] == pytest.approx(0.5) and row["opp_formation"] is None and row["error"] is None
    side.after_call(_Sit("live1"), _Call(side="offense"))      # offense ignored
    assert db.conn.execute(f"SELECT COUNT(*) FROM {tm.TABLE}").fetchone()[0] == 1


def test_sidecar_failure_disables_itself_and_logs(db, monkeypatch):
    side = DefBayesSidecar(db, opponent_id="cfb27civ_a", game_type="human", obs=_obs())
    monkeypatch.setattr(side, "_after_call", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    call = _Call()
    assert side.after_call(_Sit("x"), call) is None and side.disabled
    assert db.conn.execute(f"SELECT error FROM {tm.TABLE}").fetchone()[0].startswith("RuntimeError")


def test_all_six_forecasts_logged_before_any_outcome(db):
    obs = _obs()
    side = DefBayesSidecar(db, opponent_id="cfb27civ_a", game_type="human", obs=obs)
    side.after_call(_Sit("pre1"), _Call("cfb_match_palms"))
    row = dict(db.conn.execute(f"SELECT * FROM {tm.TABLE}").fetchone())
    for k in ("live_p_d0", "live_p_d1", "live_p_d2", "live_p_d3", "live_p_d4", "live_p_d5"):
        assert row[k] is not None and 0.0 < row[k] < 1.0, k
    # nothing about the outcome exists yet: the forecasts precede the snap
    for k in ("snap_id", "linked_ts", "yards", "success", "result_kind", "execution_source", "executed_call_id"):
        assert row[k] is None, k
    # D3 is the frozen D3 fitted on the same observations, evaluated for the live (shown) call
    o = {"down": 1, "distance": 10, "yardline": 75, "quarter": 1, "score_diff": 7}
    assert row["live_p_d3"] == pytest.approx(mm.D3().fit(obs).predict({**o, "call_id": "cfb_match_palms"}))


def test_ensure_schema_adds_live_p_d3_to_an_existing_8dc6877_table(db):
    conn = db.conn
    conn.execute(f"DROP TABLE IF EXISTS {tm.TABLE}")
    conn.execute(tm.DDL.replace("live_p_d2 REAL, live_p_d3 REAL,", "live_p_d2 REAL,").split(";")[0])   # the 8dc6877 table
    conn.execute(f"INSERT INTO {tm.TABLE} (ts, mode, live_p_d0) VALUES ('2026-12-13T00:00:00+00:00', 'shadow', 0.5)")
    conn.commit()
    assert "live_p_d3" not in {r[1] for r in conn.execute(f"PRAGMA table_info({tm.TABLE})")}
    tm.ensure_schema(conn)
    tm.ensure_schema(conn)                                     # idempotent
    assert "live_p_d3" in {r[1] for r in conn.execute(f"PRAGMA table_info({tm.TABLE})")}
    assert conn.execute(f"SELECT live_p_d0, live_p_d3 FROM {tm.TABLE}").fetchone()[:] == (0.5, None)   # old rows untouched
    side = DefBayesSidecar(db, opponent_id="cfb27civ_a", game_type="human", obs=_obs())
    side.after_call(_Sit("mig"), _Call("cfb_match_palms"))
    assert conn.execute(f"SELECT live_p_d3 FROM {tm.TABLE} WHERE session_id='mig'").fetchone()[0] is not None


def test_mark_execution_sources_and_link(db):
    side = DefBayesSidecar(db, opponent_id="cfb27civ_a", game_type="human", obs=_obs())
    _session(db, "live2", "cfb27civ_a", datetime.now(timezone.utc) - timedelta(seconds=1), datetime.now(timezone.utc) + timedelta(hours=1),
             [(1, 10, 75, 1, 7, 0, "cfb_match_palms", "+12", "identified")], calls=False)
    # the decision must come BEFORE the snap: rewrite the snap ts to "now + 2s" after logging the decision
    side.after_call(_Sit("live2"), _Call("cfb_match_palms"))
    db.conn.execute("UPDATE snaps SET ts=? WHERE session_id='live2'", ((datetime.now(timezone.utc) + timedelta(seconds=2)).isoformat(),))
    out = side.mark_execution(session_id="live2", shown_call_id="cfb_match_palms", executed_status="used_different",
                              verify_touched=True, standing_attested=False, executed_setup_id="cfb_match_cover6")
    assert out["execution_source"] == "per_snap_override" and out["executed_call_id"] == "cfb_match_cover6"
    assert out["override_flag"] == 1 and out["snap_id"] is not None and out["yards"] == 12 and out["success"] == 1
    side.after_call(_Sit("live2", 2, 10, 63), _Call("cfb_match_quarters"))
    out = side.mark_execution(session_id="live2", shown_call_id="cfb_match_quarters", executed_status="unknown",
                              verify_touched=False, standing_attested=True)
    assert out["execution_source"] == "standing_attestation" and out["override_flag"] == 0
    assert side.mark_execution(session_id="other", shown_call_id="x", executed_status="unknown",
                               verify_touched=False, standing_attested=False) is None


def test_telemetry_is_additive(db):
    before = {r[1] for r in db.conn.execute("PRAGMA table_info(snaps)")}
    tables = {r[0] for r in db.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    tm.ensure_schema(db.conn)
    tm.ensure_schema(db.conn)                                  # idempotent
    assert {r[1] for r in db.conn.execute("PRAGMA table_info(snaps)")} == before
    new = {r[0] for r in db.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")} - tables
    assert new == {tm.TABLE}


# ------------------------------------------------------------------ live session + live page
def test_session_defense_call_is_identical_with_and_without_shadow(tmp_path):
    """Same DB state, same session/seed: the shown defensive call and its card are byte-identical with the shadow
    sidecar on (the mixer reads the session's last call, so each run gets its own fresh DB)."""
    out = []
    for name, with_side in (("plain", False), ("shadow", True)):
        d = CoachDB(tmp_path / f"{name}.db")
        ensure_opponent(d, "cfb27civ_a", "A")
        side = DefBayesSidecar(d, opponent_id="cfb27civ_a", game_type="human", obs=_obs()) if with_side else None
        sess = CivilSchemeSession(d, "cfb27civ_a", def_bayes=side)
        calls = []
        for raw in ("1&10 opp 25", "2&6 opp 29", "3&2 opp 33 bunch", "1&10 my 40 rpo"):
            sit = parse_situation(raw, default_side="defense")
            sit.extras = {**(getattr(sit, "extras", None) or {}), "session_id": "same", "snap_seq": len(calls) + 1}
            c = sess(sit)
            calls.append((c.side, c.formation, c.play, c.macro, tuple(c.ravens_defense["card"]), c.rationale))
        out.append(calls)
        if with_side:
            assert d.conn.execute(f"SELECT COUNT(*) FROM {tm.TABLE}").fetchone()[0] == 4
        d.close()
    assert out[0] == out[1]


def test_session_survives_broken_def_sidecar(db):
    class Bad:
        def after_call(self, sit, call):
            raise RuntimeError("x")
    s = CivilSchemeSession(db, "cfb27civ_a", def_bayes=Bad())
    sit = parse_situation("1&10 opp 25", default_side="defense")
    call = s(sit)
    assert call.side == "defense" and s.def_bayes is None
    assert CivilSchemeSession(db, "cfb27civ_a").record_defense_execution(session_id="x") is None


def test_defense_override_picker_lists_the_17_calls_shown_first(db):
    call = _Call("cfb_match_cover6")
    opts = CivilSchemeSession.override_options(call)
    assert len(opts) == 17 and opts[0]["id"] == "cfb_match_cover6" and {o["id"] for o in opts} == set(CALLS)
    assert CivilSchemeSession.resolve_setup("h3_run_d") == ("4-2-5 3 High", "3 Double Cloud")
    assert CivilSchemeSession.resolve_setup("cfb_match_palms") == ("4-2-5 Even", "Cover 4 Palms")


def _human_ctrl(db, sess):
    c = LivePlayController(db=db, opponent_id="cfb27civ_a", make_call=sess, parse_situation=parse_situation,
                           learn_summary=lambda: "", brand="CFB 27 Dynasty · civil book",
                           play_cmd="cfb-coach play --game cfb27 --civil-scheme-only", dynasty="civil",
                           cpu_only=False, enable_execution_verify=True, standing_execution_attestation=True,
                           standing_defense_attestation=True, layout="madden")
    c.start()
    return c


def test_live_page_defense_end_to_end_shadow_links_every_snap(db):
    side = DefBayesSidecar(db, opponent_id="cfb27civ_a", game_type="human", obs=_obs())
    sess = CivilSchemeSession(db, "cfb27civ_a", def_bayes=side)
    ctrl = _human_ctrl(db, sess)
    drive = ["1&10 opp 25", "2&6 opp 29", "3&2 opp 33", "1&10 opp 40", "2&10 opp 40", "3&10 opp 40"]
    assert ctrl.call_only(drive[0], side="defense")["ok"]
    results = ["+4", "+4", "+7", "incomplete", "+0"]
    for i, res in enumerate(results):
        kw = {}
        if i == 2:
            kw = {"executed_status": "used_different", "verify_touched": True, "executed_setup_id": "cfb_match_cover2"}
        out = ctrl.result_and_call(outcome=res, sit_raw=drive[i + 1], side="defense", **kw)
        assert out["ok"], out
        assert ctrl.last_call.side == "defense"
    rows = [dict(r) for r in db.conn.execute(f"SELECT * FROM {tm.TABLE} ORDER BY id")]
    assert len(rows) == 6
    linked = [r for r in rows if r["snap_id"] is not None]
    assert len(linked) == 5
    assert [r["yards"] for r in linked] == [4, 4, 7, 0, 0]
    assert linked[2]["execution_source"] == "per_snap_override" and linked[2]["executed_call_id"] == "cfb_match_cover2"
    assert linked[2]["override_flag"] == int(rows[2]["live_call_id"] != "cfb_match_cover2")
    assert all(r["execution_source"] == "standing_attestation" for i, r in enumerate(linked) if i != 2)
    st = ctrl.state()
    assert len(st["override_options"]) == 17


def test_madden_controller_has_no_defensive_hook(db):
    madden = LivePlayController(db=db, opponent_id="x", make_call=lambda sit, **k: None, parse_situation=parse_situation,
                                learn_summary=lambda: "", brand="Madden 27", play_cmd="x", dynasty="d")
    class C:
        side = "defense"
        ravens_defense = {"candidate": {"call_id": "x"}}
    madden.last_call = C()
    assert madden._record_execution({}, executed_status="unknown") is None
    assert madden._override_options() == []


# ------------------------------------------------------------------ CLI + protocol
def test_cli_flag_default_shadow_and_off_rollback(db):
    from cfb_coach.cli import build_parser
    from cfb_coach.cfb_scheme.cli import def_bayes_off_line, make_def_bayes_sidecar
    p = build_parser()
    a = p.parse_args(["play", "--game", "cfb27", "--civil-scheme-only", "-o", "Gio"])
    assert a.def_bayes_policy == "shadow"
    a = p.parse_args(["play", "--game", "cfb27", "--civil-scheme-only", "-o", "Gio", "--def-bayes-policy", "off"])
    assert a.def_bayes_policy == "off"
    with pytest.raises(SystemExit):
        p.parse_args(["play", "--game", "cfb27", "-o", "Gio", "--def-bayes-policy", "human-compete"])
    assert make_def_bayes_sidecar(argparse.Namespace(def_bayes_policy="off"), db, "cfb27civ_a", defense_on=True) is None
    assert make_def_bayes_sidecar(argparse.Namespace(def_bayes_policy="shadow"), db, "cpu", defense_on=False) is None
    assert "OFF" in def_bayes_off_line(argparse.Namespace(def_bayes_policy="off"), True)
    s = make_def_bayes_sidecar(argparse.Namespace(def_bayes_policy="shadow"), db, "cfb27civ_a", defense_on=True)
    assert s is not None and "SHADOW" in s.banner()


def test_defensive_protocol_doc_matches_frozen_constants():
    doc = (ROOT / "docs" / "cfb27_def_phase1_eval_protocol.md").read_text()
    assert PROTOCOL_ID in doc and pr.PROTOCOL_ID == PROTOCOL_ID
    for token in (pr.DEV_DB_SHA256, str(pr.MIN_PROSPECTIVE_HUMAN_GAMES), str(pr.MIN_PROSPECTIVE_SNAPS), "D0", "D5",
                  "explicit approval", "--def-bayes-policy off"):
        assert token in doc, token
    assert "CFB27-P3-EVAL" in doc                               # cross-reference only; separate protocol
