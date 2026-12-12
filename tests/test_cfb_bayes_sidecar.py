"""Phase 2 Bayesian sidecar: additive telemetry, shadow isolation, active-mode legality, CLI flags, backtest smoke."""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cfb_coach.cfb_bayes import data as dm
from cfb_coach.cfb_bayes import kb as kbm
from cfb_coach.cfb_bayes import telemetry as tm
from cfb_coach.cfb_bayes import validate as vd
from cfb_coach.cfb_bayes.shadow import BayesSidecar, check_mode
from cfb_coach.cfb_scheme import madden_offense as mo
from cfb_coach.cfb_scheme.cli import make_bayes_sidecar
from cfb_coach.cfb_scheme.live import CivilSchemeSession, ensure_opponent
from cfb_coach.db import CoachDB
from cfb_coach.situation import parse_situation

SITS = ["1&10 my 25", "2&7 my 40", "3&2 opp 45", "3&9 opp 35", "rz 1&10 opp 15", "2&5 opp 6", "1&10 my 5",
        "3&12 my 30 score 10-17 q4", "2&6 opp 40 score 24-14 q4"]
T0 = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)


def _db(tmp_path: Path, name: str = "c.db") -> CoachDB:
    return CoachDB(tmp_path / name)


def _seed_games(db: CoachDB, n_games: int = 6, per_game: int = 30, split_last: bool = True) -> None:
    """Synthetic civil-dynasty games (no real data): CPU and one human opponent, plus a split session pair."""
    kb = kbm.load()
    setups = [s for s in kb.setups.values() if s.field_zone == "any"][:12]
    rng = random.Random(7)
    ensure_opponent(db, "cfb27civ_test", "Test")
    sid_n = 0
    for g in range(n_games):
        opp = "cfb27civ_test" if g % 3 == 2 else "cpu"
        start = T0 + timedelta(days=g)
        parts = [(start, start + timedelta(minutes=40), per_game)]
        if split_last and g == n_games - 1:
            parts = [(start, start + timedelta(minutes=10), per_game // 3),
                     (start + timedelta(minutes=10, seconds=30), start + timedelta(minutes=40), per_game - per_game // 3)]
        seq = 0
        for (s0, s1, n) in parts:
            sid_n += 1
            sid = f"synth{sid_n:03d}"
            db.conn.execute("INSERT INTO game_sessions (session_id, opponent_id, dynasty, started_ts, ended_ts) VALUES (?,?,?,?,?)",
                            (sid, opp, "civil", s0.isoformat(), s1.isoformat()))
            for i in range(n):
                seq += 1
                s = setups[rng.randrange(len(setups))]
                good = setups.index(s) < 4
                y = rng.choice([8, 12, 6]) if rng.random() < (0.8 if good else 0.45) else rng.choice([0, 1, -2])
                res = "incomplete" if y == 0 else f"{y:+d}"
                db.conn.execute(
                    "INSERT INTO snaps (ts, opponent_id, side, down, distance, yardline, quarter, formation, play, result, yards,"
                    " session_id, snap_seq, executed_status, executed_verification, accepted, recommended_adjustment_id,"
                    " executed_adjustment_id, score_for, score_against, drive_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ((s0 + timedelta(seconds=20 * i + 5)).isoformat(), opp, "offense", 1 + i % 3, 10 - (i % 3) * 3,
                     25 + (i * 7) % 60, 1 + i * 4 // n, s.formation, s.base_play, res, None if y == 0 else y, sid, seq,
                     "identified", "verified", "true", f"scheme:{s.setup_id}", f"scheme:{s.setup_id}", 7, 3, f"d{i // 6}"))
    db.conn.commit()


# ------------------------------------------------------------------ backward-compatible schema
def _schema(conn, table):
    return [tuple(r) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]


def test_telemetry_schema_is_additive_and_idempotent(tmp_path):
    db = _db(tmp_path)
    CivilSchemeSession(db, "cpu")                       # creates cfb27_civil_calls the old way
    before = {t: _schema(db.conn, t) for t in ("snaps", "game_sessions", "cfb27_civil_calls")}
    tm.ensure_schema(db.conn)
    tm.ensure_schema(db.conn)
    after = {t: _schema(db.conn, t) for t in before}
    assert before == after
    tables = {r[0] for r in db.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"cfb27_bayes_decisions", "cfb27_bayes_experiments"} <= tables


def test_live_propensity_product_and_unknowns():
    sv = {"variant_id": "a2", "mix": {"pool": [["a1", 3.0], ["b1", 1.0]], "sibling_mix": {"play_drawn": "a1",
          "pool": [["a1", 1.0], ["a2", 1.0]]}, "family": "pass", "p_run": 0.4}}
    assert tm.live_propensity(sv) == pytest.approx(0.75 * 0.5 * 0.6)
    assert tm.live_propensity({"variant_id": "a1", "mix": {}}) is None
    assert tm.live_propensity({"variant_id": "zz", "mix": {"pool": [["a1", 1.0]]}}) is None


def test_reconcile_links_snaps_and_flags_overrides(tmp_path):
    db = _db(tmp_path)
    tm.ensure_schema(db.conn)
    kb = kbm.load()
    a, b = list(kb.setups)[:2]
    t = datetime.now(timezone.utc)
    d1 = tm.log_decision(db.conn, {"ts": t.isoformat(), "session_id": "S", "side": "offense", "mode": "shadow",
                                   "shown_variant_id": a, "candidates_json": [[a, 0.6], [b, 0.4]]})
    d2 = tm.log_decision(db.conn, {"ts": (t + timedelta(seconds=30)).isoformat(), "session_id": "S", "side": "offense",
                                   "mode": "shadow", "shown_variant_id": a})
    d3 = tm.log_decision(db.conn, {"ts": (t + timedelta(seconds=60)).isoformat(), "session_id": "S", "side": "offense",
                                   "mode": "shadow", "shown_variant_id": a})
    for i, (ex_id, res, y) in enumerate([(a, "+8", 8), (b, "int", None), (None, "+3", 3)]):
        db.conn.execute("INSERT INTO snaps (ts, opponent_id, side, down, distance, yardline, result, yards, session_id, snap_seq,"
                        " executed_status, executed_adjustment_id, drive_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        ((t + timedelta(seconds=10 + 30 * i)).isoformat(), "cpu", "offense", 1, 10, 30, res, y, "S", i + 1,
                         "identified" if ex_id else "unknown", f"scheme:{ex_id}" if ex_id else None, "d1"))
    db.conn.commit()
    got = tm.reconcile(db.conn, "S", attestation=True)
    assert len(got) == 3
    rows = {r["id"]: dict(r) for r in db.conn.execute("SELECT * FROM cfb27_bayes_decisions")}
    assert rows[d1]["execution_status"] == "attested_default" and rows[d1]["success"] == 1 and rows[d1]["yards"] == 8
    assert rows[d2]["execution_status"] == "override" and rows[d2]["turnover"] == 1 and rows[d2]["outcome_bucket"] == "turnover"
    assert rows[d3]["execution_status"] == "unknown"
    assert json.loads(rows[d1]["candidates_json"]) == [[a, 0.6], [b, 0.4]]
    assert tm.reconcile(db.conn, "S", attestation=True) == []          # idempotent


# ------------------------------------------------------------------ shadow isolation + rollback
def test_shadow_mode_never_changes_the_live_call_and_logs_propensities(tmp_path):
    db = _db(tmp_path)
    _seed_games(db)
    plain = CivilSchemeSession(db, "cpu")
    shadow = CivilSchemeSession(db, "cpu", bayes=BayesSidecar(db, opponent_id="cpu", game_type="cpu", mode="shadow"))
    for i, raw in enumerate(SITS):
        s1, s2 = parse_situation(raw), parse_situation(raw)
        s1.extras["session_id"] = s2.extras["session_id"] = f"iso{i}"
        c1, c2 = plain(s1), shadow(s2)
        assert c1.headline() == c2.headline()
        assert getattr(c2, "call_label", None) == "CIVIL_SCHEME_ONLY"
    rows = db.conn.execute("SELECT active, mode, bayes_propensity, candidates_json, live_variant_id, latency_ms "
                           "FROM cfb27_bayes_decisions").fetchall()
    assert len(rows) == len(SITS)
    for r in rows:
        assert r["active"] == 0 and r["mode"] == "shadow" and 0 < r["bayes_propensity"] <= 1
        cands = json.loads(r["candidates_json"])
        assert cands and abs(sum(c[1] for c in cands) - 1) < 1e-3      # probabilities stored to 6 decimals
        assert r["live_variant_id"]


def test_sidecar_failure_is_non_fatal_and_disables_itself(tmp_path, monkeypatch):
    db = _db(tmp_path)
    side = BayesSidecar(db, opponent_id="cpu", game_type="cpu", mode="cpu-lab")
    monkeypatch.setattr(side.policy, "decide", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    sess = CivilSchemeSession(db, "cpu", bayes=side)
    ref = CivilSchemeSession(db, "cpu")
    s1, s2 = parse_situation("1&10 my 25"), parse_situation("1&10 my 25")
    s1.extras["session_id"] = s2.extras["session_id"] = "fail1"
    assert sess(s1).headline() == ref(s2).headline()
    assert side.disabled and "boom" in side.error
    err = db.conn.execute("SELECT error FROM cfb27_bayes_decisions WHERE error IS NOT NULL").fetchone()
    assert err and "boom" in err[0]


@pytest.mark.parametrize("mode,opp", [("cpu-lab", "cpu"), ("human-compete", "cfb27civ_test")])
def test_active_modes_only_show_legal_book_setups(tmp_path, mode, opp):
    db = _db(tmp_path)
    _seed_games(db)
    side = BayesSidecar(db, opponent_id=opp, game_type="cpu" if opp == "cpu" else "human", mode=mode,
                        rng=random.Random(3))
    sess = CivilSchemeSession(db, opp, bayes=side, defense_on=False)
    cat = mo.catalog()
    for i, raw in enumerate(SITS):
        sit = parse_situation(raw)
        sit.extras["session_id"] = f"act{i}"
        call = sess(sit)
        sv = call.scheme_variant
        assert sv["status"] == "CALL"
        v = cat.get(sv["variant_id"])
        assert v is not None and v.allowed_at(sit.yardline)
        mo.revalidate_call(call, sit.yardline)
        assert sv["variant_id"] in sv["candidates"]
        assert call.call_label in ("EXPERIMENTAL", "CIVIL_SCHEME_ONLY")
    assert not side.disabled, side.error
    rows = db.conn.execute("SELECT active, shown_variant_id, bayes_variant_id FROM cfb27_bayes_decisions").fetchall()
    assert rows and all(r["active"] == 1 and r["shown_variant_id"] == r["bayes_variant_id"] for r in rows)


def test_mode_guards_and_cli_flags(tmp_path):
    with pytest.raises(ValueError):
        check_mode("cpu-lab", "human")
    with pytest.raises(ValueError):
        check_mode("human-compete", "cpu")
    db = _db(tmp_path)
    ns = argparse.Namespace(bayes_policy="off")
    assert make_bayes_sidecar(ns, db, "cpu", team="Utah") is None
    with pytest.raises(SystemExit):
        make_bayes_sidecar(argparse.Namespace(bayes_policy="cpu-lab"), db, "cfb27civ_test", team="Utah")
    side = make_bayes_sidecar(argparse.Namespace(bayes_policy=None, season="2", cpu_difficulty="Heisman",
                                                 roster_note=None), db, "cpu", team="Utah")
    assert side is not None and side.mode == "shadow" and side.meta["season"] == "2"
    from cfb_coach.cli import build_parser
    p = build_parser()
    a = p.parse_args(["play", "--game", "cfb27", "--civil-scheme-only", "-o", "cpu"])
    assert a.bayes_policy == "shadow"
    a = p.parse_args(["play", "--game", "cfb27", "--civil-scheme-only", "-o", "cpu", "--bayes-policy", "cpu-lab",
                      "--cpu-difficulty", "All-American"])
    assert a.bayes_policy == "cpu-lab" and a.cpu_difficulty == "All-American"


def test_sidecar_reconciles_outcomes_and_updates_incrementally(tmp_path):
    db = _db(tmp_path)
    _seed_games(db)
    side = BayesSidecar(db, opponent_id="cpu", game_type="cpu", mode="shadow")
    sess = CivilSchemeSession(db, "cpu", bayes=side)
    n0 = side.engine.n
    sit = parse_situation("1&10 my 25")
    sit.extras["session_id"] = "live1"
    call = sess(sit)
    vid = call.scheme_variant["variant_id"]
    db.conn.execute("INSERT INTO snaps (ts, opponent_id, side, down, distance, yardline, result, yards, session_id, snap_seq,"
                    " executed_status, executed_adjustment_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    ((datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat(), "cpu", "offense", 1, 10, 25, "+9", 9,
                     "live1", 1, "identified", f"scheme:{vid}"))
    db.conn.commit()
    sit2 = parse_situation("1&10 my 34")
    sit2.extras["session_id"] = "live1"
    sess(sit2)
    r = db.conn.execute("SELECT execution_status, success, yards FROM cfb27_bayes_decisions ORDER BY id LIMIT 1").fetchone()
    assert tuple(r) == ("attested_default", 1, 9)
    assert side.engine.n == n0 + 1 and len(side.history) == 1


# ------------------------------------------------------------------ data + backtest smoke (synthetic DB)
def test_split_sessions_merge_into_one_game(tmp_path):
    db = _db(tmp_path)
    _seed_games(db, n_games=4)
    ds = dm.load(str(tmp_path / "c.db"))
    assert len(ds.sessions) == 5 and len(ds.games) == 4 and len(ds.merges) == 1


def test_chronological_backtest_runs_without_leakage(tmp_path):
    db = _db(tmp_path)
    _seed_games(db, n_games=7)
    db.close()
    out = tmp_path / "out"
    res = vd.run(str(tmp_path / "c.db"), str(out), min_train=3, reps=30)
    assert res["test"]["games"] == 4                                  # 7 games, first 3 train-only
    sm = res["success_models"]
    assert vd.BAYES in sm and vd.M4 in sm and sm[vd.BAYES]["n"] == res["test"]["snaps"]
    for m in sm.values():
        if m["n"]:
            assert m["logloss_ci"] is None or m["logloss_ci"][0] <= m["logloss_ci"][1]
    q = json.loads((out / "cpu_experiment_queue.json").read_text())
    assert q["items"]
    preds = json.loads((out / "prequential_predictions.json").read_text())
    first_test_game = preds[0]["game"]
    ds = dm.load(str(tmp_path / "c.db"))
    assert [g["game_id"] for g in ds.games].index(first_test_game) == 3
