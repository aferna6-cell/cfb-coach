"""Phase 3: shadow mode end-to-end through the REAL live page controller, explicit execution / override logging,
the optional pre-snap shell, and a simulated CPU-lab game (legality, EXPERIMENTAL badge, display, queue, propensities,
rollback). Temp SQLite DBs with synthetic games only — no real game data."""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
from pathlib import Path

import pytest

from cfb_coach.cfb_bayes import data as dm
from cfb_coach.cfb_bayes import kb as kbm
from cfb_coach.cfb_bayes import telemetry as tm
from cfb_coach.cfb_bayes.shadow import BayesSidecar
from cfb_coach.cfb_scheme import madden_offense as mo
from cfb_coach.cfb_scheme.cli import make_bayes_sidecar
from cfb_coach.cfb_scheme.live import CivilSchemeSession
from cfb_coach.db import CoachDB
from cfb_coach.live_server import LivePlayController, _gun_path, render_live_html
from cfb_coach.situation import parse_situation

from tests.test_cfb_bayes_sidecar import _seed_games

DRIVE = ["1&10 my 25", "2&3 my 32", "1&10 my 36", "2&10 my 36", "3&8 my 38", "1&10 opp 45", "2&6 opp 41",
         "3&1 opp 36", "1&10 opp 30", "2&4 opp 26", "1&10 opp 18", "2&10 opp 18", "3&5 opp 13"]


def _ctrl(db: CoachDB, sess: CivilSchemeSession, brand: str = "CFB 27 Dynasty · civil book") -> LivePlayController:
    c = LivePlayController(db=db, opponent_id="cpu", make_call=sess, parse_situation=parse_situation,
                           learn_summary=lambda: "", brand=brand, play_cmd="cfb-coach play --game cfb27 --civil-scheme-only",
                           dynasty="civil", cpu_only=True, enable_execution_verify=True,
                           standing_execution_attestation=True, layout="madden")
    c.start()
    return c


def _game(tmp_path: Path, mode: str = "shadow", seed: int = 5, lab_tracking: str = "v2"):
    db = CoachDB(tmp_path / "live.db")
    _seed_games(db)
    side = BayesSidecar(db, opponent_id="cpu", game_type="cpu", mode=mode, rng=random.Random(seed),
                        lab_tracking=lab_tracking)
    sess = CivilSchemeSession(db, "cpu", bayes=side, defense_on=False, rng=random.Random(seed))
    return db, side, sess, _ctrl(db, sess)


def _decisions(db: CoachDB, sid: str) -> list[dict]:
    return [dict(r) for r in db.conn.execute("SELECT * FROM cfb27_bayes_decisions WHERE session_id = ? ORDER BY id", (sid,))]


# ------------------------------------------------------------------ 1) shadow mode, end to end on the live page path
def test_shadow_end_to_end_records_every_snap_exactly(tmp_path):
    db, side, sess, ctrl = _game(tmp_path)
    kb = kbm.load()
    shown_calls, plan = [], []
    out = ctrl.call_only(DRIVE[0])
    assert out["ok"]
    shown_calls.append(ctrl.last_call)
    # per snap: (result, how Aidan logged it, shell chip)
    scripted = [("+7", "default", None), ("+4", "override_pick", "one_high"), ("incomplete", "confirm", "two_high"),
                ("+2", "override_ambiguous", None), ("+9", "default", "zero_high"), ("-1", "override_pick", None),
                ("+5", "default", "skip"), ("+3", "confirm", None), ("+12", "default", None), ("+2", "default", "1-High"),
                ("sack", "default", None), ("+8", "override_ambiguous", "two_high")]
    for i, (res, how, chip) in enumerate(scripted):
        call = ctrl.last_call
        sv = call.scheme_variant
        kw: dict = {"presnap_shell": chip}
        if how == "confirm":
            kw.update(executed_status="used_recommended", verify_touched=True)
        elif how == "override_pick":
            other = next(c for c in sv["candidates"] if c != sv["variant_id"] and c in kb.setups)
            kw.update(executed_status="used_different", verify_touched=True, executed_setup_id=other)
        elif how == "override_ambiguous":
            kw.update(executed_status="used_different", verify_touched=True, executed_formation="Gun Bunch Str Offset",
                      executed_play="Dagger")
        plan.append((how, chip, kw.get("executed_setup_id")))
        out = ctrl.result_and_call(outcome=res, sit_raw=DRIVE[i + 1], **kw)
        assert out["ok"], out
        assert out["logged"]["execution_mark"]["snap_id"] is not None      # linked the moment it was logged
        shown_calls.append(ctrl.last_call)
    end = ctrl.end_game(result_wl="win", score="21-14", last_outcome="+6")
    assert end.get("ok", True)
    rows = _decisions(db, ctrl.session_id)
    assert len(rows) == len(scripted) + 1 == len(shown_calls)
    snaps = {r["id"]: dict(r) for r in db.conn.execute("SELECT * FROM snaps WHERE session_id = ?", (ctrl.session_id,))}
    assert len(snaps) == len(rows)
    for i, (r, call) in enumerate(zip(rows, shown_calls)):
        sv = call.scheme_variant
        assert r["mode"] == "shadow" and r["active"] == 0 and r["error"] is None
        # recommendation = what the page showed; shadow never changes it
        assert r["shown_variant_id"] == r["live_variant_id"] == sv["variant_id"]
        # full candidate pool, exact probabilities over the eligible (legal, in-book) candidates
        cands = json.loads(r["candidates_json"])
        ids = [c[0] for c in cands]
        assert set(ids) == {c for c in sv["candidates"] if c in kb.setups}
        assert len(ids) == len(set(ids)) and json.loads(r["policy_json"])["candidate_set_size"] == len(ids)
        assert all(mo.catalog().get(c).allowed_at(r["yardline"]) for c in ids)
        assert sum(c[1] for c in cands) == pytest.approx(1.0, abs=1e-4)
        probs = {c[0]: c[1] for c in cands}
        assert r["bayes_propensity"] == pytest.approx(probs[r["bayes_variant_id"]], abs=1e-6)
        assert r["bayes_prob_of_live"] == pytest.approx(probs.get(r["live_variant_id"], 0.0), abs=1e-6)
        assert r["live_propensity"] is None or 0 < r["live_propensity"] <= 1
        # actual executed play + override status, linked to the right snap
        assert r["snap_id"] in snaps and r["yards"] is not None or r["result_kind"] in ("incomplete", "sack")
        if i < len(plan):
            how, chip, picked = plan[i]
            if how == "default":
                assert (r["execution_status"], r["execution_source"], r["override_flag"]) == ("attested_default", "standing_attestation", 0)
                assert r["executed_variant_id"] == r["shown_variant_id"] and r["execution_confirmed"] == 0
            elif how == "confirm":
                assert (r["execution_status"], r["execution_source"], r["execution_confirmed"]) == ("confirmed", "per_snap_confirm", 1)
                assert r["executed_variant_id"] == r["shown_variant_id"]
            elif how == "override_pick":
                assert (r["execution_status"], r["override_flag"], r["execution_confirmed"]) == ("override", 1, 1)
                assert r["executed_variant_id"] == picked != r["shown_variant_id"]
                s = kb.get(picked)
                assert snaps[r["snap_id"]]["executed_play"] == s.base_play       # picker filled the play for the snap row
            else:   # override, but the play has several setups -> setup stays unknown (never guessed)
                assert (r["execution_status"], r["override_flag"], r["executed_variant_id"]) == ("override", 1, None)
                assert (r["executed_formation"], r["executed_play"]) == ("Gun Bunch Str Offset", "Dagger")
            assert r["presnap_shell"] == tm.normalize_shell(chip)                # never imputed
            assert r["presnap_shell_source"] == ("user_chip" if tm.normalize_shell(chip) else None)
        else:   # final snap logged by End game
            assert r["execution_status"] == "attested_default" and r["presnap_shell"] is None
    # the loader picks the explicit marks up for modelling (override setup, confirm) and never the shown call
    db.conn.commit()
    ds = dm.load(str(tmp_path / "live.db"))
    mine = {o["snap_id"]: o for o in ds.obs if o["session_id"] == ctrl.session_id}
    for r in rows:
        o = mine[r["snap_id"]]
        assert o["execution_mark"] == r["execution_status"] and o["shell"] == r["presnap_shell"]
        if r["execution_status"] == "override":
            assert o["setup_id"] == r["executed_variant_id"]
        if r["execution_status"] == "confirmed":
            assert o["setup_id"] == r["shown_variant_id"]
    assert side.engine.n >= 1 and len(side.history) == len(rows)


def test_shadow_live_call_is_identical_to_the_plain_coach(tmp_path):
    db = CoachDB(tmp_path / "a.db")
    _seed_games(db)
    plain = _ctrl(db, CivilSchemeSession(db, "cpu", defense_on=False, rng=random.Random(9)))
    shadow = _ctrl(db, CivilSchemeSession(db, "cpu", defense_on=False, rng=random.Random(9),
                                          bayes=BayesSidecar(db, opponent_id="cpu", game_type="cpu", mode="shadow")))
    shadow.session_id = plain.session_id               # the live mix is seeded per game; same game, same draw
    for raw in DRIVE[:6]:
        a, b = plain.call_only(raw), shadow.call_only(raw)
        assert a["call_text"] == b["call_text"]


# ------------------------------------------------------------------ 2) optional pre-snap shell
@pytest.mark.parametrize("raw,want", [("1-High", "one_high"), ("2hi", "two_high"), ("0-high", "zero_high"),
                                      ("one_high", "one_high"), ("Unknown", None), ("skip", None), ("", None),
                                      (None, None), ("cover 3", None)])
def test_shell_normalization_never_guesses(raw, want):
    assert tm.normalize_shell(raw) == want


def test_shell_claim_hit_is_none_without_an_observed_shell():
    kb = kbm.load()
    s = next(x for x in kb.setups.values() if "Cover 0" in x.claimed_coverages)
    assert kbm.coverage_claim_hit(s, None) is None
    assert kbm.coverage_claim_hit(s, "zero_high") == 1.0


def test_submitting_without_shell_or_override_is_unchanged_and_never_blocks(tmp_path):
    db, side, sess, ctrl = _game(tmp_path)
    ctrl.call_only(DRIVE[0])
    for i in range(1, 5):
        out = ctrl.result_and_call(outcome="+3", sit_raw=DRIVE[i])        # exactly what the old page posts
        assert out["ok"] and out["logged"]["executed_status"] == "identified"
    rows = _decisions(db, ctrl.session_id)
    assert all(r["presnap_shell"] is None for r in rows)
    assert [r["execution_status"] for r in rows[:4]] == ["attested_default"] * 4


# ------------------------------------------------------------------ 3) live page UI (CFB only) + Madden untouched
def test_live_page_has_shell_chips_and_override_picker_for_cfb_only(tmp_path):
    db, side, sess, ctrl = _game(tmp_path)
    ctrl.call_only(DRIVE[0])
    html = render_live_html(ctrl)
    for frag in ('id="shell-chips"', 'data-v="one_high"', 'data-v="two_high"', 'data-v="zero_high"', ">Skip<",
                 'id="exec-setup"', "presnap_shell:", "executed_setup_id:", "cfbResetSnapInputs"):
        assert frag in html, frag
    st = ctrl.state()
    assert st["presnap_shell_input"] is True
    opts = st["override_options"]
    assert opts and opts[0]["id"] == ctrl.last_call.scheme_variant["variant_id"]
    assert {o["id"] for o in opts} >= {c for c in ctrl.last_call.scheme_variant["candidates"] if c in kbm.load().setups}
    madden = LivePlayController(db=db, opponent_id="cpu", make_call=lambda sit, **k: None,
                                parse_situation=parse_situation, learn_summary=lambda: "", brand="Madden 27",
                                play_cmd="x", dynasty="d", cpu_only=True)
    mh = render_live_html(madden)
    assert 'id="shell-chips"' not in mh and 'id="exec-setup"' not in mh
    assert madden.state()["override_options"] == [] and madden.state()["presnap_shell_input"] is False


# ------------------------------------------------------------------ 4) CPU lab mode, simulated game
@pytest.mark.parametrize("tracking", ["v1", "v2"])
def test_cpu_lab_simulated_game_end_to_end(tmp_path, tracking):
    db, side, sess, ctrl = _game(tmp_path, mode="cpu-lab", seed=11, lab_tracking=tracking)
    assert "EXPERIMENTAL" in side.banner() and "rollback" in side.banner()
    q0 = tm.load_queue(db.conn)
    assert q0 and q0["items"]                                       # queue built from this DB's evidence
    arms = {a["setup_id"] for it in q0["items"] if it.get("status") == "active" for a in it.get("arms", [])}
    cat = mo.catalog()
    ctrl.call_only(DRIVE[0])
    calls = [ctrl.last_call]
    rng = random.Random(4)
    for i in range(1, len(DRIVE)):
        out = ctrl.result_and_call(outcome=rng.choice(["+6", "+11", "incomplete", "+2", "-3"]), sit_raw=DRIVE[i])
        assert out["ok"]
        calls.append(ctrl.last_call)
        if ctrl.last_call.formation.lower().startswith("gun"):
            assert _gun_path(ctrl)                                      # shortest Shotgun click path still shown
    rows = _decisions(db, ctrl.session_id)
    assert len(rows) == len(calls)
    assert not side.disabled, side.error
    for r, call in zip(rows, calls):
        sv = call.scheme_variant
        assert r["active"] == 1 and r["mode"] == "cpu-lab" and r["shown_variant_id"] == r["bayes_variant_id"]
        assert sv["variant_id"] == r["shown_variant_id"] and sv["variant_id"] in sv["candidates"]
        v = cat.get(sv["variant_id"])
        assert v is not None and v.allowed_at(r["yardline"])
        mo.revalidate_call(call, r["yardline"])                         # existing legality check passes
        if r["shown_variant_id"] != r["live_variant_id"]:
            assert call.call_label == "EXPERIMENTAL" and "BAYES CPU LAB" in call.rationale
        text = call.format()
        assert "ADJUSTMENTS (all, in order):" in text and "FORMATION:" in text and "BASE PLAY:" in text
        cands = json.loads(r["candidates_json"])
        assert sum(c[1] for c in cands) == pytest.approx(1.0, abs=1e-4)
        assert r["shown_propensity"] == pytest.approx({c[0]: c[1] for c in cands}[r["shown_variant_id"]], abs=1e-6)
    linked = [r for r in rows if r["snap_id"] is not None]
    assert len(linked) == len(rows) - 1                                 # last call still waiting for its result
    # queue progression: an explicit override onto a queue arm counts toward that experiment immediately
    arm = sorted(arms)[0]
    out = ctrl.result_and_call(outcome="+5", sit_raw="1&10 my 30", executed_status="used_different",
                               verify_touched=True, executed_setup_id=arm)
    assert out["logged"]["execution_mark"]["executed_variant_id"] == arm
    q1 = tm.load_queue(db.conn)
    if tracking == "v1":
        prog = [it for it in q1["items"] if it.get("progress") and arm in it["progress"]["new_snaps"]]
        assert prog and all(it["progress"]["new_snaps"][arm] >= 1 for it in prog)
    else:
        # cpu-lab v2 (CFB27-P3-EVAL v1.2): an override is recorded immediately but is NOT a randomized lab snap,
        # so it is tracked as lab_nonrandom and never feeds the budget (fix 5)
        prog = [it for it in q1["items"] if it.get("progress") and arm in it["progress"]["counts"]]
        assert prog and all(it["progress"]["counts"][arm]["lab_nonrandom_n"] >= 1 for it in prog)
        n_rand = sum(1 for r in _decisions(db, ctrl.session_id)
                     if r["snap_id"] and r["executed_variant_id"] == arm and r["executed_variant_id"] == r["shown_variant_id"])
        assert all(it["progress"]["counts"][arm]["lab_v2_n"] == n_rand for it in prog)
    assert all(it["status"] in ("active", "done", "passive", "blocked") for it in q1["items"])


def test_cpu_lab_rollback_off_is_the_plain_coach(tmp_path):
    db = CoachDB(tmp_path / "r.db")
    _seed_games(db)
    assert make_bayes_sidecar(argparse.Namespace(bayes_policy="off"), db, "cpu", team="Utah") is None
    plain = _ctrl(db, CivilSchemeSession(db, "cpu", defense_on=False, rng=random.Random(2)))
    out = plain.call_only(DRIVE[0])
    assert out["ok"] and plain.state()["override_options"]           # picker still offered; nothing else changes
    plain.result_and_call(outcome="+4", sit_raw=DRIVE[1], executed_status="used_different", verify_touched=True,
                          executed_setup_id=plain.state()["override_options"][-1]["id"], presnap_shell="2-High")
    n = db.conn.execute("SELECT name FROM sqlite_master WHERE name='cfb27_bayes_decisions'").fetchone()
    assert n is None or db.conn.execute("SELECT COUNT(*) FROM cfb27_bayes_decisions").fetchone()[0] == 0


# ------------------------------------------------------------------ 5) schema migration of a Phase 2 DB
def test_phase2_decisions_table_gains_phase3_columns_in_place(tmp_path):
    con = sqlite3.connect(tmp_path / "p2.db")
    old_ddl = tm.DECISIONS_DDL
    con.executescript(old_ddl)
    con.execute("INSERT INTO cfb27_bayes_decisions (ts, mode, shown_variant_id) VALUES ('2026-12-01T00:00:00+00:00','shadow','x')")
    con.commit()
    have0 = {r[1] for r in con.execute("PRAGMA table_info(cfb27_bayes_decisions)")}
    tm.ensure_schema(con)
    tm.ensure_schema(con)
    have1 = {r[1] for r in con.execute("PRAGMA table_info(cfb27_bayes_decisions)")}
    assert have0 < have1 and set(tm.PHASE3_COLUMNS) <= have1
    assert con.execute("SELECT COUNT(*) FROM cfb27_bayes_decisions").fetchone()[0] == 1


def test_resolve_setup_only_when_unique_or_picked():
    kb = kbm.load()
    multi = next(s for s in kb.setups.values() if len(kb.siblings(s.setup_id)) > 1)
    single = next(s for s in kb.setups.values() if len(kb.siblings(s.setup_id)) == 1)
    assert tm.resolve_setup(multi.formation, multi.base_play) is None
    assert tm.resolve_setup(multi.formation, multi.base_play, multi.setup_id) == multi.setup_id
    assert tm.resolve_setup(single.formation.upper(), single.base_play) == single.setup_id
    assert tm.resolve_setup("Not A Formation", "Nope") is None


# ------------------------------------------------------------------ 6) frozen protocol is pinned to its numbers
def test_frozen_protocol_doc_matches_protocol_module():
    from cfb_coach.cfb_bayes import ENGINE_VERSION
    from cfb_coach.cfb_bayes import experiments as ex
    from cfb_coach.cfb_bayes import protocol as pc
    from cfb_coach.cfb_bayes import validate as vd
    from cfb_coach.cfb_bayes.policy import CpuLabPolicy, HumanCompetePolicy
    doc = pc.DOC.read_text()
    assert pc.STATUS in doc and pc.PROTOCOL_ID in doc and "December 12, 2026" in doc and ENGINE_VERSION in doc
    assert pc.doc_sha256() and len(pc.doc_sha256()) == 64
    assert (pc.BOOT_REPS, pc.BOOT_SEED) == (vd.BOOT, 11) and f"{pc.BOOT_REPS} replicates, seed {pc.BOOT_SEED}" in doc
    assert ex.STOP == {"max_snaps_per_arm": 20, "p_best": 0.95, "ci90_width": 0.20}
    for frag in ("P(best) ≥ 0.95", "width ≤ 0.20", "≥ 20 new snaps", "≥ 8 games **and** ≥ 250", "Kish ESS ≥ 100",
                 "≤ +0.005", "< +0.010", "[0.7, 1.4]", "≥ 12 prospective CPU games and ≥ 400", "> −0.02"):
        assert frag in doc, frag
    lab, hum = CpuLabPolicy(), HumanCompetePolicy()
    assert (lab.beta, lab.floor, lab.tight_floor, lab.draws, lab.queue_mix) == (0.5, 0.6, 0.2, 400, 0.35)
    assert (hum.kappa, hum.margin, hum.temperature) == (0.5, 0.40, 0.12)


def test_gate1_statistical_check_reads_validate_results():
    from cfb_coach.cfb_bayes import protocol as pc
    from cfb_coach.cfb_bayes import validate as vd
    # validate.py reports improvement = LL(M4) - LL(model); the Phase 2 Season 1 numbers were +0.0045 [-0.0024, 0.0107]
    p2 = {"success_models": {vd.BAYES: {"d_logloss_vs_M4": 0.0045, "d_logloss_vs_M4_ci": [-0.0024, 0.0107],
                                        "cal_slope": [0.0, 1.14]}}}
    g = pc.gate1_statistical(p2)
    assert g["dll_vs_m4"] == -0.0045 and g["dll_ci"] == [-0.0107, 0.0024]
    assert g["non_inferior"] and g["calibrated"] and g["statistical_criteria_met"]
    worse = {"success_models": {vd.BAYES: {"d_logloss_vs_M4": -0.008, "d_logloss_vs_M4_ci": [-0.02, 0.004],
                                           "cal_slope": [0.0, 1.1]}}}
    assert pc.gate1_statistical(worse)["non_inferior"] is False
    uncal = {"success_models": {vd.BAYES: {"d_logloss_vs_M4": 0.004, "d_logloss_vs_M4_ci": [0.0, 0.008],
                                           "cal_slope": [0.0, 1.6]}}}
    assert pc.gate1_statistical(uncal)["calibrated"] is False
