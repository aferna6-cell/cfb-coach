"""CFB27-DEF2-NWT: the rules-only Phase 2 defensive coordinator (catalog v1.0, opt-in --defense-scheme p2-nwt).

Contract: catalog structure (2 formations, the 5 macros, 18 setups), offense-style cards (name-only where the PDF gives no buttons),
situation-only picks (opponent play/formation never needed), off by default, isolation from the 4-2-5 scheme / its tables / the
shadow sidecar, separate P2-EVAL log table, launcher flag behavior.
"""
from __future__ import annotations

import copy
import json
import os
import pathlib
import re
import sqlite3

import pytest

from cfb_coach.cfb_def2_nwt import LABEL, card as cardm, catalog, rules, telemetry
from cfb_coach.cfb_def2_nwt.coordinator import P2Call, P2Coordinator
from cfb_coach.cfb_scheme.live import CivilSchemeSession, ensure_opponent
from cfb_coach.situation import parse_situation

PKG = pathlib.Path(catalog.__file__).parent

@pytest.fixture(autouse=True)
def _restore_environ():
    """The CLI tests call main(), which sets process-wide mode env vars; restore them so later tests are unaffected."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)




def _db(tmp_path, name="p2.db"):
    from cfb_coach.db import CoachDB
    return CoachDB(tmp_path / name)


def _sit(raw, session="g1", **extras):
    sit = parse_situation(raw, default_side="defense")
    if not isinstance(sit.extras, dict):
        sit.extras = {}
    sit.extras["session_id"] = session
    sit.extras.update(extras)
    return sit


def _pick(raw, st=None, **extras):
    sit = _sit(raw, **extras)
    st = st or rules.State()
    pk = rules.pick_setup(rules.build_ctx(sit), rules.parse_observations(sit.raw), st, catalog.setups())
    return pk, st


# ---------------------------------------------------------------- catalog v1.0
def test_catalog_structure():
    cat = catalog.load()
    assert catalog.validate_catalog(cat) == []
    assert cat["catalog_version"] == "1.0" and cat["scheme_id"] == "CFB27-DEF2-NWT"
    assert len(cat["setups"]) == 18 and len(cat["packages"]) == 19
    assert {s["formation"] for s in cat["setups"]} == {"Nickel Wide", "3-4 Tite"}
    used = {n for s in cat["setups"] for ln in s["lines"] if ln["k"] == "macro" for n in ln["names"]}
    assert used <= set(catalog.MACROS) and len(catalog.MACROS) == 5
    assert all(s["play"] for s in cat["setups"])
    nomacro = {s["setup_id"] for s in cat["setups"] if not any(ln["k"] == "macro" for ln in s["lines"])}
    assert nomacro == {"nw.heavy_run", "nw.redzone", "t34.uc_run"}          # the PDF lists no macro for these three


def _mutations(cat):
    m = copy.deepcopy(cat); m["formations"].append("3-3-5 Penny"); yield "third formation", m
    m = copy.deepcopy(cat); m["setups"][0]["formation"] = "3-3-5 Penny"; yield "setup in a third formation", m
    m = copy.deepcopy(cat); m["macros"].append("Extra Macro"); yield "sixth macro", m
    m = copy.deepcopy(cat)
    next(ln for ln in m["setups"][0]["lines"] if ln["k"] == "macro")["names"] = ["Not A Macro"]; yield "macro outside the five", m
    m = copy.deepcopy(cat); m["setups"][0]["play"] = ""; yield "setup without a play", m
    m = copy.deepcopy(cat); m["setups"][0]["lines"] = [ln for ln in m["setups"][0]["lines"] if ln["k"] != "macro"]; yield "setup without a macro", m
    m = copy.deepcopy(cat); m["setups"].pop(); yield "17 setups", m
    m = copy.deepcopy(cat); m["setups"][1]["lines"].append({"k": "adj", "label": "Press", "buttons": "hold L2 → LS Down"}); yield "PlayStation token", m
    m = copy.deepcopy(cat); m["setups"][1]["lines"].append({"k": "adj", "label": "x [input unverified]"}); yield "verification tag", m


def test_validator_rejects_structural_breakage():
    cat = catalog.load()
    for name, bad in _mutations(cat):
        assert catalog.validate_catalog(bad), name


def test_cards_use_the_pdf_buttons_and_stay_name_only_where_the_pdf_gives_none():
    cs = catalog.setups()
    c = cardm.render(cs["nw.five_wide"])
    assert "Man #3 receiver on TE: Y → LT → A" in c.lines and "Conservative: hold LT → D-pad Up" in c.lines
    c = cardm.render(cs["t34.gun_run"], {"hb_right"})
    assert "If RB right: Slant DL to RB: RS Left → LS Right" in c.lines
    assert "Flip play so blitzing LB is opposite HB" in c.lines                 # PDF names it, gives no buttons -> name only
    assert "If RB left: Slant DL to RB" in cardm.render(cs["t34.gun_run"], {"hb_left"}).lines
    assert not any("unverified" in x.lower() or "competitive" in x.lower() for s in cs.values() for x in cardm.render(s).lines)
    assert "Soft squats aggressive" in " ".join(cardm.render(cs["nw.five_wide"]).lines)
    assert "Stunt: Texas 4 Man" in cardm.render(cs["nw.c4palms_base"]).lines


def test_card_format_user_only_if_listed_and_macro_picks():
    cs = catalog.setups()
    c = cardm.render(cs["nw.base_blitz"])
    assert c.user is None and not any(x.startswith("User:") for x in c.lines)    # the PDF lists no user here
    assert c.lines[0] == "Macro: C3 Cloud Left or C3 Cloud Right (by slot corner side)"
    assert cardm.render(cs["nw.base_blitz"], {"slot_right"}).lines[0] == "Macro: C3 Cloud Right"
    assert cardm.render(cs["t34.c3cloud"], {"strength_left"}).macro == "C3 Cloud Left"
    assert cardm.render(cs["t34.rz10"]).user == "User: take short routes away"
    pal = cardm.render(cs["nw.c4palms_base"], {"two_by_two"})
    assert "If 2x2: User: quarter flat opposite RB" in pal.lines and not any("3x1" in x for x in pal.lines)
    t = cardm.render(cs["t34.base_cov1"], {"three_by_one"})
    assert "User: weakside safety" not in t.lines                                   # superseded by the trips line


def test_no_guide_lines_for_user_switch_macro_or_stunts():
    for s in catalog.setups().values():
        text = " ".join(cardm.render(s).lines).lower()
        assert "switch user" not in text and "select macro" not in text


# ---------------------------------------------------------------- rules: situation only
@pytest.mark.parametrize("raw,setup", [
    ("1&goal my 4", {"t34.rz10", "nw.redzone"}), ("2&5 my 8", {"t34.rz10", "nw.redzone"}),
    ("1&10 my 15", {"t34.base_cov1"}), ("2&7 my 20", {"t34.base_cov1"}),
])
def test_red_zone_rules(raw, setup):
    assert _pick(raw)[0].setup_id in setup


def test_defensive_yardline_is_yards_from_our_goal():
    assert _pick("1&10 opp 15")[0].rule_id == "EARLY_DOWN"          # their 15 = our 85: not our red zone
    assert _pick("1&10 my 15")[0].rule_id == "RZ_11_20"


def test_situation_only_pick_needs_no_observation_and_ignores_the_opponents_play():
    plain = _pick("3&9 my 40 score 10-17 q4")[0]
    hinted_sit = _sit("3&9 my 40 score 10-17 q4")
    hinted_sit.coverage_hint, hinted_sit.concept_hint = "cover 3", "mesh"
    ctx = rules.build_ctx(hinted_sit)
    again = rules.pick_setup(ctx, rules.parse_observations(hinted_sit.raw), rules.State(), catalog.setups())
    assert plain.setup_id == again.setup_id and plain.rule_id == "LATE_TRAIL_PASS_DOWN"


@pytest.mark.parametrize("raw,rule", [
    ("2&1 my 45", "SHORT_YARDAGE"), ("3&10 my 40", "PASS_DOWN"), ("3&10 my 40 score 24-17 q4", "LATE_LEAD"),
    ("1&10 my 30", "EARLY_DOWN"), ("1&10 my 30 q4 2min score 3-0", "LATE_LEAD"),
])
def test_down_distance_score_rules(raw, rule):
    assert _pick(raw)[0].rule_id == rule


@pytest.mark.parametrize("raw,setup", [
    ("1&10 my 40 empty", "nw.five_wide"), ("1&10 my 40 bunch", "nw.c2match"), ("1&10 my 40 rpo", "t34.rpo1"),
    ("1&10 my 40 i-form", "nw.heavy_run"), ("1&10 my 40 qb draw", "nw.heavy_run"),
    ("2&5 my 40 uc run", "t34.uc_run"), ("2&5 my 40 gun run", "nw.gun_run"),
])
def test_optional_looks_refine_the_pick(raw, setup):
    assert _pick(raw)[0].setup_id == setup


def test_all_18_setups_are_reachable():
    seen = set()
    raws = ["1&goal my 3", "1&10 my 15", "1&10 my 40 empty", "1&10 my 40 bunch", "1&10 my 40 rpo", "1&10 my 40 heavy",
            "2&5 my 40 uc run", "2&5 my 40 gun run", "2&1 my 45", "3&10 my 40 score 24-17 q4", "3&10 my 40", "1&10 my 40",
            "3&10 my 40 score 10-17 q4"]
    st = rules.State()
    for _ in range(12):
        for raw in raws:
            sit = _sit(raw)
            pk = rules.pick_setup(rules.build_ctx(sit), rules.parse_observations(sit.raw), st, catalog.setups())
            rules.commit(st, pk)
            seen.add(pk.setup_id)
    assert seen == set(catalog.setups())


def test_repetition_guard_and_determinism():
    def run():
        st, out = rules.State(), []
        for _ in range(14):
            pk = rules.pick_setup(rules.build_ctx(_sit("1&10 my 40")), frozenset(), st, catalog.setups())
            rules.commit(st, pk)
            out.append(pk.setup_id)
        return out
    a = run()
    assert a == run()
    assert all(x != y for x, y in zip(a, a[1:])) and len(set(a)) >= 6          # never back to back; real variety
    st = rules.State()
    plays = []
    for _ in range(4):
        pk = rules.pick_setup(rules.build_ctx(_sit("2&5 my 40 uc run")), rules.parse_observations("uc run"), st, catalog.setups())
        rules.commit(st, pk); plays.append(pk.play)
    assert plays == ["Saw Blitz 0", "Hot Blitz 3", "Saw Blitz 0", "Hot Blitz 3"]


# ---------------------------------------------------------------- session wiring, display, logging, isolation
def test_library_default_session_is_the_unchanged_4_2_5_scheme(tmp_path):
    db = _db(tmp_path)
    try:
        ensure_opponent(db, "cfb27civ_t", "T")
        s = CivilSchemeSession(db, "cfb27civ_t")
        assert s.p2 is None
        call = s(_sit("1&10 my 40"))
        assert call.ravens_defense["status"] == "CALL" and call.formation.startswith("4-2-5")
        assert not hasattr(call, "p2_nwt")
        tables = {r[0] for r in db.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert telemetry.TABLE not in tables                                   # the new table exists only when the flag is used
    finally:
        db.close()


def test_flag_routes_defense_only_and_labels_the_call(tmp_path):
    db = _db(tmp_path)
    try:
        ensure_opponent(db, "cfb27civ_t", "T")
        s = CivilSchemeSession(db, "cfb27civ_t", defense_scheme="p2-nwt")
        call = s(_sit("3&9 my 40", quarter=2))
        assert isinstance(call, P2Call) and call.side == "defense"
        assert call.formation in catalog.FORMATIONS and call.call_label == "HEURISTIC"
        assert not getattr(call, "ravens_defense", None)
        assert LABEL in call.format() and "HEURISTIC" in call.format() and call.format().startswith(call.headline())
        off = s(parse_situation("2&5 opp 40", default_side="offense"))
        assert off.side == "offense" and not isinstance(off, P2Call)               # offense untouched
        n = db.conn.execute("SELECT COUNT(*) FROM cfb27_civil_calls WHERE side='defense'").fetchone()[0]
        assert n == 0                                                              # nothing in the 4-2-5 table
    finally:
        db.close()


def test_logging_is_separate_and_execution_evidence_attaches(tmp_path):
    db = _db(tmp_path)
    try:
        ensure_opponent(db, "cfb27civ_t", "T")
        s = CivilSchemeSession(db, "cfb27civ_t", defense_scheme="p2-nwt")
        c = s(_sit("2&8 my 35 score 7-10 q3 slot left", quarter=3))
        row = dict(db.conn.execute(f"SELECT * FROM {telemetry.TABLE}").fetchone())
        assert row["setup_id"] == c.p2_nwt["setup_id"] and row["scheme_id"] == "CFB27-DEF2-NWT" and row["session_id"] == "g1"
        assert row["down"] == 2 and row["distance"] == 8 and row["yardline"] == 35 and row["quarter"] == 3
        assert json.loads(row["obs_json"]) == ["slot_left"] and row["rule_id"] == "PASS_DOWN"
        mark = s.record_defense_execution(session_id="g1", shown_call_id=None, executed_status="used_recommended",
                                          verify_touched=True, standing_attested=False)
        assert mark and dict(db.conn.execute(f"SELECT executed_status FROM {telemetry.TABLE}").fetchone())["executed_status"] == "used_recommended"
        assert db.conn.execute("SELECT COUNT(*) FROM cfb27_civil_calls WHERE side='defense'").fetchone()[0] == 0
    finally:
        db.close()


def test_override_picker_and_setup_resolution(tmp_path):
    db = _db(tmp_path)
    try:
        s = CivilSchemeSession(db, "cfb27civ_t", defense_scheme="p2-nwt")
        c = s(_sit("1&10 my 40"))
        opts = s.override_options(c)
        assert len(opts) == 18 and opts[0]["id"] == "p2d." + c.p2_nwt["setup_id"]
        assert all(s.resolve_setup(o["id"]) == (o["formation"], o["play"].split(" / ")[0]) for o in opts)
        assert s.resolve_setup("p2d.nope") is None
    finally:
        db.close()


def test_live_page_shows_the_card_block_and_label(tmp_path):
    from cfb_coach.cfb_scheme import book as bk
    from cfb_coach.cfb_scheme.cli import book_info
    from cfb_coach.live_server import LivePlayController
    db = _db(tmp_path)
    try:
        ensure_opponent(db, "cfb27civ_t", "T")
        sess = CivilSchemeSession(db, "cfb27civ_t", defense_scheme="p2-nwt")
        ctrl = LivePlayController(db=db, opponent_id="cfb27civ_t", make_call=sess, parse_situation=parse_situation,
                                  learn_summary=lambda: "", brand="CFB 27 Dynasty · civil book", dynasty="civil",
                                  enable_execution_verify=True, standing_execution_attestation=True,
                                  standing_defense_attestation=True, layout="madden",
                                  book_info=lambda: book_info(bk.load(), cpu=False, team="Utah"))
        ctrl.start()
        out = ctrl.call_only("d 3&9 my 40 2x2", side="defense", quarter=2)
        assert out["ok"]
        rec = out["state"]["pending_recommendation"]
        assert rec["formation"] in catalog.FORMATIONS and "HEURISTIC" in rec["variation"]
        assert re.search(r"^1\) ", rec["variation_block"], re.M) and "why: " in rec["variation_block"]
        assert out["state"]["override_options"][0]["id"].startswith("p2d.")
        # closing the snap logs it and attaches execution evidence without touching the 4-2-5 tables
        ctrl._log_pending_result("incomplete", executed_status="used_recommended", verify_touched=True)
        assert db.conn.execute(f"SELECT executed_status FROM {telemetry.TABLE}").fetchone()[0] == "used_recommended"
        assert db.conn.execute("SELECT COUNT(*) FROM cfb27_def_shadow_decisions").fetchone()[0] == 0 \
            if "cfb27_def_shadow_decisions" in {r[0] for r in db.conn.execute("SELECT name FROM sqlite_master")} else True
    finally:
        db.close()


def test_eval_loader_links_calls_to_snaps_read_only(tmp_path):
    from cfb_coach.cfb_scheme import book as bk
    from cfb_coach.cfb_scheme.cli import book_info
    from cfb_coach.live_server import LivePlayController
    db = _db(tmp_path)
    ensure_opponent(db, "cfb27civ_t", "T")
    sess = CivilSchemeSession(db, "cfb27civ_t", defense_scheme="p2-nwt")
    ctrl = LivePlayController(db=db, opponent_id="cfb27civ_t", make_call=sess, parse_situation=parse_situation,
                              learn_summary=lambda: "", brand="b", dynasty="civil", enable_execution_verify=True,
                              layout="madden", book_info=lambda: book_info(bk.load(), cpu=False, team="Utah"))
    ctrl.start()
    ctrl.call_only("d 2&6 my 45", side="defense", quarter=1)
    ctrl._log_pending_result("+4")
    path = str(db.path)
    db.close()
    rows = telemetry.eval_rows(path)
    assert len(rows) == 1 and rows[0]["setup_id"] and rows[0].get("snap_id")


def test_p2_code_does_not_import_the_4_2_5_or_shadow_modules():
    for f in PKG.glob("*.py"):
        src = f.read_text()
        for banned in ("cfb_def_bayes", "ravens_defense", "madden_defense", "cfb_bayes", "def_shadow"):
            assert not re.search(r"^\s*(?:from|import)\s+\S*" + banned, src, re.M), (f.name, banned)
    assert "cfb27_civil_calls" not in (PKG / "telemetry.py").read_text().split('"""', 2)[2]


# ---------------------------------------------------------------- launcher flag
def _parse(argv):
    from cfb_coach.cli import build_parser
    return build_parser().parse_args(argv)


def test_flag_values_and_default_resolution():
    from cfb_coach.cfb_scheme.cli import resolve_defense_scheme as res
    assert _parse(["play", "--game", "cfb27", "--civil-scheme-only", "-o", "x"]).defense_scheme is None
    for v in ("p2-nwt", "425"):
        assert _parse(["play", "--game", "cfb27", "--civil-scheme-only", "-o", "x", "--defense-scheme", v]).defense_scheme == v
    with pytest.raises(SystemExit):
        _parse(["play", "--game", "cfb27", "--civil-scheme-only", "-o", "x", "--defense-scheme", "nope"])
    assert res(None, cpu=False)[0] == "p2-nwt"           # human games: the new default
    assert res("425", cpu=False)[0] is None              # rollback to the 4-2-5 scheme
    assert res(None, cpu=True)[0] is None                # CPU games unchanged
    assert res("p2-nwt", cpu=True)[0] == "p2-nwt"        # explicit only


def _once(tmp_path, capsys, opp, *extra, sit="d 3&8 my 40"):
    from cfb_coach.cli import main
    argv = ["play", "--game", "cfb27", "-o", opp, "--civil-scheme-only", "--db", str(tmp_path / "x.db"), "--once", sit, *extra]
    assert main(argv) == 0
    return capsys.readouterr().out


def test_human_default_is_p2_nwt_and_says_so(tmp_path, capsys):
    out = _once(tmp_path, capsys, "Wake Forest")
    assert "DEFENSE SCHEME: p2-nwt" in out and "default for human games" in out and "--defense-scheme 425" in out
    assert "DEFENSE CONTROLLER: " + LABEL in out and "LABEL: " + LABEL in out and "Macro:" in out
    assert "RAVENS_DEFENSE_ML" not in out and "DEF BAYES ENGINE: not used" in out


def test_425_rollback_runs_the_unchanged_4_2_5_scheme(tmp_path, capsys):
    out = _once(tmp_path, capsys, "Wake Forest", "--defense-scheme", "425")
    assert "DEFENSE SCHEME: 4-2-5 Zone Pressure, 17 calls (--defense-scheme 425 (rollback))" in out
    assert "RAVENS_DEFENSE_ML" in out and "DEF2-NWT" not in out and "DEF BAYES ENGINE: not used" not in out


def test_cpu_games_are_unchanged(tmp_path, capsys):
    out = _once(tmp_path, capsys, "cpu", "--cpu-defense")                    # CPU + --cpu-defense: still the 4-2-5 scheme
    assert "DEFENSE SCHEME: 4-2-5 Zone Pressure, 17 calls (CPU game default (unchanged))" in out and "RAVENS_DEFENSE_ML" in out
    assert "DEF2-NWT" not in out
    out = _once(tmp_path, capsys, "cpu", sit="1&10 my 25")                    # CPU, offense-only default
    assert "DEFENSE: OFF" in out and "DEFENSE SCHEME: OFF" in out and "DEF2-NWT" not in out


def test_no_civil_defense_human_game_is_offense_only(tmp_path, capsys):
    out = _once(tmp_path, capsys, "Wake Forest", "--no-civil-defense", sit="1&10 my 25")
    assert "DEFENSE SCHEME: OFF" in out and "DEF BAYES ENGINE: not used" not in out


def test_live_page_header_names_the_active_defense(tmp_path, monkeypatch):
    from cfb_coach import live_server
    seen = {}
    monkeypatch.setattr(live_server, "run_live_server", lambda ctrl, **k: seen.update(label=ctrl.dynasty_label) or 0)
    from cfb_coach.cli import main
    base = ["play", "--game", "cfb27", "-o", "Wake Forest", "--civil-scheme-only", "--db", str(tmp_path / "h.db")]
    assert main(base) == 0 and "defense: DEF2-NWT" in seen["label"]
    assert main(base + ["--defense-scheme", "425"]) == 0 and "defense: 4-2-5 Zone Pressure" in seen["label"]


def test_p2_refused_with_cpu_lab_and_without_civil(tmp_path):
    from cfb_coach.cli import main
    with pytest.raises(SystemExit):
        main(["play", "--game", "cfb27", "-o", "cpu", "--civil-scheme-only", "--db", str(tmp_path / "a.db"), "--once", "1&10 my 25",
              "--bayes-policy", "cpu-lab", "--defense-scheme", "p2-nwt"])
    # CPU lab v2 itself (no flag) still starts and is offense-only
    assert main(["play", "--game", "cfb27", "-o", "cpu", "--civil-scheme-only", "--db", str(tmp_path / "b.db"), "--once", "1&10 my 25",
                 "--bayes-policy", "cpu-lab"]) == 0
