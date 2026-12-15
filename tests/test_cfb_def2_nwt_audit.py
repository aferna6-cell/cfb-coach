"""CFB27-DEF2-NWT readiness audit tests: all 19 packages, every conditional branch, all 5 macros, no contradictory or impossible
sequences, the full situation grid, and read-only preservation of historical 4-2-5 defensive rows."""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import re

import pytest

from cfb_coach.cfb_def2_nwt import card as cardm, catalog, rules, telemetry
from cfb_coach.cfb_scheme.live import CivilSchemeSession, ensure_opponent
from cfb_coach.situation import parse_situation

# The PDF's 19 tactical packages -> the setup that implements each (T34-19 shares the Base Coverage 1 setup).
PACKAGE_MAP = {
    "NW-01": "nw.c4palms_base", "NW-02": "nw.base_blitz", "NW-03": "nw.c3cloud_base", "NW-04": "nw.c2match",
    "NW-05": "nw.heavy_run", "NW-06": "nw.gun_run", "NW-07": "nw.five_wide", "NW-08": "nw.redzone",
    "T34-09": "t34.base_blitz", "T34-10": "t34.base_cov1", "T34-11": "t34.c3cloud", "T34-12": "t34.gun_run",
    "T34-13": "t34.uc_run", "T34-14": "t34.adv_blitz1", "T34-15": "t34.adv_blitz2", "T34-16": "t34.adv_cov",
    "T34-17": "t34.rpo1", "T34-18": "t34.rz10", "T34-19": "t34.base_cov1",
}
CS = catalog.setups()
ALL_KEYS = sorted({k for s in CS.values() for ln in s["lines"] if ln["k"] == "if" for k in ln.get("keys") or []})

@pytest.fixture(autouse=True)
def _restore_environ():
    """The CLI tests call main(), which sets process-wide mode env vars; restore them so later tests are unaffected."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)




def _sit(raw, **extras):
    sit = parse_situation(raw, default_side="defense")
    if not isinstance(sit.extras, dict):
        sit.extras = {}
    sit.extras["session_id"] = "g1"
    sit.extras.update(extras)
    return sit


def _db(tmp_path, name="a.db"):
    from cfb_coach.db import CoachDB
    return CoachDB(tmp_path / name)


# ---------------------------------------------------------------- 19 packages
def test_package_map_is_complete_and_exact():
    pk = {p["package_id"]: p for p in catalog.load()["packages"]}
    assert set(pk) == set(PACKAGE_MAP) and len(PACKAGE_MAP) == 19
    for pid, sid in PACKAGE_MAP.items():
        assert pk[pid]["setup_ids"] == [sid], pid
        assert sid in CS and CS[sid]["formation"] == ("Nickel Wide" if pid.startswith("NW") else "3-4 Tite")
        assert pid in CS[sid]["package_ids"]
    assert set(PACKAGE_MAP.values()) == set(CS) and len(set(PACKAGE_MAP.values())) == 18


@pytest.mark.parametrize("pid,sid", sorted(PACKAGE_MAP.items()))
def test_every_package_renders_a_full_card(pid, sid):
    c = cardm.render(CS[sid])
    assert c.title.startswith(CS[sid]["formation"]) and c.lines
    if CS[sid]["macro_in_pdf"]:
        assert c.lines[0].startswith("Macro: ")


def _obs_for(sid):
    """Observations that make the picker choose this setup (situation + optional looks)."""
    return {
        "nw.c4palms_base": ("1&10 my 40", None), "nw.base_blitz": ("1&10 my 40", None), "nw.c3cloud_base": ("1&10 my 40", None),
        "nw.c2match": ("1&10 my 40 bunch", None), "nw.heavy_run": ("1&10 my 40 i-form", None), "nw.gun_run": ("2&5 my 40 gun run", None),
        "nw.five_wide": ("1&10 my 40 empty", None), "nw.redzone": ("1&goal my 4", None), "t34.base_blitz": ("1&10 my 40", None),
        "t34.base_cov1": ("1&10 my 15", None), "t34.c3cloud": ("1&10 my 40", None), "t34.gun_run": ("2&5 my 40 gun run", None),
        "t34.uc_run": ("2&5 my 40 uc run", None), "t34.adv_blitz1": ("3&10 my 40", None), "t34.adv_blitz2": ("3&10 my 40", None),
        "t34.adv_cov": ("1&10 my 40", None), "t34.rpo1": ("1&10 my 40 rpo", None), "t34.rz10": ("1&goal my 4", None),
    }[sid][0]


@pytest.mark.parametrize("sid", sorted(CS))
def test_every_setup_is_reachable_by_the_picker(sid):
    raw = _obs_for(sid)
    st = rules.State()
    seen = set()
    for _ in range(14):                                   # rotation visits every candidate of the rule
        sit = _sit(raw)
        pk = rules.pick_setup(rules.build_ctx(sit), rules.parse_observations(sit.raw), st, CS)
        rules.commit(st, pk)
        seen.add(pk.setup_id)
    assert sid in seen, (sid, seen)


# ---------------------------------------------------------------- every conditional branch
def _ifs():
    for sid, s in CS.items():
        for i, ln in enumerate(s["lines"]):
            if ln["k"] == "if":
                yield pytest.param(sid, i, id="%s#%d" % (sid, i))


def test_conditional_branch_count_is_25():
    assert len(list(_ifs())) == 25


@pytest.mark.parametrize("sid,i", list(_ifs()))
def test_every_conditional_branch_shows_when_its_look_is_typed(sid, i):
    s = CS[sid]
    ln = s["lines"][i]
    keys = ln.get("keys") or []
    macro_pick = bool(ln.get("group")) and any(m["k"] == "macro" and m.get("pick_by") == ln.get("group") for m in s["lines"])
    for obs in ([set(keys)] if keys else [set()]):
        lines = cardm.render(s, obs).lines
        if macro_pick:
            # the macro line itself carries the answer (never both clouds at once)
            want = ln["text"].replace("Macro: ", "")
            assert any(x == "Macro: " + want for x in lines), (lines, want)
        else:
            assert "If %s: %s" % (ln["if"], ln["text"]) in lines, lines
    if keys and not macro_pick:
        other = cardm.render(s, set()).lines
        assert "If %s: %s" % (ln["if"], ln["text"]) in other      # unresolved: every branch is shown


def test_non_selected_siblings_are_hidden_once_a_look_is_typed():
    c = cardm.render(CS["nw.c4palms_base"], {"three_by_one"}).lines
    assert "If 3x1: User: safety on solo side" in c and not any(x.startswith(("If 2x2", "If 4 strong")) for x in c)
    c = cardm.render(CS["t34.uc_run"], {"blitz_right"}).lines
    assert any(x.startswith("If blitzing LB from right") for x in c) and not any("from left" in x for x in c)


# ---------------------------------------------------------------- macros, stunts, contradictions, impossible sequences
def test_all_five_macros_render():
    seen = set()
    for s in CS.values():
        for obs in (set(), {"slot_left"}, {"slot_right"}, {"strength_left"}, {"strength_right"}):
            for x in cardm.render(s, obs).lines:
                m = re.match(r"Macro: (.+)", x)
                if m:
                    for name in catalog.MACROS:
                        if name in m.group(1):
                            seen.add(name)
    assert seen == set(catalog.MACROS)


def test_macro_lines_are_never_contradictory():
    for sid, s in CS.items():
        for obs in itertools.chain([set()], ({k} for k in ALL_KEYS)):
            lines = cardm.render(s, obs).lines
            macros = [x for x in lines if x.startswith("Macro: ")]
            assert len(macros) <= 1, (sid, lines)
            if macros and "Cloud Left" in macros[0] and "Cloud Right" in macros[0]:
                pick = next(m["pick_by"] for m in s["lines"] if m["k"] == "macro")
                assert " or " in macros[0] and not obs & {pick + "_left", pick + "_right"}       # an either/or prompt, never both applied
            for side in ("left", "right"):
                other = "Right" if side == "left" else "Left"
                if macros and "Cloud" in macros[0]:
                    pick = next(m["pick_by"] for m in s["lines"] if m["k"] == "macro")
                    if obs == {pick + "_" + side}:
                        assert "Cloud " + side.capitalize() in macros[0] and "Cloud " + other not in macros[0]


def test_formation_macro_and_stunt_compatibility():
    for sid, s in CS.items():
        nw = s["formation"] == "Nickel Wide"
        macros = {n for ln in s["lines"] if ln["k"] == "macro" for n in ln["names"]}
        stunts = [ln["text"] for ln in s["lines"] if ln["k"] == "stunt"]
        text = " ".join(cardm.render(s).lines)
        if not nw:
            assert not stunts and "Texas" not in text and "Pirate" not in text, sid      # 3-man front: no DL stunts
            assert not macros & {"Base Stunt", "Cover 2 Match"}, sid
        else:
            assert "34 Base" not in macros, sid
        if "Texas 4 Man" in text:
            assert nw, sid                                                               # Texas 4 Man needs 4 down linemen


def test_no_line_combines_slant_and_shift_and_branches_do_not_mix():
    for sid, s in CS.items():
        for obs in itertools.chain([set()], ({k} for k in ALL_KEYS)):
            for x in cardm.render(s, obs).lines:
                assert not (re.search(r"slant", x, re.I) and re.search(r"shift", x, re.I)), (sid, x)
    lines = cardm.render(CS["t34.uc_run"], set()).lines
    left = next(x for x in lines if "from left" in x)
    assert "Shift DL left" in left and "Shift LBs right" in left                      # DL and LBs shift opposite ways
    right = next(x for x in lines if "from right" in x)
    assert "Shift DL right" in right and "Shift LBs left" in right


def test_every_adjustment_with_buttons_uses_xbox_tokens_only_and_name_only_ones_have_none():
    ok = re.compile(r"^(?:hold )?(?:A|B|X|Y|LB|RB|LT|RT|LS (?:Up|Down|Left|Right)|RS (?:Up|Down|Left|Right)|D-pad (?:Up|Down|Left|Right)|[a-zA-Z# ]+)$")
    for s in CS.values():
        for ln in s["lines"]:
            if ln["k"] == "adj" and ln.get("buttons"):
                for part in re.split(r" → |; |= ", ln["buttons"]):
                    assert ok.match(part.strip()) or part.strip().startswith("spy"), (s["setup_id"], part)
    name_only = {(s["setup_id"], ln["label"]) for s in CS.values() for ln in s["lines"] if ln["k"] == "adj" and not ln.get("buttons")}
    assert name_only == {("t34.gun_run", "Flip play so blitzing LB is opposite HB"),
                         ("t34.rpo1", "Drag that hard flat outside the RPO wideout")}


# ---------------------------------------------------------------- full situation grid
DOWNS = [1, 2, 3, 4]
DIST = [1, 2, 4, 8, 12]
YARD = [3, 8, 15, 20, 30, 50, 70, 90]          # yards from OUR goal
SCORE = [None, (0, 24), (7, 10), (14, 14), (17, 14), (28, 10)]
QTRS = [(1, False), (2, False), (3, False), (4, False), (2, True), (4, True)]


def _grid():
    for d, n, y, sc, (q, two) in itertools.product(DOWNS, DIST, YARD, SCORE, QTRS):
        sit = _sit("%d&%d my %d" % (d, n, y) + (" 2min" if two else ""), quarter=q)
        if sc:
            sit.score_us, sit.score_them = sc
        yield d, n, y, sc, q, two, sit


def test_grid_every_cell_gets_a_legal_card_with_sane_red_zone_and_late_game_logic():
    forms, setups, cells = {}, {}, 0
    for d, n, y, sc, q, two, sit in _grid():
        ctx = rules.build_ctx(sit)
        pk = rules.pick_setup(ctx, rules.parse_observations(sit.raw), rules.State(), CS)
        c = cardm.render(CS[pk.setup_id], rules.parse_observations(sit.raw), pk.play)
        assert pk.setup_id in CS and c.lines and not catalog.validate_catalog(catalog.load())
        cells += 1
        forms[CS[pk.setup_id]["formation"]] = forms.get(CS[pk.setup_id]["formation"], 0) + 1
        setups[pk.setup_id] = setups.get(pk.setup_id, 0) + 1
        if y <= 10:
            assert pk.rule_id == "RZ_INSIDE_10" and pk.setup_id in ("t34.rz10", "nw.redzone")
        elif y <= 20:
            assert pk.rule_id == "RZ_11_20" and pk.setup_id == "t34.base_cov1"
        else:
            assert pk.rule_id not in ("RZ_INSIDE_10", "RZ_11_20")
            late = two or q >= 4
            if late and sc and sc[0] > sc[1] and not (n <= 2 and d >= 2):
                assert pk.rule_id == "LATE_LEAD" and pk.setup_id in ("t34.base_cov1", "nw.c2match", "nw.c3cloud_base", "t34.adv_cov", "t34.c3cloud")
    assert cells == len(DOWNS) * len(DIST) * len(YARD) * len(SCORE) * len(QTRS)
    assert set(forms) == {"Nickel Wide", "3-4 Tite"} and min(forms.values()) / cells > 0.25     # both formations used sensibly
    assert len(setups) >= 4                                   # first choice per cell; variety comes from the rotation (next test)


def test_rotating_sweep_of_the_grid_uses_the_whole_scheme_sensibly():
    st, used, forms, fam = rules.State(), {}, {"Nickel Wide": 0, "3-4 Tite": 0}, {"pressure": 0, "coverage": 0, "run": 0, "red zone": 0}
    pressure = {"t34.base_blitz", "nw.base_blitz", "t34.adv_blitz1", "t34.adv_blitz2", "t34.gun_run", "t34.uc_run", "t34.rpo1"}
    run = {"nw.heavy_run", "nw.gun_run", "t34.gun_run", "t34.uc_run"}
    n = 0
    for d, nn, y, sc, q, two, sit in _grid():
        pk = rules.pick_setup(rules.build_ctx(sit), rules.parse_observations(sit.raw), st, CS)
        rules.commit(st, pk)
        n += 1
        used[pk.setup_id] = used.get(pk.setup_id, 0) + 1
        forms[CS[pk.setup_id]["formation"]] += 1
        fam["red zone" if pk.rule_id.startswith("RZ") else "pressure" if pk.setup_id in pressure else "coverage"] += 1
    assert len(used) >= 12 and min(forms.values()) / n > 0.25
    assert fam["pressure"] / n > 0.15 and fam["coverage"] / n > 0.15


def test_grid_with_each_optional_look_only_changes_picks_the_documented_way():
    expect = {"empty": "nw.five_wide", "bunch": "nw.c2match", "rpo": "t34.rpo1"}
    for look, sid in expect.items():
        for y in (30, 50, 90):
            sit = _sit("2&6 my %d %s" % (y, look))
            pk = rules.pick_setup(rules.build_ctx(sit), rules.parse_observations(sit.raw), rules.State(), CS)
            assert pk.setup_id == sid


def test_no_opponent_play_or_formation_required():
    for d, n, y, sc, q, two, sit in itertools.islice(_grid(), 0, None, 37):
        sit.coverage_hint, sit.concept_hint = "cover 3", "mesh"
        a = rules.pick_setup(rules.build_ctx(sit), rules.parse_observations(sit.raw), rules.State(), CS)
        sit.coverage_hint, sit.concept_hint = None, None
        b = rules.pick_setup(rules.build_ctx(sit), rules.parse_observations(sit.raw), rules.State(), CS)
        assert a.setup_id == b.setup_id


# ---------------------------------------------------------------- telemetry: own version, separate rows, historical rows untouched
def _hash_rows(db, sql):
    h = hashlib.sha256()
    n = 0
    for r in db.conn.execute(sql):
        h.update(json.dumps([str(x) for x in tuple(r)]).encode())
        n += 1
    return n, h.hexdigest()


def test_snap_rows_carry_their_own_scheme_and_rules_version(tmp_path):
    db = _db(tmp_path)
    try:
        ensure_opponent(db, "cfb27civ_t", "T")
        s = CivilSchemeSession(db, "cfb27civ_t", defense_scheme="p2-nwt")
        s(_sit("2&8 my 35 score 7-10 q3 slot left", quarter=3))
        row = dict(db.conn.execute("SELECT * FROM " + telemetry.TABLE).fetchone())
        assert row["scheme_id"] == "CFB27-DEF2-NWT" and row["catalog_version"] == "1.0" and row["rules_version"] == "p2-nwt-rules-1.0"
        for col in ("setup_id", "situation_raw", "obs_json", "card_json", "down", "distance", "yardline", "quarter", "score_us", "score_them",
                    "executed_setup_id", "executed_status", "rule_id", "candidates_json"):
            assert col in row
        assert json.loads(row["card_json"])["lines"]                  # the shown adjustments, verbatim
    finally:
        db.close()


def test_historical_425_rows_are_unchanged_and_never_pooled(tmp_path):
    from cfb_coach.cfb_scheme.cli import book_info
    from cfb_coach.cfb_scheme import book as bk
    from cfb_coach.live_server import LivePlayController

    def ctrl(db, sess):
        c = LivePlayController(db=db, opponent_id="cfb27civ_t", make_call=sess, parse_situation=parse_situation,
                               learn_summary=lambda: "", brand="b", dynasty="civil", enable_execution_verify=True,
                               layout="madden", book_info=lambda: book_info(bk.load(), cpu=False, team="Utah"))
        c.start()
        return c

    db = _db(tmp_path)
    try:
        ensure_opponent(db, "cfb27civ_t", "T")
        old = ctrl(db, CivilSchemeSession(db, "cfb27civ_t"))
        for raw in ["d 1&10 my 40", "d 3&8 my 30", "d 2&5 opp 45", "d 1&10 my 25", "d 3&2 my 50"]:
            old.call_only(raw, side="defense", quarter=2)
            old._log_pending_result("+3", executed_status="used_recommended", verify_touched=True)
        snaps_sql = "SELECT * FROM snaps WHERE side='defense' ORDER BY id"
        calls_sql = "SELECT * FROM cfb27_civil_calls WHERE side='defense' ORDER BY id"
        before = (_hash_rows(db, snaps_sql), _hash_rows(db, calls_sql))
        assert before[0][0] == 5 and before[1][0] == 5
        new = ctrl(db, CivilSchemeSession(db, "cfb27civ_t", defense_scheme="p2-nwt"))
        for raw in ["d 1&10 my 40 2x2", "d 3&8 my 30", "d 1&goal my 4", "d 2&6 my 45 empty"]:
            new.call_only(raw, side="defense", quarter=3)
            new._log_pending_result("incomplete", executed_status="used_recommended", verify_touched=True)
        # the 5 historical 4-2-5 snaps + their call rows are byte-identical; nothing new went into the 4-2-5 call table
        first = "SELECT * FROM snaps WHERE side='defense' AND id <= %d ORDER BY id" % before[0][0]
        assert _hash_rows(db, "SELECT * FROM snaps WHERE side='defense' AND session_id=(SELECT session_id FROM snaps WHERE side='defense' ORDER BY id LIMIT 1) ORDER BY id")[0] == 5
        assert _hash_rows(db, calls_sql) == before[1]
        old_rows = _hash_rows(db, "SELECT * FROM snaps WHERE side='defense' AND our_call NOT LIKE '%DEF2-NWT%' ORDER BY id")
        assert old_rows == before[0]
        new_n = db.conn.execute("SELECT COUNT(*) FROM snaps WHERE side='defense' AND our_call LIKE '%DEF2-NWT%'").fetchone()[0]
        assert new_n == 4 and db.conn.execute("SELECT COUNT(*) FROM " + telemetry.TABLE).fetchone()[0] == 4
        sessions_old = {r[0] for r in db.conn.execute("SELECT DISTINCT session_id FROM snaps WHERE side='defense' AND our_call NOT LIKE '%DEF2-NWT%'")}
        sessions_new = {r[0] for r in db.conn.execute("SELECT DISTINCT session_id FROM " + telemetry.TABLE)}
        assert sessions_old and sessions_new and not sessions_old & sessions_new          # sessions never shared between schemes
    finally:
        db.close()
