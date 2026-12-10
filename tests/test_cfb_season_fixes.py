"""CFB 27 season-review fixes (Aidan t550u): one-tap opponent tags, defense counter + situational leans,
red-zone INT weight, prevent/protect only late, trimmed guide situation-tag boost. Madden stays unchanged."""
from __future__ import annotations

import sqlite3

import pytest

from cfb_coach.cfb_scheme import madden_defense as md
from cfb_coach.cfb_scheme import madden_offense as mo
from cfb_coach.cfb_scheme import tags
from cfb_coach.game_score import classify
from cfb_coach.situation import parse_situation
from tests.test_cfb27_civil_scheme import _cfb_ctrl, _db, _s


def _uniform():
    from cfb_coach.madden.ravens_defense.opponent import CLASSES
    return [1.0 / len(CLASSES)] * len(CLASSES)


def _peaked(concept, mass=0.6):
    from cfb_coach.madden.ravens_defense.opponent import CLASSES
    rest = (1.0 - mass) / (len(CLASSES) - 1)
    return [mass if c == concept else rest for c in CLASSES]


# ------------------------------------------------------------------ 1. tags
def test_tag_codes_expand_to_parser_words_and_unknown_passes_through():
    assert tags.expand("c3", "offense") == "cover 3"
    assert tags.expand("C2M", "offense") == "cover 2 man"
    assert tags.expand("tampa", "offense") == "tampa 2"
    assert tags.expand("verts", "defense") == "four verts"
    assert tags.expand("fourverts", "defense") == "four verts"
    assert tags.expand("mesh", "d") == "mesh"
    assert tags.expand("pa", "defense") == "play action"
    assert tags.expand("cross wheels", "defense") == "cross wheels"     # free text unchanged
    assert tags.expand("", "offense") == ""
    assert tags.is_tag("c4", "offense") and not tags.is_tag("c4", "defense")
    assert tags.expand_result_tail("+7 c3", "offense") == "+7 cover 3"
    assert tags.expand_result_tail("incomplete mesh", "defense") == "incomplete mesh"
    assert tags.expand_result_tail("+7", "offense") == "+7"


def test_every_offense_tag_is_a_coverage_the_belief_recognizes():
    from cfb_coach.madden.scheme.beliefs import _label
    labels = {code: _label(text) for code, text, _k in tags.OFFENSE_TAGS}
    assert all(lab and lab != "unknown" for lab in labels.values()), labels
    assert labels["c3"].startswith("cover_3") and labels["tampa"] == "tampa_2" and labels["blitz"].startswith("pressure")


def test_every_defense_tag_but_pa_lands_in_a_concept_class():
    from cfb_coach.madden.ravens_defense import concepts
    for code, text, _k in tags.DEFENSE_TAGS:
        assert concepts.classify(text) is not None, (code, text)


def test_live_page_chips_fill_their_box_and_offense_tag_stores_coverage(tmp_path):
    from cfb_coach.live_server import render_live_html
    db = _db(tmp_path)
    try:
        ctrl = _cfb_ctrl(db)
        ctrl.call_only("1&10 opp 40")
        page = render_live_html(ctrl)
        assert 'id="tag-chips-o"' in page and 'data-v="cover 3"' in page and "renderTagChips" in page
        assert ctrl.state()["tag_side"] == "offense"
        out = ctrl.result_and_call(outcome="+7", sit_raw="2&3 opp 33", their="c3")
        assert out["ok"]
        row = db.conn.execute("SELECT coverage_typed, coverage_seen FROM snaps WHERE side='offense' "
                              "ORDER BY id DESC LIMIT 1").fetchone()
        assert row[0] == "cover 3"
        # the offense coverage belief now moves off its prior from the tag
        sit = _s("2&3 opp 33", session=ctrl.session_id)
        b = mo.belief_for(db.conn, sit, ctrl.opponent_id)
        assert b.mix and max(b.mix, key=b.mix.get).startswith("cover_3")
        # no tag at all still submits and logs
        out = ctrl.result_and_call(outcome="+2", sit_raw="1&10 opp 31", their="")
        assert out["ok"] and out["logged"]
    finally:
        db.close()


def test_defense_tag_feeds_concept_and_tendency(tmp_path):
    db = _db(tmp_path)
    try:
        ctrl = _cfb_ctrl(db)
        ctrl.result_and_call(outcome="", sit_raw="1&10 my 40", side="defense")
        assert ctrl.state()["tag_side"] == "defense"
        out = ctrl.result_and_call(outcome="+4", sit_raw="2&6 my 36", side="defense", their="verts")
        assert out["ok"]
        row = db.conn.execute("SELECT concept_typed FROM snaps WHERE side='defense' ORDER BY id DESC LIMIT 1").fetchone()
        assert row[0] == "four verts"
        n = db.conn.execute("SELECT COUNT(*) FROM tendencies WHERE opponent_id=? AND bucket='offense_concept'",
                            (ctrl.opponent_id,)).fetchone()[0]
        assert n >= 1
        from cfb_coach.madden.ravens_defense import data
        snaps = data.read_snaps(db.conn, session_filter=ctrl.session_id)
        assert any(r.concept == "verticals" for r in snaps)
    finally:
        db.close()


def test_terminal_tag_snap_updates_logged_snap(tmp_path):
    from cfb_coach.last_snap import LastSnapBook
    db = _db(tmp_path)
    try:
        book = LastSnapBook(db, "cfb27civ_t", parse_situation)
        from cfb_coach.madden.playcaller import MaddenCall
        sit = _s("1&10 opp 40")
        book.remember_call(MaddenCall("offense", "Gun Bunch", "Mesh", "", "", ""), sit)
        assert book.handle(tags.expand_result_tail("+6", "offense"))
        assert tags.tag_snap(db, book.logged_id, "offense", "c4", "cfb27civ_t", sit) == "cover 4"
        row = db.conn.execute("SELECT coverage_typed, coverage_seen FROM snaps WHERE id=?", (book.logged_id,)).fetchone()
        assert tuple(row) == ("cover 4", "cover 4")
    finally:
        db.close()


def test_spot_warning_reaches_the_page(tmp_path):
    db = _db(tmp_path)
    try:
        ctrl = _cfb_ctrl(db)
        ctrl.call_only("1&10 opp 40")
        out = ctrl.result_and_call(outcome="+7", sit_raw="1&10 opp 20")     # +7 from the 40 cannot be 1st & 10 at the 20
        assert out["ok"] and "contradicts" in out.get("spot_warning", "")
        ok = ctrl.result_and_call(outcome="+3", sit_raw="2&7 opp 17")
        assert "spot_warning" not in ok
    finally:
        db.close()


# ------------------------------------------------------------------ 1b. defense counter lean
def test_counter_lean_is_zero_without_tag_evidence():
    for cid in ("h3_run_d", "cfb_match_cover9_show2", "cfb_match_quarters"):
        assert "counter" not in md.lean_terms(cid, _uniform(), _uniform(), None, None)


def test_counter_lean_moves_toward_the_call_that_allows_the_tagged_concept_least():
    def best(concept):
        ids = [c.candidate_id for c in md.catalog().candidates if c.call_id not in (md.RPO_D, md.QB_RPO_D)]
        return min(ids, key=lambda cid: md.lean_terms(cid, _peaked(concept), _uniform(), None, None).get("counter", 0))
    assert best("run") == "h3_run_d"
    assert best("verticals") in ("cfb_match_quarters", "cfb_match_palms", "h3_base_c3_cover4_quarters")
    assert best("flood") in ("cfb_match_cover3", "h3_upd_cover3_match")


def test_same_game_run_tags_change_the_defensive_call(tmp_path):
    db = _db(tmp_path)
    try:
        opp = "cfb27civ_t"
        def call(seq):
            sit = _s("1&10 my 45", side="defense", session="g9")
            sit.extras["snap_seq"] = seq
            return md.call_defense(sit, opp, db).ravens_defense
        before = call(1)
        assert before["status"] == "CALL" and before["adjustment_lines"]
        for i in range(5):
            db.conn.execute("INSERT INTO snaps(ts,opponent_id,side,down,distance,yardline,result,concept_typed,"
                            "session_id,snap_seq) VALUES(datetime('now'),?,'defense',1,10,45,'+5','run','g9',?)",
                            (opp, i + 1))
        db.conn.commit()
        after = call(7)
        assert after["status"] == "CALL" and after["adjustment_lines"]
        assert after["ranked"][0]["candidate_id"] == "h3_run_d"
        assert after["belief"]["run"] > before["belief"]["run"]
    finally:
        db.close()


# ------------------------------------------------------------------ 2. situational lean
@pytest.mark.parametrize("raw,spot", [("4&1 my 45", "4th down"), ("3&2 my 30", "3rd and short"),
                                      ("1&3 my 3", "goal line"), ("gl 1&3", "goal line"),
                                      ("3&3 my 30", None), ("1&10 my 45", None)])
def test_situational_spots(raw, spot):
    assert md.situational_spot(parse_situation(raw, default_side="defense")) == spot


def test_situational_lean_favors_book_calls_and_keeps_cover9_out_but_not_banned(tmp_path):
    assert md.lean_terms(md.COVER9, _uniform(), _uniform(), "goal line", None)["situational"] > 0
    assert md.lean_terms("h3_run_d", _uniform(), _uniform(), "4th down", None)["situational"] < 0
    assert "situational" not in md.lean_terms("h3_run_d", _uniform(), _uniform(), "4th down", None, long_fourth=True)
    db = _db(tmp_path)
    try:
        for raw in ("4&1 my 45", "3&2 my 30", "1&3 my 3"):
            sit = _s(raw, side="defense", session="g2")
            sit.extras["snap_seq"] = 1
            rd = md.call_defense(sit, "cfb27civ_t", db).ravens_defense
            assert rd["status"] == "CALL" and rd["adjustment_lines"], raw     # still comes with its adjustments
            assert rd["candidate"]["call_id"] != "Cover 9" and rd["candidate"]["candidate_id"] != md.COVER9
            ids = [x["candidate_id"] for x in rd["ranked"]]
            assert md.COVER9 in ids                                          # lean, not a ban
            assert ids.index(md.COVER9) >= 5
            assert rd["candidate"]["candidate_id"] in md.SITUATIONAL_FAVORED
            assert any("MACRO" in ln or "ADJUSTMENTS" in ln for ln in rd["card"])
    finally:
        db.close()


# ------------------------------------------------------------------ 3. INT weight
def test_int_weight_only_in_red_zone_at_seven_plus():
    assert mo.int_weight("int", 8, 85) == mo.INT_FAIL_WEIGHT
    assert mo.int_weight("int", 7, 80) == mo.INT_FAIL_WEIGHT
    assert mo.int_weight("int", 6, 85) == 1.0
    assert mo.int_weight("int", 10, 60) == 1.0
    assert mo.int_weight("incomplete", 10, 85) == 1.0
    assert mo.int_weight("int", None, 85) == 1.0


def test_variant_stats_counts_red_zone_int_worse_than_incomplete(monkeypatch):
    from types import SimpleNamespace
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE snaps(id INTEGER PRIMARY KEY, down, distance, yards, result, yardline)")
    rows = [(1, 3, 8, 0, "int", 85), (2, 3, 8, 0, "incomplete", 85), (3, 3, 8, 0, "int", 50)]
    conn.executemany("INSERT INTO snaps VALUES(?,?,?,?,?,?)", rows)
    evs = [SimpleNamespace(snap_id=1, variant_id="a", usable=True, complete=True),
           SimpleNamespace(snap_id=2, variant_id="b", usable=True, complete=True),
           SimpleNamespace(snap_id=3, variant_id="c", usable=True, complete=True)]
    monkeypatch.setattr(mo.ev, "variant_evidence", lambda c, cat: evs)
    st = mo.variant_stats(conn, None)
    assert st["a"] == (0.0, 2.0) and st["b"] == (0.0, 1.0) and st["c"] == (0.0, 1.0)
    from cfb_coach.madden.scheme import coordinator as mc
    assert mc.variant_stats(conn, None)["a"] == (0.0, 1.0)                 # Madden unchanged


# ------------------------------------------------------------------ 4. prevent / protect only late
def _score_sit(raw, us, them, q, side="offense", flag=True, two_minute=False):
    sit = parse_situation(raw, default_side=side)
    sit.score_us, sit.score_them = us, them
    sit.extras["quarter"] = q
    if two_minute:
        sit.two_minute = True
    if flag:
        sit.extras["lead_lean_late_only"] = True
    return sit


def test_q2_fourteen_point_lead_is_not_prevent_on_cfb_but_madden_unchanged():
    assert classify(_score_sit("1&10 my 30", 14, 0, 2)).phase == "neutral"
    assert classify(_score_sit("1&10 my 30", 14, 0, 2, flag=False)).phase == "prevent"
    assert classify(_score_sit("1&10 my 30", 14, 0, 2, two_minute=True)).phase == "prevent"
    assert classify(_score_sit("1&10 my 30", 14, 0, 4)).phase == "prevent"
    assert classify(_score_sit("1&10 my 30", 3, 0, 4)).phase == "protect"
    assert classify(_score_sit("1&10 my 30", 0, 7, 4)).phase == "trail"
    from cfb_coach.game_score import score_call_note
    assert "prevent" not in (score_call_note(_score_sit("1&10 my 30", 14, 0, 2)) or "")


def test_offense_leans_run_when_leading_in_q4_and_stays_aggressive_trailing(tmp_path):
    from cfb_coach.madden.scheme import coordinator as mc
    db = _db(tmp_path)
    try:
        def mix(us, them, q):
            sit = _score_sit("2&6 my 40", us, them, q)
            sit.extras["session_id"] = "g3"
            call, _ = mo.select(sit, "cfb27civ_t", db)
            return call.scheme_variant["mix"]
        tied, lead, q2 = mix(7, 7, 4), mix(17, 7, 4), mix(21, 7, 2)
        assert lead.get("protect_lead") and lead["p_run"] > tied["p_run"]
        assert not q2.get("protect_lead")
        trail = mix(7, 17, 4)
        assert not trail.get("protect_lead") and trail.get("trailing_late")
        assert mo.protect_lead(_score_sit("1&10 my 30", 3, 0, 4))["run_utility"] > 0
        assert mo.protect_lead(_score_sit("1&10 my 30", 14, 0, 2)) is None
        assert mc.trailing_late(_score_sit("1&10 my 30", 0, 7, 4))
    finally:
        db.close()


def test_defense_lead_lean_only_late():
    assert md.lead_lean(_score_sit("1&10 my 45", 21, 7, 2, side="defense")) is None
    lead = md.lead_lean(_score_sit("1&10 my 45", 21, 7, 4, side="defense"))
    assert lead and lead["phase"] == "prevent"
    assert md.lean_terms("h3_base_blitz1_hot3", _uniform(), _uniform(), None, lead)["protect_lead"] > 0
    assert md.lean_terms("cfb_match_quarters", _uniform(), _uniform(), None, lead)["protect_lead"] < 0


def test_civil_session_sets_the_late_only_flag(tmp_path):
    from cfb_coach.cfb_scheme.live import CivilSchemeSession
    db = _db(tmp_path)
    try:
        sit = _s("1&10 my 30")
        CivilSchemeSession(db, "cfb27civ_t")(sit)
        assert sit.extras["lead_lean_late_only"] is True
    finally:
        db.close()


# ------------------------------------------------------------------ 5. trimmed situation-tag boost
def test_guide_situation_boost_trimmed_moderately():
    assert mo.GUIDE_SITUATION_LOGIT == 0.4
    cat = mo.catalog()
    from cfb_coach.madden.scheme import beliefs as bl
    belief = bl.Belief({}, 0.0, {}, 0.0, 0.0, "none")
    ranked = mo.score(cat, mo.legal_set(cat, 60), down=3, distance=8, yardline=60, belief=belief)
    hit = [s for s in ranked if s.parts["guide_situation_hits"]]
    assert hit and all(abs(s.parts["guide_situation_logit"] - 0.4 * len(s.parts["guide_situation_hits"])) < 1e-6
                       or s.parts["guide_situation_logit"] > 0 for s in hit)


# ------------------------------------------------------------------ belief: typed coverage fallback is CFB-only
def test_live_belief_typed_fallback_is_opt_in():
    from cfb_coach.madden.scheme import beliefs as bl
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE snaps(id INTEGER PRIMARY KEY, session_id, opponent_id, side, result, coverage_seen, "
                 "coverage_typed)")
    for i in range(4):
        conn.execute("INSERT INTO snaps(session_id,opponent_id,side,result,coverage_seen,coverage_typed) "
                     "VALUES('s','cfb27civ_t','offense','+5','',?)", ("cover 3",))
    madden = bl.live_belief(conn, session_id="s", opponent_id="cfb27civ_t", opponent_type="human")
    cfb = bl.live_belief(conn, session_id="s", opponent_id="cfb27civ_t", opponent_type="human", typed_fallback=True)
    assert cfb.mix.get("cover_3_unspecified", 0) > 0.5 and not madden.mix
