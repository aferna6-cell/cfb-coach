"""CFB 27 civil dynasty: offense only from Aidan's custom book, defense only from 4-2-5 Zone Pressure,
both called by the Madden coordinators and shown on the Madden live page (Aidan t526u).

Contract: book counts, no invented reads (READS = guide tips verbatim or an explicit none),
every defensive call shows its adjustments, CPU vs human logged apart, Madden flags untouched, and
CFB takes the same decisions as Madden in matched situations.
"""
from __future__ import annotations

import dataclasses
import json
import os
import random

import pytest

from cfb_coach.cfb_scheme import book as bk
from cfb_coach.cfb_scheme import madden_defense as mdf
from cfb_coach.cfb_scheme import madden_offense as mo
from cfb_coach.cfb_scheme.live import CivilSchemeSession, ensure_opponent, opponent_id_for
from cfb_coach.situation import parse_situation

SITS = ["1&10 my 25", "2&7 my 40", "3&2 opp 45", "3&9 opp 35", "4&1 opp 30", "rz 1&10 opp 15",
        "2&5 opp 6", "1&10 my 5", "3&12 my 30 score 10-17 q4", "2&6 opp 40 score 24-14 q4",
        "1&10 opp 40 2min score 13-17 q4", "2&3 my 45 cover 2", "3&6 opp 38 man"]
LOOKS = [None, "bunch", "trips", "2x2", "empty", "stacks", "doubles flex y off close"]



@pytest.fixture(autouse=True)
def _restore_environ():
    """CLI tests in this file set process-wide mode env vars; restore them so later Madden tests are unaffected."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)

def _sit(raw, side="offense"):
    return parse_situation(raw, default_side=side)


@pytest.fixture()
def books():
    return bk.load()


# ------------------------------------------------------------------ loader contract

def test_loader_contract_counts(books):
    assert books.formation_count == bk.EXPECTED_FORMATIONS == 61
    assert books.play_count == bk.EXPECTED_PLAYS == 187
    assert len(books.variants) == bk.EXPECTED_VARIANTS == 267
    assert len(books.callable_variants) == bk.EXPECTED_CALLABLE
    assert len(books.defense) == bk.EXPECTED_DEFENSE_CALLS
    assert all(not v.name_verified for v in books.variants)
    assert {c.formation for c in books.defense} == {"4-2-5 3 High", "4-2-5 Even"}
    assert sum(c.group == "match_4_2_5_even" for c in books.defense) == 6
    assert any(c.play == "Cover 2 Match" for c in books.defense)


# Aidan t520u: the full 14-scheme book, including every typed addition. Do not retighten this.
CIVIL_SCHEMES = {
    "Arizona State Offense", "Cal Offense", "Colorado Offense", "FIU Offense",
    "Fresno State's Perfect Dynasty Offense", "Iowa State Offense V2", "Missouri State Offense",
    "Notre Dame Offense", "Ohio State Day 0 Offense", "Oregon State Offense", "Pro Style Offense",
    "Oregon Offense",  # t553u PDF captures
    "Stanford Offense", "The Perfect 1 Hot Route Offense", "Wyoming Offense",
}
TYPED_ADDITIONS = {
    ("Gun Wing", "Inside Zone"),
    ("Gun Trips X Nasty", "HB Off Tackle"),
    ("Gun Trips X Nasty", "HB Mid Draw"),
    ("Pistol Deuce Close", "HB Dive"),
    ("Pistol Deuce Close", "HB Stretch"),
    ("Gun Bunch Quads Offset", "Duo"),
    ("Gun Bunch Quads Offset", "Crack Toss"),
}
# Aidan t522u cuts
REMOVED_FORMATIONS = {
    "Maryland I Close", "Gun Go Go Offset Over", "Gun Go Go Slot Open",
    "Pistol Strong", "Pistol Bunch 6OL",
}
# Empty MTN Salem: cut in t522u, re-added from Aidan's t553u PDF, cut again on Aidan's t554u ("Keep it cut").
REMOVED_PLAYS = {
    ("Gun Y Off Trio Close", "Empty MTN Salem"),
    ("Gun Bunch Quads Offset", "Redzone Runs (Redzone Run Game Overview)"),
}
# Aidan t542u: drop the two Gun Bunch TE Wk plays whose macro steps are not in the book.
REMOVED_PLAYS_T542U = {
    ("Gun Bunch TE Wk", "Shallow H-Corner"),
    ("Gun Bunch TE Wk", "Spacing X-Wheel"),
}
# Previously uncallable (no readable setup); names confirmed, still no invented setups.
CONFIRMED_NO_SETUP_IDS = {
    "cfb_gunbunchstroffset__pinpulltoss__1",
    "cfb_gunbunchstroffset__rpoalertscreen__1",
    "cfb_singlebackbunchxnasty__hbdive__1",
    "cfb_singlebackbunchxnasty__widezonewk__1",
    "cfb_pistolbunchte__hbzone__1",
    "cfb_pistolbunchte__hbzone__2",
    "cfb_pistolbunchte__hbdive__1",
    "cfb_gundoublesoffsetwk__rpopeekorbitbubble__1",
    "cfb_guntightdoubles__floodslotreturn__1",
    "cfb_gundoublesyoffwk__mtnhbswing__1",
    "cfb_pistolbunch__hbzone__1",
    "cfb_pistolbunch__hbzone__3",
    "cfb_gunbunchspreadnasty__mtnslotover__1",
    "cfb_powerihulk__hbstretch__1",
    "cfb_powerihulk__duo__1",
    "cfb_pistolacedoublewing__hbzonewk__1",
    "cfb_guntightopen__spacing__1",
}


def test_full_book_keeps_every_scheme_and_typed_addition(books):
    schemes = {s for v in books.variants for s in v.source_schemes if s != "Aidan (typed in doc)"}
    assert schemes == CIVIL_SCHEMES
    typed = {(v.formation, v.base_play) for v in books.variants if v.owner_source == "aidan_typed_in_doc"}
    assert typed == TYPED_ADDITIONS


def test_t522u_cuts_split_and_confirmations(books):
    forms = {v.formation for v in books.variants}
    plays = {(v.formation, v.base_play) for v in books.variants}
    for name in REMOVED_FORMATIONS:
        assert name not in forms
    for pair in REMOVED_PLAYS:
        assert pair not in plays
    assert ("Pistol Strong", "Speed Option") not in plays
    assert ("Wildcat Jumbo Z Wk", "Blast Zone") not in plays
    wildcat = {v.base_play for v in books.variants if v.formation == "Wildcat Jumbo Z Wk"}
    assert wildcat == {"Blast", "Zone"}
    for play in ("Blast", "Zone"):
        vs = [v for v in books.variants if v.formation == "Wildcat Jumbo Z Wk" and v.base_play == play]
        assert len(vs) == 1 and vs[0].callable and vs[0].play_family == "run"
        assert vs[0].guide_tips and vs[0].adjustments
    confirmed = [v for v in books.variants if v.variant_id in CONFIRMED_NO_SETUP_IDS]
    assert {v.variant_id for v in confirmed} == CONFIRMED_NO_SETUP_IDS
    assert all(v.callable and v.unadjusted_allowed and not v.adjustments for v in confirmed)
    # unlabeled numbered variants stay distinct
    hb_zone = [v for v in books.variants if v.formation == "Pistol Bunch TE" and v.base_play == "HB Zone"]
    assert len(hb_zone) == 3
    assert {v.variant_id for v in books.variants if not v.callable} == set()


def test_t542u_removes_two_bunch_te_wk_plays_and_keeps_the_formation(books):
    plays = {(v.formation, v.base_play) for v in books.variants}
    for pair in REMOVED_PLAYS_T542U:
        assert pair not in plays
    te_wk = [v for v in books.variants if v.formation == "Gun Bunch TE Wk"]
    assert {v.base_play for v in te_wk} == {"RPO Read Bubble"}
    assert len(te_wk) == 1 and te_wk[0].callable


def test_flagged_variants_are_never_callable_and_say_why(books):
    flagged = [v for v in books.variants if not v.callable]
    meta_ids = set(books.offense_meta["flagged_not_callable_variant_ids"])
    assert {v.variant_id for v in flagged} == meta_ids
    assert not flagged
    for v in books.callable_variants:
        assert v.adjustments or v.unadjusted_allowed


def test_contract_fails_closed(books):
    bad = dataclasses.replace(books.variants[0], name_verified=True)
    broken = bk.Books(books.offense_meta, books.defense_meta, [bad] + books.variants[1:], books.defense)
    with pytest.raises(bk.BookError):
        bk.validate(broken)
    six_one = dataclasses.replace(books.defense[0], formation="4-3 Even 6-1")
    with pytest.raises(bk.BookError):
        bk.validate(bk.Books(books.offense_meta, books.defense_meta, books.variants, [six_one] + books.defense[1:]))
    no_adj = dataclasses.replace(books.defense[0], adjustments=(), adjustments_by_look=())
    with pytest.raises(bk.BookError):
        bk.validate(bk.Books(books.offense_meta, books.defense_meta, books.variants, [no_adj] + books.defense[1:]))


def test_committed_book_has_no_raw_capture_artifacts():
    text = bk.OFFENSE_FILE.read_text(encoding="utf-8") + bk.DEFENSE_FILE.read_text(encoding="utf-8")
    assert "source_images" not in text and ".png" not in text and "tips_images" not in text



# ------------------------------------------------------------------ helpers

def _db(tmp_path, name="c.db"):
    from cfb_coach.db import CoachDB
    return CoachDB(tmp_path / name)


def _s(raw, side="offense", session="g1"):
    sit = parse_situation(raw, default_side=side)
    if not isinstance(sit.extras, dict):
        sit.extras = {}
    sit.extras["session_id"] = session
    return sit


# ------------------------------------------------------------------ offense: only the book, no invented reads

def test_offense_calls_only_from_book_and_reads_are_guide_text(books, tmp_path):
    from cfb_coach.madden.playcaller import MaddenCall
    by_id = {v.variant_id: v for v in books.callable_variants}
    db = _db(tmp_path)
    seen = set()
    try:
        s = CivilSchemeSession(db, "cfb27civ_t")
        for g in range(12):
            for raw in SITS:
                call = s(_s(raw, session=f"g{g}"))
                assert isinstance(call, MaddenCall) and call.call_label == "CIVIL_SCHEME_ONLY"
                sv = call.scheme_variant
                v = by_id[sv["variant_id"]]  # KeyError = a play outside the callable book
                seen.add(v.variant_id)
                assert (call.formation, call.play) == (v.formation, v.base_play)
                text = call.format()
                q = call.guide_reads
                _assert_reads_cut_from_guide(v, q, text)
                for line in (v.adjustment_lines() if v.adjustments else []):
                    assert line in text
                assert "variant NAME not verified in game" in text
                assert "P(success)" not in text      # no trained CFB outcome model: no invented number
    finally:
        db.close()
    assert len(seen) > 40


def _norm(x: str) -> str:
    import html as _h
    import re as _re
    return _re.sub(r"[^a-z0-9]", "", _h.unescape(x).lower())


def _assert_reads_cut_from_guide(v, q, text):
    """t530u: reads are a short ordered list cut from the guide tip — nothing invented, no paragraph."""
    reads = q["reads"]
    tips = _norm(v.guide_tips or "")
    assert q["label"] == "" and q["note"] == "" and q["basis"] == ""
    assert "GUIDE TEXT" not in text and "verbatim" not in text
    for r in reads:
        if r["order"] == "Beats":
            assert r["text"] == ", ".join(getattr(v, "source", v).coverage_tags)
        else:
            assert v.guide_tips and _norm(r["text"]) in tips, r
            assert "\n" not in r["text"]
    orders = [r["order"] for r in reads if r["order"] not in ("Beats", "Note", "Key", "Last")]
    assert orders == ["1st", "2nd", "3rd", "4th", "5th", "6th"][:len(orders)]
    assert q["status"] == ("guide" if reads else "guide_none")
    if v.guide_tips:
        assert reads and len(reads) <= 10


def test_offense_display_lists_each_adjustment_not_the_macro(books):
    """t541u: offense lists every individual book/guide step; never a macro name. Defense is unchanged."""
    from cfb_coach.madden.scheme import display as dp
    checked = 0
    missing = []
    for v in mo.catalog().variants:
        d = mo.display(v)
        block = dp.block_text(d)
        assert d["macro"] is None and "MACRO:" not in block
        assert "[cfb_" not in block and "unlabeled" not in block
        book_lines = []
        for a in v.source.adjustments:
            line = dp.step_line(a.get("target"), a.get("action"), a.get("guide_text"))
            if dp._macro_commentary(line, mo.macro_name(v)):
                continue
            if dp.is_step(line, structured=bool(a.get("target") and a.get("action"))) and line not in book_lines:
                book_lines.append(line)
        assert d["lines"] == book_lines
        for line in d["lines"]:             # every listed step is one of the book's own steps
            assert any(line == dp.step_line(a.get("target"), a.get("action"), a.get("guide_text"))
                       for a in v.source.adjustments), line
        marked = [a for a in v.source.adjustments if a.get("macro_marked")]
        if marked:
            checked += 1
            expanded = [dp.step_line(a.get("target"), a.get("action"), a.get("guide_text"))
                        for a in marked
                        if not dp._macro_commentary(
                            dp.step_line(a.get("target"), a.get("action"), a.get("guide_text")),
                            mo.macro_name(v))
                        and dp.is_step(dp.step_line(a.get("target"), a.get("action"), a.get("guide_text")),
                                       structured=bool(a.get("target") and a.get("action")))]
            for line in expanded:
                assert line in d["lines"]
            if not expanded:
                missing.append((v.formation, v.base_play, v.variant_name))
                assert d.get("missing_macro")
    assert checked > 50
    # t542u removed the two plays whose macros had no expandable steps
    assert missing == []


def test_offense_display_unit_expands_macro_steps_and_drops_commentary():
    from cfb_coach.madden.scheme import display as dp
    steps = [
        {"target": "TE", "action": "Drag", "macro_marked": True, "guide_text": "Drag TE MACRO"},
        {"target": "HB", "action": "Streak", "macro_marked": True, "guide_text": "Streak HB MACRO"},
        {"target": None, "action": "Select MACRO: Dagger 2", "macro_marked": True,
         "guide_text": "Select MACRO: Dagger 2"},
        {"target": "Outside Bunch WR", "action": "Flat", "macro_marked": False, "guide_text": "Flat Outside Bunch WR"},
    ]
    d = dp.offense_display(steps, "Dagger 2")
    assert d["macro"] is None and d.get("missing_macro") is None
    assert d["lines"] == ["TE: Drag", "HB: Streak", "Outside Bunch WR: Flat"]
    assert "MACRO:" not in dp.block_text(d)
    empty = dp.offense_display(
        [{"target": None, "action": "Select MACRO: Foo 1", "macro_marked": True, "guide_text": "Select MACRO: Foo 1"}],
        "Foo 1")
    assert empty["macro"] is None and empty["lines"] == [] and empty["missing_macro"] == "Foo 1"


def test_reads_are_short_ordered_lines_from_the_guide():
    from cfb_coach.madden.scheme import display as dp
    tip = ("First read is the Drag- hit him early if it's there. Check the flat next, then work to the Corner Route "
           "on the left if that intermediate sideline clears. The Return Route is your last look, but don't force it."
           "\nRedzone 10 20 Inside Own 10 Short Ya")
    rows = dp.reads_display(tip, ("Cover 3",))
    assert [r["order"] for r in rows] == ["1st", "2nd", "3rd", "Last", "Beats"]
    assert rows[0]["text"] == "Drag — hit him early if it's there"
    assert rows[-1]["text"] == "Cover 3"
    assert dp.reads_display(None, ()) == []


def test_madden_field_zone_gate_on_cfb_book(books):
    cat = mo.catalog()
    inside = mo.legal_set(cat, 95)
    assert inside and all(v.field_zone in ("red_zone", "any_incl_inside_10") for v in inside)
    assert {v.play_family for v in inside} == {"run", "pass"}     # goal-to-go keeps tagged runs/RPOs
    outside = mo.legal_set(cat, 40)
    assert all(v.field_zone in ("any", "any_incl_inside_10") for v in outside)
    band = mo.legal_set(cat, 85)
    assert any(v.field_zone == "red_zone" for v in band) and any(v.field_zone == "any" for v in band)


# ------------------------------------------------------------------ parity: same decisions as Madden

def _ranked(raw, *, recent=()):
    from cfb_coach.madden.scheme import beliefs as bl
    sit = _s(raw)
    cat = mo.catalog()
    legal = mo.legal_set(cat, sit.yardline)
    return sit, cat, mo.score(cat, legal, down=sit.down, distance=sit.distance, yardline=sit.yardline,
                              belief=bl.combine({}, 0.1, 0, "none", []), recent_calls=list(recent),
                              game_calls=list(recent))


@pytest.mark.parametrize("raw", ["1&10 my 25", "2&7 my 40", "3&2 opp 45", "3&9 opp 35", "rz 1&10 opp 15",
                                 "2&5 opp 6", "3&12 my 30 score 10-17 q4", "2&4 opp 7 score 10-17 q4",
                                 "2&6 opp 40 score 24-14 q4"])
def test_cfb_pick_is_the_madden_pick_mixed(raw, tmp_path):
    """CFB selection = Madden ``pick_mixed`` (run-pass draw, near-best draw, sibling mix, trailing late) on the
    CFB candidates, with the Madden seed format. Same input -> same variant."""
    from cfb_coach.madden.scheme import coordinator as mc
    db = _db(tmp_path)
    try:
        sit, cat, _ = _ranked(raw)
        call, ranked = mo.select(sit, "cfb27civ_t", db)
        seed = f"g1|0|{sit.down}|{sit.distance}|{sit.yardline}"
        top, mix = mc.pick_mixed(ranked, seed, down=sit.down, distance=sit.distance, yardline=sit.yardline,
                                 recent_families=[], trail=mc.trailing_late(sit))
        assert call.scheme_variant["variant_id"] == top.variant.variant_id
        assert call.scheme_variant["mix"]["family_gate"] == mix["family_gate"]
    finally:
        db.close()


def test_run_pass_mix_uses_madden_prior_and_trailing_late_rules():
    from cfb_coach.madden.scheme import coordinator as mc
    _, _, r = _ranked("3&12 my 30 score 10-17 q4")
    p, info = mc.run_probability(r, down=3, distance=12, trail=mc.trailing_late(_s("3&12 my 30 score 10-17 q4")))
    assert p == 0.0 and "pass" in info["trailing_late"]["rule"]               # Madden t370u: pass only
    _, _, r = _ranked("2&6 opp 40")
    neutral, _ = mc.run_probability(r, down=2, distance=6)
    lead, _ = mc.run_probability(r, down=2, distance=6, trail=mc.trailing_late(_s("2&6 opp 40 score 24-14 q4")))
    assert neutral == lead                                                     # Madden has no lead lean
    _, _, r = _ranked("3&2 opp 45")
    short, _ = mc.run_probability(r, down=3, distance=2)
    _, _, r = _ranked("3&9 opp 35")
    long_, _ = mc.run_probability(r, down=3, distance=9)
    assert short > long_                                                       # Madden down x distance prior


def test_bomb_tag_is_not_a_situation_and_repeat_penalty_is_madden(books):
    from cfb_coach.madden.scheme import coordinator as mc
    _, _, r = _ranked("1&10 my 25")
    for s_ in r:
        if "Bomb Plays" in s_.variant.expert_situation_tags:
            assert "Bomb Plays" not in s_.parts["guide_situation_hits"]
    vid = r[0].variant.variant_id
    _, _, r2 = _ranked("1&10 my 25", recent=[vid])
    again = next(x for x in r2 if x.variant.variant_id == vid)
    assert again.parts["repeat_penalty"] == pytest.approx(mc.repeat_penalty(vid, [vid], {vid: 1}))


def test_coverage_beater_uses_madden_belief_gate(tmp_path):
    """Cover 3 seen over and over this game -> CFB guide 'vs Cover 3' plays get the Madden beater term."""
    db = _db(tmp_path)
    try:
        for i in range(6):
            db.conn.execute("INSERT INTO snaps (ts, opponent_id, side, down, distance, coverage_seen, result, session_id)"
                            " VALUES (?,?,?,?,?,?,?,?)", ("t", "cfb27civ_t", "offense", 1, 10, "Cover 3", "+3", "g1"))
        db.conn.commit()
        sit = _s("2&8 my 40")
        call, ranked = mo.select(sit, "cfb27civ_t", db)
        c3 = [x for x in ranked if "Cover 3" in x.variant.expert_coverage_tags]
        other = [x for x in ranked if x.variant.expert_coverage_tags and "Cover 3" not in x.variant.expert_coverage_tags]
        assert c3 and other and min(x.parts["beater"] for x in c3) > max(x.parts["beater"] for x in other)
    finally:
        db.close()


def test_cfb_belief_ignores_madden_games(tmp_path):
    db = _db(tmp_path)
    try:
        for i in range(8):
            db.conn.execute("INSERT INTO snaps (ts, opponent_id, side, down, distance, coverage_seen, result, session_id)"
                            " VALUES (?,?,?,?,?,?,?,?)", ("t", "dillon", "offense", 1, 10, "Cover 2", "+3", "m1"))
        db.conn.commit()
        b = mo.belief_for(db.conn, _s("1&10"), "cfb27civ_t")
        assert b.n_history == 0
    finally:
        db.close()


def test_defense_uses_madden_outcome_model_same_loss_for_same_structure():
    """A CFB coverage and a Madden coverage with the same structure get the same expected defensive loss."""
    from cfb_coach.madden.ravens_defense import catalog as rc
    from cfb_coach.madden.ravens_defense import coordinator as rcoord
    from cfb_coach.madden.ravens_defense import opponent as op
    cfb = mdf.catalog()
    mad = rc.load()
    cfb_c2 = cfb.by_id()["cfb_match_cover2"]
    mad_c2 = mad.by_id()["match_cover2"]
    assert cfb_c2.structure["dk_key"] == mad_c2.structure["dk_key"] == "dk:cover_2_match"
    belief = [1.0 / 8] * 8
    ctx = op.context_tokens(3, 8, 62)
    lc = rcoord.prior_only_model(cfb).outcome.score(cfb_c2, belief, ctx)["defensive_loss"]
    lm = rcoord.prior_only_model(mad).outcome.score(mad_c2, belief, ctx)["defensive_loss"]
    assert lc == pytest.approx(lm, abs=1e-9)


# ------------------------------------------------------------------ defense: book only, always with adjustments

def test_every_defensive_call_has_adjustments_for_every_look(books):
    for c in books.defense:
        for look in LOOKS:
            lines = mdf.adjustment_lines(c, look, books)
            assert lines and all(x.strip() for x in lines)


def test_defense_adjustments_are_sourced(books):
    guide = set()
    for c in books.defense:
        guide |= {a["guide_text"] for a in c.adjustments}
        for x in c.adjustments_by_look:
            guide |= {a["guide_text"] for a in x["adjustments"]}
    for c in books.defense:
        for look in LOOKS:
            for line in mdf.adjustment_lines(c, look, books):
                body = line.split(": ", 1)[1] if line.startswith("vs ") and ": " in line else line
                assert (body.strip() in guide or line.startswith(("Select Macro: ", "Base: ", "Optional: ", "no card vs "))
                        or "(Madden guide): user " in line), line


def test_defense_macro_steps_collapse_to_the_macro_name(books):
    """t531u: on defense too, a macro is shown by name only — its [MACRO] steps are not listed."""
    from cfb_coach.madden.scheme import display as dp
    for c in books.defense:
        d = dp.defense_display(mdf.adjustment_lines(c, None, books), mdf._macro_id(c), c.user)
        block = dp.block_text(d)
        if c.macros:
            assert block.startswith("MACRO: " + " / ".join(c.macros))
            assert "[MACRO]" not in block and not any(a["guide_text"] in block for a in c.adjustments
                                                      if a.get("macro_marked"))
        assert block.strip()


def test_live_defensive_calls_are_madden_cards_with_adjustments(books, tmp_path):
    ids = {c.call_id for c in books.defense}
    db = _db(tmp_path)
    try:
        ensure_opponent(db, "cfb27civ_t", "T")
        s = CivilSchemeSession(db, "cfb27civ_t")
        for i, raw in enumerate(SITS):
            sit = _s(raw, side="defense")
            sit.extras["snap_seq"] = i + 1
            call = s(sit)
            rd = call.ravens_defense
            assert rd["status"] == "CALL" and rd["candidate"]["call_id"] in ids
            assert call.call_label == "RAVENS_DEFENSE_ML"
            card = rd["card"]
            assert card[0].startswith("PLAY: 4-2-5 ") and card[1].startswith("USER: ")
            assert "ADJUSTMENTS:" in card and len(rd["adjustment_lines"]) >= 1
            assert rd["outcome_model_status"] == "UNTRAINED_PRIOR_ONLY"
    finally:
        db.close()


def test_run_check_is_3_high_run_d_not_6_1(books):
    c = books.defense_by_id("h3_run_d")
    lines = mdf.adjustment_lines(c, None, books)
    assert any(x.startswith("Base: 3 Double Cloud + Macro: 3 High DBL Cloud") for x in lines)
    assert mdf._macro_id(c) == "3 High Run D" and not any("6-1" in x for x in lines)
    assert mdf.catalog().by_id()["h3_run_d"].base_play == "3 Double Cloud"


def test_rpo_and_qb_run_looks_pick_their_cards(tmp_path):
    db = _db(tmp_path)
    try:
        s = CivilSchemeSession(db, "cfb27civ_t")
        assert s(_s("2&5 rpo", side="defense")).ravens_defense["candidate"]["call_id"] == "h3_upd_rpo_d"
        assert s(_s("1&10 qb run", side="defense")).ravens_defense["candidate"]["call_id"] == "h3_upd_qb_rpo_d"
        plain = s(_s("1&10 opp 40", side="defense")).ravens_defense["candidate"]["call_id"]
        assert plain not in ("h3_upd_rpo_d", "h3_upd_qb_rpo_d")
    finally:
        db.close()


def test_cfb_guide_card_used_for_matching_look(books):
    c = books.defense_by_id("cfb_match_quarters")
    lines = mdf.adjustment_lines(c, "bunch", books)
    assert any(x.startswith("vs Bunch: ") for x in lines)
    tr = mdf.adjustment_lines(c, "trips", books)
    assert any(x.startswith("vs trips (Madden guide): user ") for x in tr)


def test_defense_never_repeats_last_call_when_another_is_in_band(tmp_path):
    db = _db(tmp_path)
    try:
        s = CivilSchemeSession(db, "cfb27civ_t")
        prev = None
        for i in range(8):
            sit = _s("1&10 opp 40", side="defense")
            sit.extras["snap_seq"] = i + 1
            rd = s(sit).ravens_defense
            cid = rd["candidate"]["call_id"]
            if prev and len((rd.get("mixed") or {}).get("in_band") or []) > 1:
                assert cid != prev
            prev = cid
    finally:
        db.close()


# ------------------------------------------------------------------ CPU vs human, logging

def test_cpu_offense_only_by_default_and_logged_apart(tmp_path):
    db = _db(tmp_path)
    try:
        cpu = CivilSchemeSession(db, opponent_id_for("cpu"))
        assert cpu.game_type == "cpu" and not cpu.defense_on
        assert cpu(_s("2&7 d", "defense")).side == "offense"
        assert CivilSchemeSession(db, "cpu", cpu_defense=True).defense_on
        oid = opponent_id_for("Wake Forest")
        assert oid == "cfb27civ_wake_forest"
        ensure_opponent(db, oid, "Wake Forest")
        hum = CivilSchemeSession(db, oid)
        assert hum.game_type == "human" and hum.defense_on
        assert hum(_s("2&7 d", "defense")).side == "defense"
        rows = db.conn.execute("SELECT game_type, opponent_id, side, session_id FROM cfb27_civil_calls").fetchall()
        assert {(r["game_type"], r["opponent_id"]) for r in rows} == {("cpu", "cpu"), ("human", oid)}
        assert all(r["session_id"] == "g1" for r in rows)
    finally:
        db.close()


# ------------------------------------------------------------------ CLI + live screen

def test_cli_once_prints_banner_and_madden_call(tmp_path, capsys):
    from cfb_coach.cli import main

    rc = main(["play", "--game", "cfb27", "-o", "Wake Forest", "--civil-scheme-only", "--db", str(tmp_path / "x.db"),
               "--once", "3&8 opp 40"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "OFFENSE BOOK: Aidan CFB 27 custom offense" in out and "61 formations, 187 plays, 267 variants" in out
    assert "DEFENSE BOOK: 4-2-5 Zone Pressure" in out and "CODE: " in out
    assert "OFFENSE CONTROLLER: CIVIL_SCHEME_ONLY" in out
    assert "PLAY: " in out and "VARIATION: " in out and "ADJUSTMENTS (all, in order):" in out and "LABEL: CIVIL_SCHEME_ONLY" in out
    assert "Team: Utah" in out


def test_cli_dynasty_alias_and_team_flag(tmp_path, capsys):
    from cfb_coach.cli import main

    rc = main(["play", "-o", "cpu", "--dynasty", "utah", "--team", "Wake Forest", "--db", str(tmp_path / "y.db"),
               "--once", "1&10 d"])
    out = capsys.readouterr().out
    assert rc == 0 and "Team: Wake Forest (--team)" in out and "DEFENSE: OFF" in out and "PLAY: " in out


def test_madden_civil_flag_still_sets_madden_mode(monkeypatch):
    import argparse

    from cfb_coach.cli import _apply_offense_mode_flags
    from cfb_coach.madden.scheme.mode import CIVIL, ENV_MODE

    monkeypatch.delenv(ENV_MODE, raising=False)
    _apply_offense_mode_flags(argparse.Namespace(civil_scheme_only=True, unrestricted_offense=False, game="madden27"))
    assert os.environ[ENV_MODE] == CIVIL
    monkeypatch.delenv(ENV_MODE, raising=False)
    _apply_offense_mode_flags(argparse.Namespace(civil_scheme_only=True, unrestricted_offense=False, game="cfb27"))
    assert ENV_MODE not in os.environ


def _cfb_ctrl(db, oid="cfb27civ_t"):
    from cfb_coach.cfb_scheme.cli import book_info
    from cfb_coach.live_server import LivePlayController
    ensure_opponent(db, oid, "T")
    sess = CivilSchemeSession(db, oid)
    ctrl = LivePlayController(db=db, opponent_id=oid, make_call=sess, parse_situation=parse_situation,
                              learn_summary=lambda: "", brand="CFB 27 Dynasty · civil book", dynasty="civil",
                              enable_execution_verify=True, standing_execution_attestation=True,
                              standing_defense_attestation=True, layout="madden",
                              book_info=lambda: book_info(bk.load(), cpu=False, team="Utah"))
    ctrl.start()
    return ctrl


def _skeleton(page):
    """Page structure without the call text: tags with id/class, plus the CSS and JS."""
    import re
    page = page.split("<title>", 1)[0] + page.split("</title>", 1)[1]
    page = re.sub(r'<h1 class="sr-only">[^<]*</h1>', "", page)
    page = re.sub(r'(id="(call|call-variation|gun-path|dyn|heard)"[^>]*>)[^<]*<', r"\1<", page)
    page = re.sub(r"const (OPP|BRAND|PLAY_CMD)[^\n]*\n", "", page)
    return re.findall(r'<[a-z0-9]+[^>]*(?:id|class)="[^"]*"[^>]*>', page), page.split("<style>", 1)[1].split("</style>", 1)[0]


def test_live_page_is_the_madden_page(tmp_path):
    """Same layout, sections, CSS and controls as the Madden live page; only the book content differs."""
    from cfb_coach.live_server import LivePlayController, render_live_html
    db = _db(tmp_path)
    try:
        ctrl = _cfb_ctrl(db)
        assert ctrl.madden_ui
        ctrl.call_only("3&8 opp 40")
        call = ctrl.last_call
        mad = LivePlayController(db=db, opponent_id="cfb27civ_t", make_call=lambda s, **k: call,
                                 parse_situation=parse_situation, learn_summary=lambda: "",
                                 brand="Madden 27 Franchise", enable_execution_verify=True,
                                 standing_execution_attestation=True)
        mad.last_call, mad.call_text = call, ctrl.call_text
        import re
        cfb_page, mad_page = render_live_html(ctrl), render_live_html(mad)
        # The one-tap opponent tag chips (t550u) are the only CFB-only block; Madden's page never has them.
        assert '<div id="tag-chips">' in cfb_page and "tag-chips" not in mad_page
        cfb_page = re.sub(r'<div id="tag-chips">.*?<style>[.]tagchip.*?</style>', "", cfb_page, flags=re.S)
        # Phase 3: the optional 'Changed play' setup picker is the other CFB-only control (Madden never has it).
        assert 'id="exec-setup"' in cfb_page and 'id="exec-setup"' not in mad_page
        cfb_page = re.sub(r'<label>or pick</label><select id="exec-setup".*?</select>', "", cfb_page, flags=re.S)
        a_tags, a_css = _skeleton(cfb_page)
        b_tags, b_css = _skeleton(mad_page)
        assert a_css == b_css
        assert [t for t in a_tags if "book" not in t] == [t for t in b_tags if "book" not in t]
    finally:
        db.close()


def test_live_page_shows_play_big_and_variation_block_like_madden(tmp_path):
    import html as _html

    from cfb_coach.live_server import _call_main, _call_variation, render_live_html
    db = _db(tmp_path)
    try:
        ctrl = _cfb_ctrl(db)
        ctrl.call_only("1&10 my 25")
        sv = ctrl.last_call.scheme_variant
        from cfb_coach.madden.scheme import display as dp
        tag = dp.short_variant(sv["variant_name"], sv["base_play"])
        main = _call_main(ctrl)
        assert main == f"{ctrl.last_call.formation} — {ctrl.last_call.play}" + (f" · {tag}" if tag else "")
        assert "[" not in main and "unlabeled" not in main
        page = render_live_html(ctrl)
        assert f'id="call" aria-live="polite">{_html.escape(main)}</div>' in page
        det = _call_variation(ctrl)
        assert det == dp.block_text(sv["display"])
        assert "VARIATION:" not in det and "ADJUSTMENTS:" not in det
        q = ctrl._qb_reads_state()
        assert q["status"] in ("guide", "guide_none")
        assert ".call-details" in page and 'id="qb-reads"' in page
        # defense: same terse block as Madden (MACRO / USER / numbered steps), no source/boilerplate lines
        ctrl.call_only("3&8 my 40 trips", side="defense")
        dmain, ddet = _call_main(ctrl), _call_variation(ctrl)
        assert dmain.startswith("4-2-5 ")
        assert ddet and "ADJ SOURCE" not in ddet and "UNVERIFIED" not in ddet and "[MACRO]" not in ddet
    finally:
        db.close()


def test_live_page_shows_gun_click_path_only_for_shotgun(tmp_path):
    import html as _html

    from cfb_coach.live_server import LivePlayController, _gun_path, render_live_html
    from cfb_coach.madden.scheme import display as dp
    db = _db(tmp_path)
    try:
        ctrl = _cfb_ctrl(db)
        path = ""
        for raw in ("3&8 opp 40", "1&10 my 25", "2&7 my 40", "3&2 opp 45", "rz 1&10 opp 15"):
            ctrl.call_only(raw)
            path = _gun_path(ctrl)
            if path:
                break
        assert path, f"expected a Gun call, got {getattr(ctrl.last_call, 'formation', None)!r}"
        assert path == dp.gun_click_path(ctrl.last_call.formation)
        page = render_live_html(ctrl)
        assert f'id="gun-path">{_html.escape(path)}</div>' in page
        ctrl.call_only("3&8 my 40 trips", side="defense")
        assert _gun_path(ctrl) == ""
        assert 'id="gun-path"></div>' in render_live_html(ctrl)
        # identical Madden layout still has an empty path even if the same call is copied over
        mad = LivePlayController(db=db, opponent_id="cfb27civ_t", make_call=lambda s, **k: ctrl.last_call,
                                 parse_situation=parse_situation, learn_summary=lambda: "",
                                 brand="Madden 27 Franchise", enable_execution_verify=True,
                                 standing_execution_attestation=True)
        mad.last_call, mad.call_text = ctrl.last_call, ctrl.call_text
        # last_call is the defense call above; copy a Gun formation onto a Madden brand
        class _Gun:
            formation = "Gun Doubles"
            play = "Mesh"
            side = "offense"
            macro = None
            scheme_variant = None
            ravens_defense = None
        mad.last_call, mad.ended = _Gun(), False
        assert _gun_path(mad) == ""
        assert 'id="gun-path"></div>' in render_live_html(mad)
    finally:
        db.close()


def test_live_flow_logs_snaps_with_recommended_variant_and_variety(tmp_path):
    """Outcome logging, auto-advance and variety read this session's snaps, exactly like Madden."""
    db = _db(tmp_path)
    try:
        ctrl = _cfb_ctrl(db)
        ctrl.call_only("1&10 my 25")
        for out, nxt in (("+4", "2&6 my 29"), ("+7", "1&10 my 36"), ("incomplete", "2&10 my 36"),
                         ("+3", "3&7 my 39"), ("+12", "1&10 opp 49")):
            r = ctrl.result_and_call(outcome=out, sit_raw=nxt)
            assert r["ok"], r
        rows = db.conn.execute("SELECT recommended_adjustment_id, executed_status, session_id FROM snaps "
                               "ORDER BY id").fetchall()
        assert len(rows) == 5
        assert all(str(r[0]).startswith("scheme:cfb_") and r[1] == "identified" and r[2] == ctrl.session_id
                   for r in rows)
        from cfb_coach.madden.scheme import coordinator as mc
        assert len(mc.recent_calls(db.conn, ctrl.session_id)) == 5
        r = ctrl.undo_last()
        assert db.conn.execute("SELECT COUNT(*) FROM snaps").fetchone()[0] == 4
    finally:
        db.close()


def test_reads_join_capture_line_wraps_and_keep_second_read():
    from cfb_coach.madden.scheme import display as dp
    tip = ("First read is the flat defender- if he sits, hit the HB. If he gets pulled out, hit the Zig.\n"
           "Second read is the TE Post. Versus Cover 3, the Stem Up pulls the outside third, leaving\n"
           "the TE Post wide open.")
    rows = dp.reads_display(tip)
    assert [r["order"] for r in rows] == ["1st", "2nd", "3rd", "Note"]
    assert rows[2]["text"] == "TE Post"
    assert rows[3]["text"].endswith("leaving the TE Post wide open")
