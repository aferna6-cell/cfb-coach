"""CFB 27 civil dynasty: offense only from Aidan's custom book, defense only from 4-2-5 Zone Pressure.

Contract: book counts, no invented reads (READS = guide tips verbatim or an explicit none),
every defensive call shows its adjustments, CPU vs human logged apart, Madden flags untouched.
"""
from __future__ import annotations

import dataclasses
import json
import os
import random

import pytest

from cfb_coach.cfb_scheme import book as bk
from cfb_coach.cfb_scheme import coordinator as co
from cfb_coach.cfb_scheme.live import (
    GUIDE_LABEL, NO_GUIDE_READS, CivilSchemeSession, ensure_opponent, opponent_id_for, opponent_profile,
)
from cfb_coach.situation import parse_situation

SITS = ["1&10 my 25", "2&7 my 40", "3&2 opp 45", "3&9 opp 35", "4&1 opp 30", "rz 1&10 opp 15",
        "2&5 opp 6", "1&10 my 5", "3&12 my 30 score 10-17 q4", "2&6 opp 40 score 24-14 q4",
        "1&10 opp 40 2min score 13-17 q4", "2&3 my 45 cover 2", "3&6 opp 38 man"]
LOOKS = [None, "bunch", "trips", "2x2", "empty", "stacks", "doubles flex y off close"]


def _sit(raw, side="offense"):
    return parse_situation(raw, default_side=side)


@pytest.fixture()
def books():
    return bk.load()


# ------------------------------------------------------------------ loader contract

def test_loader_contract_counts(books):
    assert books.formation_count == bk.EXPECTED_FORMATIONS == 60
    assert books.play_count == bk.EXPECTED_PLAYS == 177
    assert len(books.variants) == bk.EXPECTED_VARIANTS == 249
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
REMOVED_PLAYS = {
    ("Gun Y Off Trio Close", "Empty MTN Salem"),
    ("Gun Bunch Quads Offset", "Redzone Runs (Redzone Run Game Overview)"),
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


# ------------------------------------------------------------------ offense: only the book, no invented reads

def test_offense_calls_only_from_book_and_reads_are_guide_text(books):
    by_id = {v.variant_id: v for v in books.callable_variants}
    seen = set()
    for seed in range(40):
        s = CivilSchemeSession(None, "cfb27civ_t", rng=random.Random(seed))
        for raw in SITS:
            call = s(_sit(raw))
            v = by_id[call.call_id]  # KeyError = a play outside the callable book
            seen.add(v.variant_id)
            assert (call.formation, call.play) == (v.formation, v.base_play)
            text = call.format()
            q = call.guide_reads
            if v.guide_tips:
                paras = [p.strip() for p in v.guide_tips.split("\n") if p.strip()]
                assert f"READS — {GUIDE_LABEL}:" in text
                assert q["status"] == "guide" and [r["text"] for r in q["reads"]] == paras
                for p in paras:
                    assert p in v.guide_tips and ("  " + p) in text
            else:
                assert "READS: " + NO_GUIDE_READS in text
                assert q["status"] == "guide_none" and q["reads"] == []
            for line in v.adjustment_lines():
                assert line in text
            assert "name not verified in game" in text
    assert len(seen) > 60


def test_every_read_line_in_display_is_guide_text(books):
    """Scan the READS block: each line is a guide paragraph or the truncation flag — nothing generated."""
    by_id = {v.variant_id: v for v in books.variants}
    s = CivilSchemeSession(None, "cfb27civ_t", rng=random.Random(7))
    for _ in range(150):
        call = s(_sit(random.Random(_).choice(SITS)))
        lines = call.format().split("\n")
        if not any(line.startswith("READS — ") for line in lines):
            continue
        i = next(k for k, line in enumerate(lines) if line.startswith("READS — "))
        for line in lines[i + 1:]:
            if not line.startswith("  "):
                break
            body = line.strip()
            assert body in by_id[call.call_id].guide_tips or body == "(guide text may be cut off in the capture)"


def test_trailing_late_and_protecting_lead():
    neutral, _ = co.run_probability(_sit("2&8 opp 40"), [])
    trail, why = co.run_probability(_sit("2&8 opp 40 score 14-21 q4"), [])
    protect, _ = co.run_probability(_sit("2&8 opp 40 score 21-14 q4"), [])
    assert trail == co.RUN_P_MIN and any("trailing late" in w for w in why)
    assert protect > neutral > trail
    short_trail, _ = co.run_probability(_sit("2&2 opp 40 score 14-17 q4"), [])
    assert short_trail <= co.TRAIL_RUN_P_MAX


def test_inside_ten_passes_are_guide_tagged(books):
    by_id = {v.variant_id: v for v in books.variants}
    for seed in range(60):
        s = CivilSchemeSession(None, "x", rng=random.Random(seed))
        v = by_id[s(_sit("2&5 opp 6")).call_id]
        assert v.play_family != "pass" or v.field_zone == "any_incl_inside_10"


def test_trailing_late_avoids_runs_on_long_yardage(books):
    by_id = {v.variant_id: v for v in books.variants}
    fams = [by_id[CivilSchemeSession(None, "x", rng=random.Random(i))(_sit("3&9 opp 45 score 10-20 q4")).call_id].play_family
            for i in range(80)]
    assert fams.count("pass") >= 75


# ------------------------------------------------------------------ defense: every call with its adjustments

def test_every_defensive_call_has_adjustments_for_every_look(books):
    for c in books.defense:
        for look in LOOKS:
            lines = co.defense_adjustment_lines(c, look, books)
            assert lines and all(x.strip() for x in lines)
            body = [x for x in lines if x.strip()[:1].isdigit()]
            assert body, (c.call_id, look)


def test_defense_adjustments_are_sourced(books):
    sources = set()
    for c in books.defense:
        sources |= {a["guide_text"] for a in c.adjustments}
        for x in c.adjustments_by_look:
            sources |= {a["guide_text"] for a in x["adjustments"]}
    for c in books.defense:
        for look in LOOKS:
            for line in co.defense_adjustment_lines(c, look, books):
                t = line.strip()
                if t[:1].isdigit():
                    assert t.split(") ", 1)[1] in sources
                else:
                    assert t.startswith(("CFB guide", "MADDEN GUIDE FALLBACK", "BOOK NOTE", "BASE COVERAGE",
                                         "OPTIONAL CHECK", "no CFB card")), t


def test_live_defensive_calls_show_adjustments_and_stay_in_book(books):
    ids = {c.call_id for c in books.defense}
    for seed in range(30):
        s = CivilSchemeSession(None, "cfb27civ_t", rng=random.Random(seed))
        for raw in SITS + ["2&6 bunch", "3&7 2x2", "1&10 rpo", "2&4 qb run"]:
            call = s(_sit(raw + " d", "defense"))
            assert call.side == "defense" and call.call_id in ids
            text = call.format()
            assert "ADJUSTMENTS (guide, in order):" in text
            assert call.scheme_variant["adjustment_lines"]
            assert "6-1" not in call.formation and "Nickel" not in call.formation


def test_run_check_is_3_high_run_d_not_6_1(books):
    s = CivilSchemeSession(None, "x", rng=random.Random(0))
    picks = [CivilSchemeSession(None, "x", rng=random.Random(i))(_sit("3&1 opp 40 d", "defense")) for i in range(50)]
    run_d = [p for p in picks if p.call_id == "h3_run_d"]
    assert len(run_d) >= 25
    text = run_d[0].format()
    assert "3 High Run D" in text and "BOOK NOTE" in text and "Texas 4 Man for Inside Runs" in text
    assert s.books.defense_by_id("h3_run_d")


def test_rpo_and_qb_run_looks_pick_their_cards():
    assert CivilSchemeSession(None, "x", rng=random.Random(1))(_sit("1&10 rpo d", "defense")).call_id == "h3_upd_rpo_d"
    assert CivilSchemeSession(None, "x", rng=random.Random(1))(_sit("1&10 qb run d", "defense")).call_id == "h3_upd_qb_rpo_d"


def test_cfb_guide_card_used_for_matching_look(books):
    c = books.defense_by_id("cfb_match_quarters")
    lines = co.defense_adjustment_lines(c, "bunch", books)
    assert lines[0] == "CFB guide vs Bunch:"
    tr = co.defense_adjustment_lines(c, "trips", books)
    assert any(x.startswith("MADDEN GUIDE FALLBACK vs trips (not in the CFB PDF") for x in tr)


# ------------------------------------------------------------------ CPU vs human, logging, profile

def test_cpu_offense_only_by_default_and_logged_apart(tmp_path):
    from cfb_coach.db import CoachDB

    db = CoachDB(tmp_path / "c.db")
    try:
        cpu = CivilSchemeSession(db, opponent_id_for("cpu"), rng=random.Random(1))
        assert cpu.game_type == "cpu" and not cpu.defense_on
        assert cpu(_sit("2&7 d", "defense")).side == "offense"
        assert CivilSchemeSession(db, "cpu", cpu_defense=True).defense_on
        oid = opponent_id_for("Wake Forest")
        assert oid == "cfb27civ_wake_forest"
        ensure_opponent(db, oid, "Wake Forest")
        hum = CivilSchemeSession(db, oid, rng=random.Random(1))
        assert hum.game_type == "human" and hum.defense_on
        assert hum(_sit("2&7 d", "defense")).side == "defense"
        rows = db.conn.execute("SELECT game_type, opponent_id, side FROM cfb27_civil_calls").fetchall()
        assert {(r["game_type"], r["opponent_id"]) for r in rows} == {("cpu", "cpu"), ("human", oid)}
    finally:
        db.close()


def test_opponent_profile_counts_only_that_opponent(tmp_path):
    from cfb_coach.db import CoachDB

    db = CoachDB(tmp_path / "p.db")
    try:
        for oid in ("cfb27civ_a", "cfb27civ_b"):
            ensure_opponent(db, oid, oid)
        for i in range(5):
            db.conn.execute("INSERT INTO snaps (ts, opponent_id, side, down, distance, concept_seen) VALUES (?,?,?,?,?,?)",
                            ("t", "cfb27civ_a", "defense", 3, 1, "inside zone"))
        db.conn.execute("INSERT INTO snaps (ts, opponent_id, side, down, distance, concept_seen) VALUES (?,?,?,?,?,?)",
                        ("t", "cfb27civ_b", "defense", 3, 1, "mesh"))
        db.conn.commit()
        pa = opponent_profile(db, "cfb27civ_a", _sit("3&1"))
        pb = opponent_profile(db, "cfb27civ_b", _sit("3&1"))
        assert pa["n_bucket"] == 5 and pa["run_rate_bucket"] == 1.0
        assert pb["n_bucket"] == 1 and pb["run_rate_bucket"] == 0.0
    finally:
        db.close()


# ------------------------------------------------------------------ CLI + live screen

def test_cli_once_prints_banner_and_call(tmp_path, capsys):
    from cfb_coach.cli import main

    rc = main(["play", "--game", "cfb27", "-o", "Wake Forest", "--civil-scheme-only", "--db", str(tmp_path / "x.db"),
               "--once", "3&8 opp 40"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "OFFENSE BOOK: Aidan CFB 27 custom offense" in out and "60 formations, 177 plays, 249 variants" in out
    assert "DEFENSE BOOK: 4-2-5 Zone Pressure" in out and "CODE: " in out
    assert "OFFENSE — " in out and "SETUP / ADJUSTMENTS" in out and "READS" in out
    assert "Team: Utah" in out


def test_cli_dynasty_alias_and_team_flag(tmp_path, capsys):
    from cfb_coach.cli import main

    rc = main(["play", "-o", "cpu", "--dynasty", "utah", "--team", "Wake Forest", "--db", str(tmp_path / "y.db"),
               "--once", "1&10 d"])
    out = capsys.readouterr().out
    assert rc == 0 and "Team: Wake Forest (--team)" in out and "DEFENSE: OFF" in out and "OFFENSE — " in out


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


def test_live_page_shows_guide_reads_panel(tmp_path):
    from cfb_coach.db import CoachDB
    from cfb_coach.live_server import LivePlayController, render_live_html

    db = CoachDB(tmp_path / "h.db")
    try:
        sess = CivilSchemeSession(db, "cfb27civ_t", rng=random.Random(3))
        ctrl = LivePlayController(db=db, opponent_id="cfb27civ_t", make_call=sess, parse_situation=parse_situation,
                                  learn_summary=lambda: "", brand="CFB Coach · civil book", dynasty="civil")
        html = render_live_html(ctrl)
        assert 'id="qb-reads"' in html
        ctrl.last_call = sess(_sit("3&8 opp 40"))
        q = ctrl._qb_reads_state()
        assert q["status"] in ("guide", "guide_none")
        st = json.dumps(ctrl.state())
        assert "qb_reads" in st
        plain = LivePlayController(db=db, opponent_id="x", make_call=sess, parse_situation=parse_situation,
                                   learn_summary=lambda: "", brand="CFB Coach")
        assert 'id="qb-reads"' not in render_live_html(plain)
    finally:
        db.close()


def test_live_page_play_call_is_big_blue_details_are_small(tmp_path):
    """Only the OFFENSE/DEFENSE play-call line is huge blue; adjustments and reads are normal text."""
    import html as _html

    from cfb_coach.db import CoachDB
    from cfb_coach.live_server import (
        LivePlayController, _call_main, _call_variation, _split_live_call_text, render_live_html,
    )

    sample = (
        "OFFENSE — Gun Normal Y Off: RPO Alert QB Power\n"
        "VARIATION: unlabeled variant 2 [cfb_gunnormalyoff__rpoalertqbpower__2]\n"
        "SETUP / ADJUSTMENTS (guide, in order):\n"
        "  1) Snap The Ball\n"
        "READS — GUIDE TEXT (Civil.GG, verbatim — not verified in game):\n"
        "  read the end\n"
        "WHY: bomb play when we need chunk yards"
    )
    main, rest = _split_live_call_text(sample)
    assert main == "OFFENSE — Gun Normal Y Off: RPO Alert QB Power"
    assert "VARIATION:" in rest and "SETUP / ADJUSTMENTS" in rest
    assert "READS —" in rest and "chunk yards" in rest
    assert "OFFENSE —" not in rest

    db = CoachDB(tmp_path / "style.db")
    try:
        sess = CivilSchemeSession(db, "cfb27civ_t", rng=random.Random(3))
        ctrl = LivePlayController(
            db=db, opponent_id="cfb27civ_t", make_call=sess, parse_situation=parse_situation,
            learn_summary=lambda: "", brand="CFB Coach · civil book", dynasty="civil",
        )
        call = sess(_sit("1&10 my 25"))
        ctrl.last_call, ctrl.call_text = call, call.format()
        page = render_live_html(ctrl)
        main = _call_main(ctrl)
        details = _call_variation(ctrl)
        assert main.startswith("OFFENSE — ")
        assert "VARIATION:" not in main and "SETUP / ADJUSTMENTS" not in main
        assert "READS" not in main and "WHY:" not in main
        assert "VARIATION:" in details and "SETUP / ADJUSTMENTS" in details
        call_box = page.split('<div class="call" id="call">', 1)[1].split("</div>", 1)[0]
        assert call_box == _html.escape(main)
        assert "VARIATION:" not in call_box
        var_open = page.split('<div class="call-details" id="call-variation">', 1)[1]
        var_box = var_open.split("</div>", 1)[0]
        assert "VARIATION:" in var_box and "SETUP / ADJUSTMENTS" in var_box
        assert ".call-details" in page and "font-size: 1rem; font-weight: 400" in page
        assert "font-size: 1.25rem; font-weight: 700" not in page
        assert "function splitLiveCall" in page
        assert '$("call").textContent = parts.main' in page

        # Defense: play-call line big, adjustments small.
        dcall = sess(_sit("1&10 my 25", side="defense"))
        ctrl.last_call, ctrl.call_text = dcall, dcall.format()
        dmain, drest = _call_main(ctrl), _call_variation(ctrl)
        assert dmain.startswith("DEFENSE — ")
        assert "ADJUSTMENTS" not in dmain
        assert "ADJUSTMENTS" in drest
        dpage = render_live_html(ctrl)
        dbox = dpage.split('<div class="call" id="call">', 1)[1].split("</div>", 1)[0]
        assert dbox == _html.escape(dmain)
        assert "ADJUSTMENTS" not in dbox
        assert "ADJUSTMENTS" in dpage.split('<div class="call-details" id="call-variation">', 1)[1]
    finally:
        db.close()
