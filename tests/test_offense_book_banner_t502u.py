"""t502u: the Bucs vs Panthers session ran on a stale checkout (3beb427, shared 49-play book), so only
the older shared-book plays were called. The play banner now names the offensive book, its size, the
cooldown, and the code commit, from the same resolver the live calls use."""
from __future__ import annotations

from cfb_coach.madden.franchise import BUCS, GIANTS, ONLINE, TITANS
from cfb_coach.madden.scheme import catalog as sc
from cfb_coach.madden.scheme.coordinator import offense_book_line


def test_bucs_banner_names_custom_book_129_no_cooldown_and_commit():
    line = offense_book_line(BUCS, "20e198d133af607b06865ea8deff0832f8b35fa0")
    assert line == ("OFFENSE BOOK: Lions/CPU custom book (civil_lions_cpu_book.json) — "
                    f"{sc.EXPECTED_LIONS_CPU_VARIANTS} plays, no play cooldown · code 20e198d")
    assert sc.EXPECTED_LIONS_CPU_VARIANTS == 129


def test_other_leagues_banner_matches_their_book_and_cooldown():
    assert offense_book_line(TITANS) == "OFFENSE BOOK: shared civil book — 49 plays, 5-snap play cooldown"
    assert offense_book_line(ONLINE) == "OFFENSE BOOK: shared civil book — 49 plays, 3-snap play cooldown"
    assert offense_book_line(GIANTS).startswith("OFFENSE BOOK: Lions/CPU custom book (civil_lions_cpu_book.json) — 129 plays, 3-snap")
