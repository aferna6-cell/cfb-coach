"""CFB 27 Shotgun click-path line (owner t539u / t540u): shortest wraparound clicks from index 0."""
from __future__ import annotations

from cfb_coach.cfb_scheme import book as bk
from cfb_coach.madden.scheme import display as dp


def test_order_is_one_to_one_with_every_book_gun_set():
    data = dp.shotgun_click_order()
    order = data["order"]
    assert len(order) == 44 and len(set(order)) == 44
    assert order[0] == "Gun Bunch Str Wide"
    books = bk.load()
    book_forms = {v.formation for v in books.variants}
    # Every book Gun set is represented (the Deuce card uses a combined book name).
    gun_book = {f for f in book_forms if f.startswith("Gun ") or f == "(multiple: Gun Deuce / Gun Wing)"}
    resolved = {dp.resolve_shotgun_formation(f) for f in gun_book}
    assert None not in resolved
    assert resolved == set(order)
    # No extra names, and Aidan's 44 said-names map uniquely onto the order.
    said = [row["said"] for row in data["aidan_names"]]
    mapped = [row["formation"] for row in data["aidan_names"]]
    assert len(said) == len(set(said)) == 44
    assert mapped == order
    leftovers = book_forms - gun_book
    assert all(dp.resolve_shotgun_formation(f) is None for f in leftovers)


def test_shortest_path_math_wraparound_and_ties():
    # 8-item ring, from index 0
    assert dp.click_path_label(0, 8) == "Gun → first"
    assert dp.click_path_label(1, 8) == "Gun → 1 right"
    assert dp.click_path_label(2, 8) == "Gun → 2 right"
    assert dp.click_path_label(3, 8) == "Gun → 3 right"
    assert dp.click_path_label(4, 8) == "Gun → 4 right"   # tie goes right
    assert dp.click_path_label(5, 8) == "Gun → 3 left"
    assert dp.click_path_label(7, 8) == "Gun → 1 left"
    # 44-item book: max 22 clicks; halfway tie goes right
    assert dp.click_path_label(0, 44) == "Gun → first"
    assert dp.click_path_label(22, 44) == "Gun → 22 right"
    assert dp.click_path_label(23, 44) == "Gun → 21 left"
    assert dp.click_path_label(43, 44) == "Gun → 1 left"
    assert dp.click_path_label(-1, 44) == ""
    assert dp.click_path_label(0, 0) == ""


def test_known_formations_and_deuce_alias():
    assert dp.gun_click_path("Gun Bunch Str Wide") == "Gun → first"
    assert dp.gun_click_path("Gun Bunch Str Offset") == "Gun → 4 right"
    assert dp.gun_click_path("Gun Doubles Flex Y Off Close") == "Gun → 7 right"
    assert dp.gun_click_path("Gun Tight Open") == "Gun → 1 left"
    # Book card title for Deuce resolves to the Deuce slot, not Gun Wing
    deuce = dp.gun_click_path("(multiple: Gun Deuce / Gun Wing)")
    assert deuce == dp.gun_click_path("Gun Deuce") == "Gun → 19 left"
    assert dp.gun_click_path("Gun Wing") == "Gun → 18 right"


def test_no_line_for_non_gun_formations():
    for name in ("Pistol Bunch TE", "Singleback Bunch Ace", "I Form Pro",
                 "Wildcat Jumbo Z Wk", "4-2-5 3 High", "4-2-5 Even", "", None):
        assert dp.gun_click_path(name) == ""


def test_no_line_in_madden_even_for_a_gun_name():
    assert dp.gun_click_path("Gun Doubles", enabled=False) == ""
    assert dp.gun_click_path("Gun Bunch Str Wide", enabled=False) == ""
    assert dp.gun_click_path("Gun Tight", enabled=False) == ""
