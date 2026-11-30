"""Load + validate the committed CFB 27 civil books (fail closed on a broken contract)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "cfb27_civil"
OFFENSE_FILE = DATA_DIR / "offense_book.json"
DEFENSE_FILE = DATA_DIR / "defense_book.json"

# Loader contract: counts of the committed books. A change here is a deliberate book change.
# Trimmed per Aidan t519u to the Notre Dame, Arizona State and Iowa State V2 schemes.
EXPECTED_FORMATIONS = 18
EXPECTED_PLAYS = 48
EXPECTED_VARIANTS = 64
EXPECTED_CALLABLE = 64
ALLOWED_SCHEMES = ("Notre Dame Offense", "Arizona State Offense", "Iowa State Offense V2")
EXPECTED_DEFENSE_CALLS = 17
EXPECTED_DEFENSE_FORMATIONS = ("4-2-5 3 High", "4-2-5 Even")
PLAY_FAMILIES = ("pass", "run", "rpo")
FIELD_ZONES = ("any", "red_zone", "any_incl_inside_10")


class BookError(RuntimeError):
    pass


@dataclass(frozen=True)
class Variant:
    variant_id: str
    variant_name: str | None
    formation: str
    base_play: str
    play_family: str
    adjustments: tuple[dict[str, Any], ...]
    guide_tips: str | None
    tips_truncated: bool
    read_progression_in_guide: bool
    situation_tags: tuple[str, ...]
    coverage_tags: tuple[str, ...]
    badges: tuple[str, ...]
    field_zone: str
    source_schemes: tuple[str, ...]
    owner_source: str
    unadjusted_allowed: bool
    callable: bool
    excluded_reason: str | None
    name_verified: bool
    notes: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return self.variant_name or self.base_play

    def adjustment_lines(self) -> list[str]:
        if not self.adjustments:
            return ["none in the guide (Aidan's own addition: run the play as drawn)"]
        return [f"{a['index']}) {a['guide_text']}" for a in self.adjustments]


@dataclass(frozen=True)
class DefenseCall:
    call_id: str
    group: str
    formation: str
    play: str
    macros: tuple[str, ...]
    adjustments: tuple[dict[str, Any], ...]
    adjustments_by_look: tuple[dict[str, Any], ...]
    madden_fallback_by_look: tuple[dict[str, Any], ...]
    user: str | None
    situation: str | None
    is_blitz: bool
    source: str | None
    optional_checks: tuple[str, ...] = ()


@dataclass
class Books:
    offense_meta: dict[str, Any]
    defense_meta: dict[str, Any]
    variants: list[Variant] = field(default_factory=list)
    defense: list[DefenseCall] = field(default_factory=list)

    @property
    def callable_variants(self) -> list[Variant]:
        return [v for v in self.variants if v.callable]

    def defense_by_id(self, cid: str) -> DefenseCall:
        for c in self.defense:
            if c.call_id == cid:
                return c
        raise KeyError(cid)

    @property
    def formation_count(self) -> int:
        return len({v.formation for v in self.variants})

    @property
    def play_count(self) -> int:
        return len({(v.formation, v.base_play) for v in self.variants})


def _variant(raw: dict[str, Any]) -> Variant:
    return Variant(
        variant_id=raw["variant_id"], variant_name=raw.get("variant_name"),
        formation=raw["formation"], base_play=raw["base_play"], play_family=raw["play_family"],
        adjustments=tuple(raw.get("adjustments") or ()), guide_tips=raw.get("guide_tips"),
        tips_truncated=bool(raw.get("guide_tips_possibly_truncated")),
        read_progression_in_guide=bool(raw.get("read_progression_in_guide")),
        situation_tags=tuple(raw.get("expert_situation_tags") or ()),
        coverage_tags=tuple(raw.get("expert_coverage_tags") or ()),
        badges=tuple(raw.get("badges") or ()), field_zone=raw.get("field_zone") or "any",
        source_schemes=tuple(raw.get("source_schemes") or ()), owner_source=raw.get("owner_source") or "",
        unadjusted_allowed=bool(raw.get("unadjusted_allowed")), callable=bool(raw.get("callable")),
        excluded_reason=raw.get("excluded_reason"), name_verified=bool(raw.get("name_verified")),
        notes=tuple(raw.get("notes") or ()),
    )


def _defense(raw: dict[str, Any]) -> DefenseCall:
    return DefenseCall(
        call_id=raw["call_id"], group=raw["group"], formation=raw["formation"], play=raw["play"],
        macros=tuple(raw.get("macros") or ()), adjustments=tuple(raw.get("adjustments") or ()),
        adjustments_by_look=tuple(raw.get("adjustments_by_look") or ()),
        madden_fallback_by_look=tuple(raw.get("madden_fallback_by_look") or ()),
        user=raw.get("user"), situation=raw.get("situation"), is_blitz=bool(raw.get("is_blitz")),
        source=raw.get("source"), optional_checks=tuple(raw.get("optional_checks") or ()),
    )


def validate(books: Books) -> None:
    """Raise BookError when the committed books break the contract (never call from a broken book)."""
    errs: list[str] = []
    if books.formation_count != EXPECTED_FORMATIONS:
        errs.append(f"formations {books.formation_count} != {EXPECTED_FORMATIONS}")
    if books.play_count != EXPECTED_PLAYS:
        errs.append(f"plays {books.play_count} != {EXPECTED_PLAYS}")
    if len(books.variants) != EXPECTED_VARIANTS:
        errs.append(f"variants {len(books.variants)} != {EXPECTED_VARIANTS}")
    if len(books.callable_variants) != EXPECTED_CALLABLE:
        errs.append(f"callable {len(books.callable_variants)} != {EXPECTED_CALLABLE}")
    ids = [v.variant_id for v in books.variants]
    if len(set(ids)) != len(ids):
        errs.append("duplicate variant_id")
    for v in books.variants:
        if v.name_verified:
            errs.append(f"{v.variant_id}: name_verified must stay false until Aidan confirms in game")
        if v.play_family not in PLAY_FAMILIES:
            errs.append(f"{v.variant_id}: bad play_family {v.play_family}")
        if v.field_zone not in FIELD_ZONES:
            errs.append(f"{v.variant_id}: bad field_zone {v.field_zone}")
        if v.callable and not v.adjustments and not v.unadjusted_allowed:
            errs.append(f"{v.variant_id}: callable without setup")
        if v.owner_source != "aidan_typed_in_doc" and not set(v.source_schemes) & set(ALLOWED_SCHEMES):
            errs.append(f"{v.variant_id}: not from an allowed scheme {ALLOWED_SCHEMES}")
        if not v.callable and not v.excluded_reason:
            errs.append(f"{v.variant_id}: excluded without a reason")
    if len(books.defense) != EXPECTED_DEFENSE_CALLS:
        errs.append(f"defense calls {len(books.defense)} != {EXPECTED_DEFENSE_CALLS}")
    for c in books.defense:
        if c.formation not in EXPECTED_DEFENSE_FORMATIONS:
            errs.append(f"{c.call_id}: formation {c.formation} not in 4-2-5 Zone Pressure scope")
        if not c.adjustments and not c.adjustments_by_look:
            errs.append(f"{c.call_id}: defensive call without adjustments")
        if "6-1" in c.formation:
            errs.append(f"{c.call_id}: 6-1 is not in 4-2-5 Zone Pressure")
    if errs:
        raise BookError("CFB 27 civil book contract broken: " + "; ".join(errs[:8]))


@lru_cache(maxsize=1)
def load() -> Books:
    off = json.loads(OFFENSE_FILE.read_text(encoding="utf-8"))
    de = json.loads(DEFENSE_FILE.read_text(encoding="utf-8"))
    variants = [_variant(v) for f in off["formations"] for p in f["plays"] for v in p["variants"]]
    books = Books(
        offense_meta={k: v for k, v in off.items() if k != "formations"},
        defense_meta={k: v for k, v in de.items() if k != "calls"},
        variants=variants, defense=[_defense(c) for c in de["calls"]],
    )
    validate(books)
    return books


def banner_line(books: Books, commit: str | None) -> str:
    """Startup banner (like Madden offense_book_line): book, formations, plays/variants, defense book, commit."""
    om, dm = books.offense_meta, books.defense_meta
    n3 = sum(1 for c in books.defense if c.group == "3_high")
    nm = sum(1 for c in books.defense if c.group == "match_4_2_5_even")
    return (
        f"OFFENSE BOOK: {om.get('book_label')} — {books.formation_count} formations, "
        f"{books.play_count} plays, {len(books.variants)} variants ({len(books.callable_variants)} callable, "
        f"{len(books.variants) - len(books.callable_variants)} flagged)\n"
        f"DEFENSE BOOK: {dm.get('book_label')} — {n3} 3 High calls + {nm} match coverages "
        f"(no 6-1 in this book)\n"
        f"CODE: {commit or 'unknown commit'} · names not verified in game yet"
    )
