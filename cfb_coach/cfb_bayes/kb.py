"""Playbook knowledge base: the 267 ebook setups from the committed JSON books (never rebuilt from the PDF).

Each setup keeps its unique id (the book's variant_id), formation, base play, setup number, family, adjustments
and progression reads exactly as committed. Ebook coverage / situation tags are carried as *claims*: uncertain
prior features whose weight the engine only raises after validation shows they predict outcomes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from cfb_coach.cfb_scheme import book as bk

CLICK_ORDER_FILE = bk.DATA_DIR / "shotgun_click_order.json"


@dataclass(frozen=True)
class Setup:
    setup_id: str
    formation: str
    base_play: str
    setup_no: int
    family: str                      # pass | run | rpo
    adjustments: tuple[str, ...]     # guide text, in book order
    reads: str | None                # guide tips (progression reads) verbatim
    read_progression_in_guide: bool
    claimed_situations: tuple[str, ...]
    claimed_coverages: tuple[str, ...]
    field_zone: str
    badges: tuple[str, ...]
    shotgun_index: int | None        # in-game Shotgun list position (None for non-shotgun)
    callable: bool

    @property
    def keys(self) -> tuple[tuple[str, ...], ...]:
        """Nested hierarchy keys: family > formation > base play > setup."""
        return ((self.family,), (self.family, self.formation), (self.family, self.formation, self.base_play),
                (self.setup_id,))


@dataclass(frozen=True)
class KB:
    setups: dict[str, Setup]
    defense_calls: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.setups)

    def get(self, sid: str) -> Setup | None:
        return self.setups.get(sid)

    def siblings(self, sid: str) -> list[Setup]:
        s = self.setups[sid]
        return [x for x in self.setups.values() if (x.formation, x.base_play) == (s.formation, s.base_play)]


def _click_index() -> dict[str, int]:
    try:
        order = json.loads(CLICK_ORDER_FILE.read_text(encoding="utf-8")).get("order") or []
    except Exception:  # noqa: BLE001 — the click order is display metadata only
        return {}
    return {f: i for i, f in enumerate(order)}


def _setup_no(variant_id: str) -> int:
    tail = variant_id.rsplit("__", 1)[-1]
    return int(tail) if tail.isdigit() else 1


@lru_cache(maxsize=1)
def load() -> KB:
    books = bk.load()      # validates the committed contract (61 / 187 / 267 / 17) and fails closed
    clicks = _click_index()
    out: dict[str, Setup] = {}
    for v in books.variants:
        out[v.variant_id] = Setup(
            setup_id=v.variant_id, formation=v.formation, base_play=v.base_play, setup_no=_setup_no(v.variant_id),
            family=v.play_family, adjustments=tuple(str(a.get("guide_text") or "") for a in v.adjustments),
            reads=v.guide_tips, read_progression_in_guide=v.read_progression_in_guide,
            claimed_situations=tuple(v.situation_tags), claimed_coverages=tuple(v.coverage_tags),
            field_zone=v.field_zone, badges=tuple(v.badges), shotgun_index=clicks.get(v.formation),
            callable=v.callable)
    if len(out) != bk.EXPECTED_VARIANTS:
        raise bk.BookError(f"knowledge base has {len(out)} setups, contract says {bk.EXPECTED_VARIANTS}")
    return KB(out, tuple(c.call_id for c in books.defense))


def situation_claim_hit(setup: Setup, down: Any, distance: Any, yardline: Any) -> float:
    """1.0 when one of the setup's ebook situation tags fits this spot (same rule as the live coach)."""
    from cfb_coach.madden.scheme import priors as pr
    return pr._sit_match(setup.claimed_situations, down, distance, yardline)


def coverage_claim_hit(setup: Setup, shell: str | None) -> float | None:
    """Ebook coverage claim vs an OPTIONAL observed shell. None when no shell was observed (never assumed)."""
    if not shell or not setup.claimed_coverages:
        return None
    one = {"Cover 0", "Cover 1", "Cover 3", "Man Coverage"}
    two = {"Cover 2", "Cover 4", "Cover 6"}
    tags = set(setup.claimed_coverages)
    zero = {"Cover 0"}                                  # 0-high = no deep safety (Phase 3 shell chip)
    return 1.0 if ((shell == "one_high" and tags & one) or (shell == "two_high" and tags & two)
                   or (shell == "zero_high" and tags & zero)) else 0.0


def to_json(kb: KB) -> list[dict[str, Any]]:
    return [s.__dict__ | {"keys": [list(k) for k in s.keys]} for s in kb.setups.values()]
