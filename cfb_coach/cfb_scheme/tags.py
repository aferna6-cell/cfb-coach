"""One-tap opponent tags for CFB 27 civil human games (Aidan t550u, season review rec 1).

Every tag is optional and never blocks the next call. A tag is ONE short word (or a chip / hotkey on the live
page). It is expanded to the words the existing parsers already understand, then stored on the snap that just
ended the same way the "they ran" field is:

* defense snap -> the opponent's play (concept_typed / concept_seen), read by the 4-2-5 coordinator's
  opponent belief (ravens_defense.data.read_snaps -> concepts.classify) and bumped into the per-opponent
  tendency profile (tendency.mild_bump_concept);
* offense snap -> the coverage they played (coverage_typed / coverage_seen), read by the offense coverage
  belief (beliefs.live_belief) and bumped into their_coverage.

Nothing is guessed: an unknown word is stored verbatim and simply adds no belief mass.
"""
from __future__ import annotations

import re
from typing import Any

# (short code, what it expands to, hotkey) - opponent's play when WE were on defense.
DEFENSE_TAGS: tuple[tuple[str, str, str], ...] = (
    ("run", "run", "1"),
    ("rpo", "rpo", "2"),
    ("screen", "screen", "3"),
    ("quick", "quick", "4"),
    ("mesh", "mesh", "5"),
    ("cross", "cross", "6"),
    ("flood", "flood", "7"),
    ("verts", "four verts", "8"),
)
# coverage they played when WE were on offense.
OFFENSE_TAGS: tuple[tuple[str, str, str], ...] = (
    ("c0", "cover 0", "1"),
    ("c1", "cover 1", "2"),
    ("c2", "cover 2", "3"),
    ("c2m", "cover 2 man", "4"),
    ("c3", "cover 3", "5"),
    ("c4", "cover 4", "6"),
    ("c6", "cover 6", "7"),
    ("c9", "cover 9", "8"),
    ("tampa", "tampa 2", "9"),
    ("blitz", "blitz", "0"),
)
_DEF_ALIASES = {"fourverts": "four verts", "4verts": "four verts", "vert": "four verts", "verticals": "four verts",
                "crossers": "cross", "runs": "run", "pa": "play action"}
_OFF_ALIASES = {"cover0": "cover 0", "cover1": "cover 1", "cover2": "cover 2", "cover3": "cover 3",
                "cover4": "cover 4", "cover6": "cover 6", "cover9": "cover 9", "quarters": "cover 4",
                "palms": "cover 4 palms", "tampa2": "tampa 2", "c3sky": "cover 3 sky", "sky": "cover 3 sky",
                "c3m": "cover 3", "c1r": "cover 1", "robber": "cover 1", "zero": "cover 0"}


def _is_def(side: Any) -> bool:
    return str(side or "").lower().startswith("d")


def table(side: Any) -> dict[str, str]:
    tags = DEFENSE_TAGS if _is_def(side) else OFFENSE_TAGS
    out = {code: text for code, text, _k in tags}
    out.update(_DEF_ALIASES if _is_def(side) else _OFF_ALIASES)
    return out


def _key(word: Any) -> str:
    return str(word or "").strip().lower().replace(" ", "").replace("-", "")


def expand(text: Any, side: Any) -> str:
    """A known short code -> its parser words; anything else is returned as typed (trimmed)."""
    raw = " ".join(str(text or "").split())
    if not raw:
        return ""
    return table(side).get(_key(raw), raw)


def is_tag(word: Any, side: Any) -> bool:
    w = _key(word)
    return bool(w) and w in table(side)


def chips(side: Any) -> list[dict[str, str]]:
    tags = DEFENSE_TAGS if _is_def(side) else OFFENSE_TAGS
    return [{"code": c, "value": t, "key": k} for c, t, k in tags]


def hint_line(side: Any) -> str:
    tags = DEFENSE_TAGS if _is_def(side) else OFFENSE_TAGS
    what = "their play" if _is_def(side) else "their coverage"
    return f"  optional tag ({what}, one word): " + " · ".join(c for c, _t, _k in tags)


_RESULT_TAIL = re.compile(r"^(?P<head>.*?)(?:\s+(?P<tail>[A-Za-z][\w-]*))$")


def expand_result_tail(raw: str, side: Any) -> str:
    """Terminal result line '+7 c3' / 'incomplete mesh': expand a trailing short code in place."""
    m = _RESULT_TAIL.match((raw or "").strip())
    if not m or not m.group("head") or not is_tag(m.group("tail"), side):
        return raw
    return f"{m.group('head')} {expand(m.group('tail'), side)}"


def tag_snap(db: Any, snap_id: int | None, side: Any, text: Any, opponent_id: str, sit: Any = None) -> str | None:
    """Store one tag on an already-logged snap and bump the tendency profile. Returns the stored text, or None."""
    value = expand(text, side)
    if db is None or snap_id is None or not value:
        return None
    from cfb_coach.tendency import mild_bump_concept, mild_bump_coverage
    if _is_def(side):
        db.update_snap(int(snap_id), concept_typed=value, concept_seen=value)
        won = False
        try:
            row = db.conn.execute("SELECT result, down, distance FROM snaps WHERE id=?", (int(snap_id),)).fetchone()
            from cfb_coach.madden.model.defense_v1 import offense_won
            won = bool(offense_won(row[0], row[1], row[2])) if row else False
        except Exception:  # noqa: BLE001 - the tag still lands without a success flag
            won = False
        mild_bump_concept(db, opponent_id, value, sit, success=won)
    else:
        db.update_snap(int(snap_id), coverage_typed=value, coverage_seen=value)
        mild_bump_coverage(db, opponent_id, value, sit)
    return value
