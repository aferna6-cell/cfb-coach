"""Render one catalog setup as an offense-style defensive card: big call, then macro, stunt, adjustments (Xbox buttons), short
"If" lines, and the user line only if the PDF lists one. Names only for anything the PDF gives no buttons for."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

MACRO_PICK_KEYS = {"slot": ("slot_left", "slot_right"), "strength": ("strength_left", "strength_right")}


@dataclass
class Card:
    setup_id: str
    formation: str
    play: str
    title: str                      # "Nickel Wide — Cover 4 Palms" (the big blue call)
    macro: str | None               # the macro name to call (None when the PDF lists none)
    lines: list[str] = field(default_factory=list)   # everything under the call, in card order (macro first)
    user: str | None = None


def _macro_text(line: dict[str, Any], obs: frozenset[str]) -> tuple[str, bool]:
    names = list(line["names"])
    pick = line.get("pick_by")
    if pick:
        left, right = MACRO_PICK_KEYS[pick]
        if left in obs and right not in obs:
            return names[0], True
        if right in obs and left not in obs:
            return names[1], True
        return "%s or %s (by %s side)" % (names[0], names[1], "slot corner" if pick == "slot" else "strength"), False
    return ", ".join(names), True


def render(setup: dict[str, Any], obs: Iterable[str] = (), play: str | None = None) -> Card:
    obs = frozenset(obs)
    play = play or setup["play"]
    lines = setup["lines"]
    # a group is "resolved" when an observation selects one of its if-lines; then only the match shows
    resolved: dict[str, bool] = {}
    for ln in lines:
        if ln["k"] == "if" and ln.get("group") and obs.intersection(ln.get("keys") or ()):
            resolved[ln["group"]] = True
    out: list[str] = []
    macro_name: str | None = None
    macro_resolved_pick: str | None = None
    supersedes = False
    user_lines: list[str] = []
    for ln in lines:
        k = ln["k"]
        if k == "macro":
            text, ok = _macro_text(ln, obs)
            macro_name = text
            if ok and ln.get("pick_by"):
                macro_resolved_pick = ln["pick_by"]
            out.append("Macro: " + text)
        elif k == "stunt":
            out.append("Stunt: " + ln["text"])
        elif k == "adj":
            out.append(ln["label"] + (": " + ln["buttons"] if ln.get("buttons") else ""))
        elif k == "if":
            grp = ln.get("group")
            if grp and macro_resolved_pick == grp:
                continue                      # the macro line already carries this answer
            if grp and resolved.get(grp) and not obs.intersection(ln.get("keys") or ()):
                continue
            if ln.get("supersedes_user") and (not grp or resolved.get(grp)):
                supersedes = True
            out.append("If %s: %s" % (ln["if"], ln["text"]))
        elif k == "user":
            user_lines.append("User: " + ln["text"])
    user = None
    if user_lines and not supersedes:
        user = user_lines[0]
        out.append(user)
    return Card(setup["setup_id"], setup["formation"], play, "%s — %s" % (setup["formation"], play), macro_name, out, user)


def block_text(card: Card, why: str | None = None) -> str:
    """The small-text block under the big blue call: numbered lines, then one short why line."""
    rows = ["%d) %s" % (i, t) for i, t in enumerate(card.lines, 1)] or ["no adjustments"]
    if why:
        rows.append("why: " + why)
    return "\n".join(rows)
