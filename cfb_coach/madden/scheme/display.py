"""Terse live-page display shared by the Madden and CFB 27 civil books (owner t530u / t531u).

Display only: nothing here changes which play or adjustment is called.

* Offense lists every individual adjustment as its own short step (t541u). A macro name is never shown;
  macro-marked steps are expanded to the book's own wording. Steps are never invented.
* Defense still shows only the macro name to call, not the steps inside it.
* Reads are a short ordered list built by splitting the guide tip into its sentences / "then" steps.
  Nothing is invented: every read line is a trimmed piece of the guide's own text.
"""
from __future__ import annotations

import html
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

_MACRO_TOKEN = re.compile(r"\s*\[\s*MACRO\s*\]|\s*\bMACRO\b(?!\s*:)")   # the guide's uppercase step marker
_SELECT_MACRO = re.compile(r"^(?:or\s+)?select\s+macro\s*:\s*(.+)$", re.I)
_NUMBER = re.compile(r"^\s*\d+\)\s*")
# A step with no player/route/setup word is guide commentary ("Good overall run"), not an adjustment.
_STEP_WORD = re.compile(
    r"\b(TE\d?|HB\d?|FB|QB|WR\d?|Slot|Point|Iso|Solo|Bunch|Mike|DE|DL|LB|Safety|Corner|Snap|Block|Stem|Motion|"
    r"Untarget|ID|Flip|Audible|Shift|Hot Route|Streak|Drag|Flat|Fade|Post|Slant|Wheel|Curl|Crosser|Cross|"
    r"In Route|Out Route|Zig|Comeback|Sluggo|Swing|Texas Route|Return|Angle|Spot|Select|Pinch|Contain|Spread|"
    r"Shade|Commit|User|Blitz|Stunt|Man|Zone|Spy|Hook|Call)\b")
_QUALIFIER = re.compile(r"\b(Iso|Solo|Outside|Inside|Point|Middle|Bunch|Doubles|Trips|Slot|Man|HB|TE|WR|Or|If|then)$|"
                        r"\b(?:Or|If|then)\b", re.I)
NO_ADJUSTMENTS = "no adjustments — run it as drawn"


def clean_step(text: str) -> str:
    """Strip the guide's MACRO markers and list numbering from one adjustment step."""
    t = _NUMBER.sub("", html.unescape(str(text or "")))
    t = _MACRO_TOKEN.sub("", t)
    return re.sub(r"\s{2,}", " ", t).strip(" ,;")


def step_line(target: Any, action: Any, text: Any = "") -> str:
    """``<player>: <action>`` when the book split the step, else the cleaned guide wording."""
    target, action = clean_step(target or ""), clean_step(action or "")
    guide = clean_step(text or "")
    lossless = not guide or guide.lower() == f"{action} {target}".lower()
    if target and action and lossless and not _QUALIFIER.search(action):
        return f"{target}: {action}"
    return clean_step(text or action)


def is_step(line: str, *, structured: bool) -> bool:
    return bool(line) and (structured or bool(_STEP_WORD.search(line)))


def offense_display(steps: Iterable[Mapping[str, Any]], macro_name: str | None) -> dict[str, Any]:
    """Offense adjustments: each book/guide step listed; never a macro name (t541u).

    Macro-marked steps are expanded to their own wording from the book. ``Select macro`` /
    ``build this macro`` commentary is dropped, not shown as a step. ``missing_macro`` is
    the macro's name when it was marked but the book has no expandable steps.
    """
    steps = list(steps)
    name = clean_step(macro_name) if macro_name else None
    lines: list[str] = []
    expanded = 0
    saw_macro = False
    for s in steps:
        if s.get("macro_marked"):
            saw_macro = True
        structured = bool(s.get("target") and s.get("action"))
        line = step_line(s.get("target"), s.get("action"), s.get("guide_text"))
        if _macro_commentary(line, name):
            continue
        if is_step(line, structured=structured) and line not in lines:
            lines.append(line)
            if s.get("macro_marked"):
                expanded += 1
    missing = (name or "unnamed macro") if saw_macro and expanded == 0 else None
    return {"macro": None, "user": None, "lines": lines, "missing_macro": missing}


def _macro_commentary(line: str, macro: str | None = None) -> bool:
    """True for 'select/build this macro' notes — not an individual adjustment."""
    if not line:
        return False
    low = line.lower()
    if _SELECT_MACRO.match(line) or low.startswith("recommended: build this"):
        return True
    if low.startswith("note:") and ("macro" in low or "set up your" in low):
        return True
    return bool(macro) and _redundant_with_macro(line, macro)


def _redundant_with_macro(line: str, macro: str) -> bool:
    m = _SELECT_MACRO.match(line)
    names = {x.strip().lower() for x in re.split(r"\s*[/+]\s*", macro)} | {macro.strip().lower()}
    if m and clean_step(m.group(1)).strip('"').lower() in names:
        return True
    low = line.lower()
    return low.startswith("recommended: build this") or (
        low.startswith("note:") and ("macro" in low or "set up your" in low))


def defense_display(lines: Sequence[str], macro: str | None, user: str | None) -> dict[str, Any]:
    """Defense: MACRO + USER once each, then the remaining steps (Select-Macro duplicates dropped)."""
    macro = clean_step(macro) if macro else None
    full_user = clean_step(user) if user else None
    user = re.sub(r"^user\s+", "", full_user, flags=re.I) if full_user else None
    out: list[str] = []
    for raw in lines:
        line = clean_step(raw)
        if not line or (macro and _redundant_with_macro(line, macro)) or (full_user and line == full_user):
            continue
        if line not in out:
            out.append(line)
    return {"macro": macro, "user": user, "lines": out}


def block_text(d: Mapping[str, Any] | None) -> str:
    """The small-text block under the big blue call: MACRO, USER, then numbered steps."""
    if not d:
        return ""
    out: list[str] = []
    if d.get("macro"):
        out.append("MACRO: " + str(d["macro"]))
    if d.get("user"):
        out.append("USER: " + str(d["user"]))
    out += [f"{i}) {line}" for i, line in enumerate(d.get("lines") or [], 1)]
    if not out:
        out.append(NO_ADJUSTMENTS)
    return "\n".join(out)


def short_variant(name: Any, play: Any) -> str:
    """'MTN Deep Post 2' on play 'MTN Deep Post' -> 'v2'; 'unlabeled variant 3' -> 'v3'; same name -> ''."""
    name, play = str(name or "").strip(), str(play or "").strip()
    norm = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())  # noqa: E731
    if not name or norm(name) == norm(play):
        return ""
    m = re.fullmatch(r"unlabeled variant\s+(\d+)", name, re.I)
    if m:
        return "v" + m.group(1)
    m = re.fullmatch(r"(.+?)\s*(\d+)", name)
    if m and norm(m.group(1)) == norm(play):
        return "v" + m.group(2)
    if play and name.lower().startswith(play.lower()):
        rest = name[len(play):].strip(" -·")
        return ("v" + rest) if re.fullmatch(r"\d+", rest) else rest
    return name


# --- reads -----------------------------------------------------------------------------------------------

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])|(?<=[.!?])\n+")
_WRAP = re.compile(r"(?<![.!?])\s*\n+\s*")     # capture line-wraps mid-sentence: join, don't split
_NTH = re.compile(r"^(?:your\s+)?(?:second|2nd|third|3rd|fourth|4th|next)\s+(?:read|look)\s+(?:is\s+)?"
                  r"(?:(?:the|our|your)\s+)?", re.I)
_FIRST = re.compile(r"^(?:your\s+)?(?:first|1st)\s+(?:read|look)\s+(?:is\s+)?(?:(?:the|our|your)\s+)?", re.I)
_LAST = re.compile(r"\b(last (?:read|look|option)|check ?down|throw it away)\b", re.I)
_PROGRESS = re.compile(r"^(?:if\b|then\b|next\b|"
                       r"check\b|work (?:back|to|the)|look to|read the|hit\b)", re.I)
_TACTICAL = re.compile(r"\b(cover \d|man|(?<!hb )(?<!inside )(?<!outside )zone|blitz(?:es)?|bomb|press|hash|"
                       r"inside the 20|red ?zone)\b", re.I)
_LEAD_FILLER = re.compile(r"^(?:and|so|also|then|now)\s*,?\s+", re.I)
_TAIL_JUNK = re.compile(r"^(redzone|inside own|short ya|medium yardage|long yardage)\b", re.I)


def _tidy(s: str) -> str:
    s = html.unescape(s).strip()
    s = re.sub(r"\s*-\s+", " — ", s)          # "Slot Fade- snap-throw it" -> "Slot Fade — snap-throw it"
    s = _LEAD_FILLER.sub("", s)
    s = re.sub(r"\s+—\s+\w+(?:\s+\w+)?\s*[.!?]?$", "", s) if re.search(r"—\s+\w+(?:\s+\w+)?\s*[.!?]?$", s) \
        and len(s.rsplit("—", 1)[1].split()) <= 2 and len(s.rsplit("—", 1)[0]) > 40 else s   # capture garble tail
    s = re.sub(r"\s{2,}", " ", s).strip(" .")
    return s[:1].upper() + s[1:] if s else s


def _split_then(sentence: str) -> list[str]:
    """'First look is the Drag, then the Post, and the HB Streak is a late window' -> 3 steps."""
    parts = re.split(r",?\s+then\s+(?:the\s+)?|,\s+and\s+(?=the\b)", sentence, flags=re.I)
    return [p for p in (x.strip(" ,") for x in parts) if p]


_ORD = ["1st", "2nd", "3rd", "4th", "5th", "6th"]


def reads_display(tips: str | None, beats: Sequence[str] = ()) -> list[dict[str, str]]:
    """Ordered read lines from guide tip text. Empty list when the guide has no tip text."""
    if not tips:
        return [{"order": "Beats", "text": ", ".join(beats)}] if beats else []
    text = _WRAP.sub(" ", html.unescape(tips))
    sentences = [s for s in (_tidy(x) for x in _SENT.split(text)) if s and not _TAIL_JUNK.match(s)]
    first_i = next((i for i, s in enumerate(sentences) if _FIRST.match(s) or re.search(
        r"\b(?:first|1st) (?:read|look)\b|\bread the .+ first\b", s, re.I)), None)
    progression: list[str] = []
    last: list[str] = []
    notes: list[str] = []
    if first_i is not None:
        for i, s in enumerate(sentences):
            if i == first_i:
                body = _FIRST.sub("", s)
                body = re.sub(r"^read the (.+?) first\b", r"\1", body, flags=re.I)
                progression += [_tidy(p) for p in _split_then(body)]
            elif i > first_i and _NTH.match(s) and len(progression) < 6:
                progression += [_tidy(p) for p in _split_then(_NTH.sub("", s))]
            elif i > first_i and _LAST.search(s):
                last.append(s)
            elif i > first_i and (_PROGRESS.match(s) or re.search(r"\bthen\b", s, re.I)) and len(progression) < 4:
                progression += [_tidy(p) for p in _split_then(s)]
            elif _TACTICAL.search(s) and len(notes) < 2:
                notes.append(s)
    else:
        # No read progression in the guide: the shortest key clause (first sentence), plus one tactical note.
        key = sentences[0] if sentences else ""
        notes = [key] if key else []
        tac = next((s for s in sentences[1:] if _TACTICAL.search(s)), None)
        if tac:
            notes.append(tac)
    out = [{"order": _ORD[min(i, len(_ORD) - 1)], "text": p} for i, p in enumerate(progression[:6])]
    out += [{"order": "Last", "text": s} for s in last[:1]]
    if beats:
        out.append({"order": "Beats", "text": ", ".join(beats)})
    out += [{"order": "Note" if progression else "Key", "text": s} for s in notes]
    return out


# --- CFB 27 Shotgun click path (owner t539u / t540u) ---------------------------------------------

_GUN_ORDER_FILE = Path(__file__).resolve().parents[2] / "data" / "cfb27_civil" / "shotgun_click_order.json"


@lru_cache(maxsize=1)
def shotgun_click_order() -> dict[str, Any]:
    """In-game Shotgun list order and book-name aliases for the CFB 27 civil book."""
    return json.loads(_GUN_ORDER_FILE.read_text(encoding="utf-8"))


def resolve_shotgun_formation(formation: str | None, data: Mapping[str, Any] | None = None) -> str | None:
    """Canonical in-game Gun set name, or None when the formation is not in the Shotgun list."""
    name = str(formation or "").strip()
    if not name:
        return None
    data = data or shotgun_click_order()
    name = (data.get("aliases") or {}).get(name, name)
    order = list(data.get("order") or [])
    return name if name in order else None


def click_path_label(index: int, n: int, *, prefix: str = "Gun") -> str:
    """Shortest wraparound path from index 0. Ties go right. Zero clicks: ``Gun → first``."""
    if n <= 0 or index < 0 or index >= n:
        return ""
    right = index
    left = (n - index) % n
    if right == 0:
        return f"{prefix} → first"
    if left < right:
        return f"{prefix} → {left} left"
    return f"{prefix} → {right} right"


def gun_click_path(formation: str | None, *, enabled: bool = True,
                   data: Mapping[str, Any] | None = None) -> str:
    """Terse click-count line for a CFB 27 Shotgun formation, or '' when it should not be shown.

    ``enabled`` is False for Madden and any non-CFB 27 game. Non-Gun formations also return ''.
    """
    if not enabled:
        return ""
    name = resolve_shotgun_formation(formation, data)
    if not name:
        return ""
    data = data or shotgun_click_order()
    order = list(data["order"])
    return click_path_label(order.index(name), len(order))
