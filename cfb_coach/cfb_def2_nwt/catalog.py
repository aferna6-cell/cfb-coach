"""Load + structurally validate the CFB27-DEF2-NWT catalog (v1.0). Shared by the coordinator, the tests and the validator."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

DATA = Path(__file__).parent / "data" / "def2_catalog_v1.0.json"
FORMATIONS = ("Nickel Wide", "3-4 Tite")
MACROS = ("Base Stunt", "C3 Cloud Left", "C3 Cloud Right", "Cover 2 Match", "34 Base")
LINE_KINDS = ("macro", "stunt", "adj", "if", "user")
_PS_TOKENS = re.compile(r"\b(?:L1|R1|L2|R2|L3|R3|Triangle|Square|Circle|Cross)\b")
_BANNED = re.compile(r"unverified|not for competitive|competitive use", re.I)


def _texts(setup: dict[str, Any]):
    for ln in setup.get("lines") or []:
        for k in ("text", "label", "buttons", "if"):
            if isinstance(ln.get(k), str):
                yield ln[k]
        for n in ln.get("names") or []:
            yield n


def validate_catalog(cat: dict[str, Any]) -> list[str]:
    """Structural checks only: the 2 formations, the 5 macros, 18 setups each with a play + macro (unless the PDF lists none)."""
    errs: list[str] = []
    if tuple(cat.get("formations") or ()) != FORMATIONS:
        errs.append("formations must be exactly %s" % (FORMATIONS,))
    if tuple(cat.get("macros") or ()) != MACROS:
        errs.append("macros must be exactly the five saved macros %s" % (MACROS,))
    setups = cat.get("setups") or []
    ids = [s.get("setup_id") for s in setups]
    if len(setups) != 18 or len(set(ids)) != 18:
        errs.append("expected 18 unique setups, got %d (%d unique)" % (len(setups), len(set(ids))))
    for s in setups:
        sid = s.get("setup_id")
        if s.get("formation") not in FORMATIONS:
            errs.append("%s: formation %r not one of the 2" % (sid, s.get("formation")))
        if not str(s.get("play") or "").strip():
            errs.append("%s: no play" % sid)
        macros: list[str] = []
        for ln in s.get("lines") or []:
            if ln.get("k") not in LINE_KINDS:
                errs.append("%s: bad line kind %r" % (sid, ln.get("k")))
            if ln.get("k") == "macro":
                macros += ln.get("names") or []
                if ln.get("pick_by") and len(ln.get("names") or []) != 2:
                    errs.append("%s: pick_by macro needs two names" % sid)
            if ln.get("k") == "if" and ln.get("group") and not ln.get("keys"):
                errs.append("%s: grouped if-line without keys" % sid)
            if ln.get("k") == "adj" and not str(ln.get("label") or "").strip():
                errs.append("%s: adjustment without a label" % sid)
        bad = [m for m in macros if m not in MACROS]
        if bad:
            errs.append("%s: macro(s) outside the five: %s" % (sid, bad))
        if not macros and s.get("macro_in_pdf", True):
            errs.append("%s: no macro" % sid)
        if macros and not s.get("macro_in_pdf", True):
            errs.append("%s: macro_in_pdf=false but a macro is set" % sid)
        txt = " | ".join(_texts(s))
        if _PS_TOKENS.search(txt):
            errs.append("%s: PlayStation button token in card text (Xbox only)" % sid)
        if _BANNED.search(txt):
            errs.append("%s: verification/availability tag left in card text" % sid)
    pk = cat.get("packages") or []
    if len(pk) != 19:
        errs.append("expected 19 packages, got %d" % len(pk))
    covered = {sid for p in pk for sid in p.get("setup_ids") or []}
    if covered != set(ids):
        errs.append("packages do not cover exactly the 18 setups (diff %s)" % sorted(covered ^ set(ids)))
    return errs


@lru_cache(maxsize=1)
def load() -> dict[str, Any]:
    """Fail closed: a broken catalog never reaches live play."""
    cat = json.loads(DATA.read_text(encoding="utf-8"))
    errs = validate_catalog(cat)
    if errs:
        raise ValueError("CFB27-DEF2-NWT catalog invalid: " + "; ".join(errs))
    return cat


def setups() -> dict[str, dict[str, Any]]:
    return {s["setup_id"]: s for s in load()["setups"]}
