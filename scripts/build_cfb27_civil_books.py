"""Build the committed CFB 27 civil books from the box-local scheme drafts.

Inputs (box-local, NOT committed — they sit next to paid Civil.GG captures):
  offense: <dir>/offense_book/scheme.json   (built from Aidan's offense Google Doc)
  defense: <dir>/defense_book/scheme.json   (built from Aidan's defense PDF)

Outputs (committed, text only — no screenshots, OCR dumps or raw pages):
  cfb_coach/data/cfb27_civil/offense_book.json
  cfb_coach/data/cfb27_civil/defense_book.json

Nothing is invented: setup lines, tips, tags and names are copied as captured.
play_family is the only derived field (keyword rule on the play name, labeled).
Usage: python3 scripts/build_cfb27_civil_books.py /workspace/cfb_dynasty
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "cfb_coach" / "data" / "cfb27_civil"

_POS = r"(?:TE|HB|FB|QB|WR|RB|X|Y|Z|H|F|Slot|Solo|Outside|Inside|Middle|Left|Right|Strong|Weak|Bunch|Point|Top|Bottom|#\d)"
_TARGET_RE = re.compile(rf"^(?P<action>.+?)\s+(?P<target>(?:{_POS})(?:\s+{_POS})*)$")

_RUN_WORDS = re.compile(
    r"\b(zone|power|counter|dive|draw|toss|stretch|duo|blast|iso|trap|off tackle|gut|lead|option|"
    r"direct|sweep|insert|scissors|runs?)\b", re.I)
_PASS_WORDS = re.compile(r"\b(pass|swing|screen|bubble|flat|wheel|post|corner|mesh|flood)\b", re.I)


def play_family(play: str, badges: list[str] | None) -> str:
    name = play or ""
    if re.search(r"\bRPO\b|Alert|\bRead\b", name) and not re.search(r"Zone Read", name):
        return "rpo"
    if _RUN_WORDS.search(name) and not re.search(r"\b(HB Pass|Over HB Pass|PA\b)", name):
        return "run"
    if "Maryland I Mini Scheme" in name:
        return "run"
    return "pass"


def adjustment(line: str, index: int) -> dict:
    raw = line.strip()
    macro = bool(re.search(r"\bMACRO\b", raw))
    core = re.sub(r"\s*\[?\bMACRO\b\]?\s*", " ", raw).strip(" -–:")
    m = _TARGET_RE.match(core)
    target, action = (m.group("target"), m.group("action")) if m else (None, core)
    return {"index": index, "target": target, "action": action, "macro_marked": macro,
            "guide_text": raw}


def field_zone(situations: list[str] | None) -> str:
    s = set(situations or [])
    if "Redzone Inside 10" in s:
        return "any_incl_inside_10"
    if "Redzone 10 20" in s:
        return "red_zone"
    return "any"


# Aidan t522u: confirm previously uncallable names, drop what he cut, split Wildcat.
DROP_FORMATIONS = {
    "Maryland I Close",
    "Gun Go Go Offset Over",
    "Gun Go Go Slot Open",
    "Pistol Strong",
    "Pistol Bunch 6OL",
}
DROP_PLAYS = {
    ("Gun Y Off Trio Close", "Empty MTN Salem"),
    ("Gun Bunch Quads Offset", "Redzone Runs (Redzone Run Game Overview)"),
}
CONFIRMED_NO_SETUP_NOTE = (
    "Name confirmed by Aidan t522u. No readable setup in the guide; "
    "called with no adjustments (none invented)."
)
WILDCAT_SPLIT_NOTE = (
    "Aidan t522u: the Civil.GG 'Blast Zone' card is two separate plays, Blast and Zone. "
    "Setup and tips are the original card text, shown on both — nothing invented."
)
DROPPED_OVERVIEW = {
    "formation": "Gun Bunch Quads Offset",
    "play": "Redzone Runs (Redzone Run Game Overview)",
    "reason": "overview card, not a play — dropped (Aidan confirmed other names; this cannot be called as one play)",
}


def _copy(v: dict) -> dict:
    return json.loads(json.dumps(v))


def split_wildcat_blast_zone(variant: dict) -> list[dict]:
    plays = []
    for play, vid in (("Blast", "cfb_wildcatjumbozwk__blast__1"),
                      ("Zone", "cfb_wildcatjumbozwk__zone__1")):
        v = _copy(variant)
        v["variant_id"] = vid
        v["base_play"] = play
        v["play_family"] = play_family(play, v.get("badges"))
        notes = list(v.get("notes") or [])
        if WILDCAT_SPLIT_NOTE not in notes:
            notes.append(WILDCAT_SPLIT_NOTE)
        v["notes"] = notes
        plays.append({"play": play, "variant_count": 1, "variants": [v]})
    return plays


def apply_t522u(book: dict) -> dict:
    """Apply Aidan's t522u cuts, Wildcat split, and name confirmations. Does not invent setups."""
    formations = []
    confirmed = []
    for f in book["formations"]:
        if f["formation"] in DROP_FORMATIONS:
            continue
        plays = []
        for p in f["plays"]:
            if (f["formation"], p["play"]) in DROP_PLAYS:
                continue
            if f["formation"] == "Wildcat Jumbo Z Wk" and p["play"] == "Blast Zone":
                plays.extend(split_wildcat_blast_zone(p["variants"][0]))
                continue
            variants = []
            for v in p["variants"]:
                if not v["callable"]:
                    # Overview cards must be dropped, never promoted to a play.
                    if "overview" in (v.get("excluded_reason") or "") or re.search(
                            r"Mini Scheme|Overview", p["play"]):
                        raise RuntimeError(
                            f"overview left in book after drops: {f['formation']} {p['play']}"
                        )
                    v = _copy(v)
                    v["callable"] = True
                    v["excluded_reason"] = None
                    v["unadjusted_allowed"] = True
                    v["adjustments"] = []
                    v["guide_setup_text"] = []
                    notes = list(v.get("notes") or [])
                    if CONFIRMED_NO_SETUP_NOTE not in notes:
                        notes.append(CONFIRMED_NO_SETUP_NOTE)
                    v["notes"] = notes
                    confirmed.append(v["variant_id"])
                variants.append(v)
            plays.append({"play": p["play"], "variant_count": len(variants), "variants": variants})
        if plays:
            formations.append({"formation": f["formation"], "play_count": len(plays), "plays": plays})
    n_var = n_call = n_flag = n_tips = 0
    flagged = []
    for f in formations:
        for p in f["plays"]:
            for v in p["variants"]:
                n_var += 1
                n_call += int(bool(v["callable"]))
                if v.get("guide_tips"):
                    n_tips += 1
                if not v["callable"]:
                    n_flag += 1
                    flagged.append(v["variant_id"])
    book = {**book, "formations": formations}
    book["counts"] = {
        "formations": len(formations),
        "plays": sum(f["play_count"] for f in formations),
        "variants": n_var,
        "callable_variants": n_call,
        "flagged_not_callable": n_flag,
        "variants_with_guide_tips": n_tips,
    }
    book["flagged_not_callable_variant_ids"] = flagged
    book["owner_edits_t522u"] = {
        "confirmed_no_setup_variant_ids": confirmed,
        "removed_formations": sorted(DROP_FORMATIONS),
        "removed_plays": [{"formation": a, "play": b} for a, b in sorted(DROP_PLAYS)],
        "dropped_overview": DROPPED_OVERVIEW,
        "wildcat_split": {
            "formation": "Wildcat Jumbo Z Wk",
            "from_play": "Blast Zone",
            "to_plays": ["Blast", "Zone"],
        },
    }
    return book


def build_offense(src: Path) -> dict:
    d = json.loads(src.read_text(encoding="utf-8"))
    formations = []
    n_var = n_call = n_flag = n_tips = 0
    flagged = []
    for f in d["formations"]:
        plays = []
        for p in f["plays"]:
            variants = []
            for v in p["variants"]:
                n_var += 1
                setup = [s for s in (v.get("setup") or []) if s and s.strip()]
                aidan = bool(v.get("aidan_addition"))
                tips = v.get("tips") or None
                if tips:
                    n_tips += 1
                callable_ = bool(setup) or aidan
                reason = None
                if not setup and not aidan:
                    reason = "no readable setup captured in the guide screenshots — not called until Aidan adds it"
                    n_flag += 1
                    flagged.append(v["id"])
                if re.search(r"Mini Scheme|Overview", p["play"]):
                    callable_ = False
                    reason = "overview card (several plays), not one play — not called; its text is guide text only"
                    n_flag += 1
                    flagged.append(v["id"])
                n_call += callable_
                notes = list(v.get("notes") or [])
                if v.get("title_inferred"):
                    notes.append("title inferred from neighbouring capture — confirm in game")
                variants.append({
                    "variant_id": "cfb_" + v["id"],
                    "variant_name": v.get("variant") or (f"{p['play']}" if aidan else None),
                    "macro_label_visible": bool(v.get("macro_label_visible")),
                    "formation": f["formation"],
                    "base_play": p["play"],
                    "play_family": play_family(p["play"], v.get("badges")),
                    "play_family_source": "derived_from_play_name",
                    "adjustments": [adjustment(s, i + 1) for i, s in enumerate(setup)],
                    "guide_setup_text": setup,
                    "guide_tips": tips,
                    "guide_tips_possibly_truncated": bool(v.get("tips_possibly_truncated")),
                    "read_progression_in_guide": bool(v.get("read_progression_available")),
                    "expert_situation_tags": list(v.get("situations") or []),
                    "expert_coverage_tags": list(v.get("coverage_tags") or []),
                    "badges": list(v.get("badges") or []),
                    "field_zone": field_zone(v.get("situations")),
                    "source_schemes": list(v.get("source_schemes") or []),
                    "capture_count": len(v.get("source_images") or []),
                    "owner_source": "aidan_typed_in_doc" if aidan else "civil_gg_capture_in_aidan_doc",
                    "unadjusted_allowed": aidan and not setup,
                    "callable": callable_,
                    "excluded_reason": reason,
                    "name_verified": False,
                    "verified_in_user_game": False,
                    "title_inferred": bool(v.get("title_inferred")),
                    "notes": notes,
                })
            plays.append({"play": p["play"], "variant_count": len(variants), "variants": variants})
        formations.append({"formation": f["formation"], "play_count": len(plays), "plays": plays})
    built = {
        "schema_version": "cfb27_civil_offense_book.v1",
        "book_id": "cfb27_aidan_custom_offense_v1",
        "book_label": "Aidan CFB 27 custom offense (Civil.GG doc)",
        "game": "cfb27",
        "owner_instruction": "Offense calls ONLY from this book. Tips/reads shown verbatim as guide text; never invent reads.",
        "source": "Aidan's CFB 27 offense Google Doc (Civil.GG screenshots + his typed lines); text transcribed by OCR",
        "name_verified_note": "Every name is name_verified=false until Aidan confirms it in game.",
        "counts": {"formations": len(formations),
                   "plays": sum(f["play_count"] for f in formations),
                   "variants": n_var, "callable_variants": n_call,
                   "flagged_not_callable": n_flag, "variants_with_guide_tips": n_tips},
        "flagged_not_callable_variant_ids": ["cfb_" + x for x in flagged],
        "formations": formations,
    }
    return apply_t522u(built)


def build_defense(src: Path) -> dict:
    d = json.loads(src.read_text(encoding="utf-8"))
    calls = []
    for c in d["combined_call_list"]:
        g = c.get("group", "")
        if g.startswith("A_"):
            adj = [a for a in c["adjustments"]]
            calls.append({
                "call_id": c["id"], "group": "3_high", "formation": "4-2-5 3 High",
                "play": c["play"], "macros": c.get("macros") or [],
                "adjustments": [{"guide_text": a, "macro_marked": "[MACRO]" in a,
                                 "optional": "(Optional)" in a} for a in adj],
                "user": c.get("user"), "situation": c.get("situation"),
                "is_blitz": bool(c.get("is_blitz")), "source": c.get("source"),
                "adjustments_by_look": [], "madden_fallback_by_look": [],
                "name_verified": False,
            })
        elif g == "B_match_coverage":
            if not (c.get("formation_options") or {}).get(
                    next((k for k in c["formation_options"] if k.startswith("4-2-5 Zone Pressure")), ""), False):
                continue
            play = c["play"]
            if play.startswith("Cover 9"):
                play = "Cover 9"
            calls.append({
                "call_id": c["id"], "group": "match_4_2_5_even", "formation": "4-2-5 Even",
                "play": play, "macros": [], "adjustments": [],
                "adjustments_by_look": [{"look": x["look"], "source": x["source"],
                                         "adjustments": [{"guide_text": a} for a in x["adjustments"]]}
                                        for x in c.get("adjustments_by_look_cfb_pdf") or []],
                "madden_fallback_by_look": c.get("adjustments_by_look_madden_guide_fallback") or [],
                "madden_fallback_label": "Madden match-guide rule — NOT in the CFB PDF, unverified in CFB 27",
                "optional_checks": c.get("optional_checks") or [],
                "user": None, "situation": "match coverage", "is_blitz": False,
                "source": c.get("source"), "name_verified": False,
            })
    return {
        "schema_version": "cfb27_civil_defense_book.v1",
        "book_id": "cfb27_425_zone_pressure_v1",
        "book_label": "4-2-5 Zone Pressure (4-2-5 3 High + 4-2-5 Even match coverages)",
        "game": "cfb27",
        "owner_instruction": ("Defense calls ONLY from 4-2-5 Zone Pressure: the 4-2-5 3 High calls + the match "
                              "coverages in 4-2-5 Even incl Cover 2 Match. No 6-1 in this book: the run check is "
                              "the 3 High Run Defense card. Every call is shown with its adjustments."),
        "source": "Aidan's defense PDF (Civil.GG 4-2-5 3 High + College Match Guide), transcribed",
        "excluded": {
            "cfb_even61_run_check_c4": "4-3 Even 6-1 is not in 4-2-5 Zone Pressure",
            "madden_nickel_stock": "Madden nickel stock calls are not match calls and not in the CFB PDF",
        },
        "six_one_note": ("The Run Defense card says to check into 6-1 Cover 4 Quarters against a serious runner; "
                         "4-2-5 Zone Pressure has no 6-1, so the coach stays in 3 High Run D."),
        "gaps": d.get("ambiguities") or [],
        "calls": calls,
    }


def main(root: str) -> None:
    base = Path(root)
    OUT.mkdir(parents=True, exist_ok=True)
    off = build_offense(base / "offense_book" / "scheme.json")
    de = build_defense(base / "defense_book" / "scheme.json")
    (OUT / "offense_book.json").write_text(json.dumps(off, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "defense_book.json").write_text(json.dumps(de, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(off["counts"]), len(de["calls"]), "defense calls")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/workspace/cfb_dynasty")
