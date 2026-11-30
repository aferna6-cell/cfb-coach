"""Live CFB 27 civil-scheme caller: Call objects, session state, logging and opponent profiles."""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from cfb_coach.cfb_scheme import book as bk
from cfb_coach.cfb_scheme import coordinator as co
from cfb_coach.playcaller import Call

GUIDE_LABEL = "GUIDE TEXT (Civil.GG, verbatim — not verified in game)"
NO_GUIDE_READS = "No read progression in the guide for this play — none shown (the coach does not invent reads)"
CPU_OPPONENT = "cpu"
OPP_PREFIX = "cfb27civ_"

_RUN_TEXT = re.compile(
    r"\b(run|zone|power|counter|dive|draw|toss|stretch|duo|blast|iso|trap|sweep|option|keeper|scramble|qb run)\b",
    re.I)
_PASS_TEXT = re.compile(
    r"\b(pass|mesh|flood|verts?|verticals|post|corner|slant|smash|dagger|screen|curl|drive|cross|"
    r"incomplete|inc|sack|int|intercept\w*|catch|caught|completion)\b", re.I)


def opponent_id_for(raw: str) -> str:
    """CPU stays the shared 'cpu' id (offense-only rules); a human team gets its own namespaced id."""
    key = re.sub(r"[^a-z0-9]+", "_", (raw or "").strip().lower()).strip("_")
    if key in ("cpu", "cpu_dynasty", "computer", "ai"):
        return CPU_OPPONENT
    if not key:
        raise ValueError("opponent is required")
    return key if key.startswith(OPP_PREFIX) else OPP_PREFIX + key


def ensure_opponent(db: Any, oid: str, display: str) -> None:
    if db is None or oid == CPU_OPPONENT:
        return
    db.conn.execute(
        "INSERT OR IGNORE INTO opponents (id, display_name, team_now, skill, confidence, profile_json)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (oid, display, display, None, "new", json.dumps({"source": "cfb27_civil", "game_type": "human"})),
    )
    db.conn.commit()


def _ensure_tables(db: Any) -> None:
    db.conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS cfb27_civil_calls (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            game_type TEXT NOT NULL,
            opponent_id TEXT NOT NULL,
            dynasty TEXT,
            team TEXT,
            side TEXT NOT NULL,
            down INTEGER, distance INTEGER, yardline INTEGER, quarter INTEGER,
            score_us INTEGER, score_them INTEGER,
            call_id TEXT NOT NULL,
            formation TEXT, play TEXT, variant TEXT,
            why TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_cfb27_civil_calls_opp ON cfb27_civil_calls(game_type, opponent_id);
        """
    )
    db.conn.commit()


def classify_opp_play(text: str | None) -> str | None:
    t = text or ""
    if _RUN_TEXT.search(t) and not re.search(r"\b(rpo|pa|play action)\b", t, re.I):
        return "run"
    if _PASS_TEXT.search(t):
        return "pass"
    return None


def opponent_profile(db: Any, oid: str, sit: Any, *, since_snap_id: int = 0) -> dict[str, Any]:
    """Per-opponent tendency profile from this opponent's logged defensive snaps (their offense)."""
    if db is None:
        return {}
    rows = db.conn.execute(
        "SELECT id, down, distance, concept_seen, play, result, notes FROM snaps "
        "WHERE opponent_id = ? AND side = 'defense' AND id > ? ORDER BY id DESC LIMIT 400",
        (oid, since_snap_id),
    ).fetchall()
    f = co.Field.of(sit)
    bucket = co.dist_bucket(f.distance)
    tot = {"run": 0, "pass": 0}
    bk_ = {"run": 0, "pass": 0}
    for r in rows:
        kind = classify_opp_play(" ".join(str(r[k] or "") for k in ("concept_seen", "play", "result", "notes")))
        if not kind:
            continue
        tot[kind] += 1
        if (r["down"] or 1) == f.down and co.dist_bucket(r["distance"]) == bucket:
            bk_[kind] += 1
    n_all, n_b = sum(tot.values()), sum(bk_.values())
    return {
        "n_all": n_all, "run_rate_all": (tot["run"] / n_all) if n_all else None,
        "n_bucket": n_b, "run_rate_bucket": (bk_["run"] / n_b) if n_b else None,
    }


@dataclass
class SchemeCall(Call):
    lines: list[str] = field(default_factory=list)
    scheme_variant: dict[str, Any] | None = None
    guide_reads: dict[str, Any] | None = None
    call_id: str = ""

    def format(self) -> str:  # noqa: A003 — mirrors Call.format
        return "\n".join(self.lines)


def guide_reads_state(v: bk.Variant) -> dict[str, Any]:
    """QB READS panel payload: the guide tips verbatim, or an explicit 'none in the guide'."""
    if not v.guide_tips:
        return {"status": "guide_none", "label": "GUIDE TEXT", "note": NO_GUIDE_READS, "reads": []}
    paras = [p.strip() for p in v.guide_tips.split("\n") if p.strip()]
    note = "guide text, verbatim" + (" · capture may be cut off" if v.tips_truncated else "")
    return {"status": "guide", "label": GUIDE_LABEL,
            "reads": [{"order": f"TIP {i}", "name": "GUIDE", "text": p} for i, p in enumerate(paras, 1)],
            "basis": note, "note": note,
            "read_progression_in_guide": v.read_progression_in_guide}


def offense_lines(v: bk.Variant, info: dict[str, Any], sit: Any) -> list[str]:
    name = v.variant_name or "(no macro label in the guide)"
    out = [
        f"OFFENSE — {v.formation}: {v.base_play}",
        f"VARIATION: {name} [{v.variant_id}]",
        "SETUP / ADJUSTMENTS (guide, in order):",
    ]
    out += ["  " + x for x in v.adjustment_lines()]
    if v.guide_tips:
        out.append(f"READS — {GUIDE_LABEL}:")
        out += ["  " + p.strip() for p in v.guide_tips.split("\n") if p.strip()]
        if v.tips_truncated:
            out.append("  (guide text may be cut off in the capture)")
    else:
        out.append("READS: " + NO_GUIDE_READS)
    if v.situation_tags or v.coverage_tags:
        out.append("GUIDE TAGS: " + ", ".join(list(v.situation_tags) + list(v.coverage_tags)))
    out.append(f"FAMILY: {v.play_family} · P(run) this snap {info['p_run']:.2f} · drew {info['family_draw']}")
    if info.get("gate") and info["gate"] != "any":
        out.append(f"FIELD: {info['gate']}")
    flags = ["name not verified in game"]
    if v.owner_source == "aidan_typed_in_doc":
        flags.append("Aidan's own addition (no guide card)")
    flags += list(v.notes)
    out.append("CHECK: " + "; ".join(flags))
    if info.get("why"):
        out.append("WHY: " + " · ".join(info["why"]))
    return out


def defense_lines(c: bk.DefenseCall, adj: list[str], info: dict[str, Any]) -> list[str]:
    out = [f"DEFENSE — {c.formation}: {c.play}  [{c.call_id}]"]
    if c.call_id == "h3_run_d":
        out[0] = f"DEFENSE — {c.formation}: 3 Double Cloud + 3 High Run D  [{c.call_id}]"
    if c.macros:
        out.append("MACRO: " + " / ".join(c.macros))
    if c.user:
        out.append("USER: " + c.user)
    out.append("ADJUSTMENTS (guide, in order):")
    out += ["  " + x for x in adj]
    out.append(f"BOOK: 4-2-5 Zone Pressure · look {info.get('look') or 'not given'} · P(opp run) {info['p_run']:.2f}")
    if info.get("why"):
        out.append("WHY: " + " · ".join(info["why"]))
    return out


class CivilSchemeSession:
    """One live game: offense from the custom book, defense from 4-2-5 Zone Pressure."""

    def __init__(self, db: Any, opponent_id: str, *, dynasty: str = "civil", team: str | None = None,
                 cpu_defense: bool = False, defense_on: bool = True, rng: random.Random | None = None):
        self.books = bk.load()
        self.db = db
        self.opponent_id = opponent_id
        self.dynasty = dynasty
        self.team = team
        self.game_type = "cpu" if opponent_id == CPU_OPPONENT else "human"
        self.defense_on = defense_on and (self.game_type == "human" or cpu_defense)
        self.rng = rng or random.Random()
        self.o_ids: list[str] = []
        self.o_fams: list[str] = []
        self.o_plays: list[tuple[str, str]] = []
        self.d_ids: list[str] = []
        self.since_snap_id = 0
        if db is not None:
            _ensure_tables(db)
            key = f"cfb27_civil_first_snap:{opponent_id}"
            raw = db.get_meta(key)
            if raw is None:
                row = db.conn.execute("SELECT COALESCE(MAX(id), 0) AS m FROM snaps").fetchone()
                raw = str(int(row["m"] if row else 0)) if opponent_id == CPU_OPPONENT else "0"
                db.set_meta(key, raw)
            self.since_snap_id = int(raw)

    # make_call(sit, **kwargs) signature used by the CLI loop and LivePlayController
    def __call__(self, sit: Any, **_: Any) -> SchemeCall:
        return self.call(sit)

    def call(self, sit: Any) -> SchemeCall:
        if getattr(sit, "side", "offense") == "defense" and not self.defense_on:
            sit.side = "offense"
            note = "CPU game = offense-only (add --cpu-defense for defense calls)"
        else:
            note = ""
        if sit.side == "defense":
            out = self._defense(sit)
        else:
            out = self._offense(sit)
        if note:
            out.lines.append("NOTE: " + note)
        try:
            from cfb_coach.game_score import score_call_note

            sn = score_call_note(sit)
            if sn:
                out.rationale = f"{out.rationale} | {sn}" if out.rationale else sn
        except Exception:  # noqa: BLE001
            pass
        self._log(out, sit)
        return out

    def _offense(self, sit: Any) -> SchemeCall:
        v, info = co.pick_offense(self.books, sit, recent_ids=self.o_ids, recent_families=self.o_fams,
                                  recent_plays=self.o_plays, rng=self.rng)
        self.o_ids.append(v.variant_id)
        self.o_fams.append("pass" if v.play_family == "pass" else "run")
        self.o_plays.append((v.formation, v.base_play))
        adj = v.adjustment_lines()
        call = SchemeCall(
            side="offense", formation=v.formation, play=v.base_play,
            adj_or_macro=v.variant_name or "", read_or_user="guide tips" if v.guide_tips else "none in guide",
            rationale=" · ".join(info.get("why") or []) or "situational pick from the custom book",
            lines=offense_lines(v, info, sit), call_id=v.variant_id,
        )
        call.scheme_variant = {"status": "CALL", "variant_id": v.variant_id,
                               "variant_name": v.variant_name or v.base_play, "adjustment_lines": adj,
                               "book": "cfb27_civil_offense"}
        call.guide_reads = guide_reads_state(v)
        return call

    def _defense(self, sit: Any) -> SchemeCall:
        prof = opponent_profile(self.db, self.opponent_id, sit, since_snap_id=self.since_snap_id)
        c, info = co.pick_defense(self.books, sit, profile=prof, recent_ids=self.d_ids, rng=self.rng)
        self.d_ids.append(c.call_id)
        adj = co.defense_adjustment_lines(c, info.get("look"), self.books)
        play = "3 Double Cloud" if c.call_id == "h3_run_d" else c.play
        call = SchemeCall(
            side="defense", formation=c.formation, play=play,
            adj_or_macro=" / ".join(c.macros), read_or_user=c.user or "",
            rationale=" · ".join(info.get("why") or []) or "situational pick from 4-2-5 Zone Pressure",
            lines=defense_lines(c, adj, info), call_id=c.call_id,
        )
        label = "3 High Run D" if c.call_id == "h3_run_d" else (" / ".join(c.macros) or c.situation or c.play)
        call.scheme_variant = {"status": "CALL", "variant_id": c.call_id, "variant_name": label,
                               "adjustment_lines": adj, "book": "cfb27_civil_defense"}
        return call

    def _log(self, call: SchemeCall, sit: Any) -> None:
        if self.db is None:
            return
        try:
            self.db.conn.execute(
                "INSERT INTO cfb27_civil_calls (ts, game_type, opponent_id, dynasty, team, side, down, distance,"
                " yardline, quarter, score_us, score_them, call_id, formation, play, variant, why)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (datetime.now().isoformat(timespec="seconds"), self.game_type, self.opponent_id, self.dynasty,
                 self.team, call.side, getattr(sit, "down", None), getattr(sit, "distance", None),
                 getattr(sit, "yardline", None), (getattr(sit, "extras", None) or {}).get("quarter"),
                 getattr(sit, "score_us", None), getattr(sit, "score_them", None), call.call_id,
                 call.formation, call.play, (call.scheme_variant or {}).get("variant_name"), call.rationale),
            )
            self.db.conn.commit()
        except Exception:  # noqa: BLE001 — logging never blocks a live call
            pass
