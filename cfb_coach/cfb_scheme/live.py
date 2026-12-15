"""Live CFB 27 civil dynasty session: opponent ids, logging, and the Madden make_call path (t526u)."""
from __future__ import annotations

import json
import random
import re
from datetime import datetime
from typing import Any

from cfb_coach.cfb_scheme import book as bk

CPU_OPPONENT = "cpu"
OPP_PREFIX = "cfb27civ_"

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
            why TEXT,
            session_id TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_cfb27_civil_calls_opp ON cfb27_civil_calls(game_type, opponent_id);
        """
    )
    have = {r[1] for r in db.conn.execute("PRAGMA table_info(cfb27_civil_calls)").fetchall()}
    for col in ("session_id", "trace_json"):   # tables created before the Madden-path rewrite (t526u)
        if col not in have:
            db.conn.execute(f"ALTER TABLE cfb27_civil_calls ADD COLUMN {col} TEXT")
    db.conn.commit()


class CivilSchemeSession:
    """One live CFB 27 civil game on the Madden coordinator path (Aidan t526u).

    Every call is ``cfb_coach.madden.playcaller.make_call(..., civil_book="cfb27")``: the Madden civil_scheme_only
    offense coordinator and the Madden --ravens-defense coordinator, with the CFB custom offense book and the
    4-2-5 Zone Pressure defense book as the books. Game state (recent calls, beliefs, variety) is read from this
    session's snaps exactly like Madden; nothing is kept in memory here except the CPU/defense switches.
    """

    def __init__(self, db: Any, opponent_id: str, *, dynasty: str = "civil", team: str | None = None,
                 cpu_defense: bool = False, defense_on: bool = True, rng: random.Random | None = None,
                 bayes: Any = None, def_bayes: Any = None, defense_scheme: str | None = None):
        bk.load()   # fail closed on a broken book before the first snap
        self.db = db
        self.opponent_id = opponent_id
        self.dynasty = dynasty
        self.team = team
        self.game_type = "cpu" if opponent_id == CPU_OPPONENT else "human"
        self.cpu_defense = bool(cpu_defense) and self.game_type == "cpu"
        self.defense_on = defense_on and (self.game_type == "human" or cpu_defense)
        self.rng = rng
        self.bayes = bayes      # cfb_coach.cfb_bayes.shadow.BayesSidecar or None (Phase 2; shadow unless opted in)
        # Defensive Phase 1: cfb_coach.cfb_def_bayes.shadow.DefBayesSidecar or None. SHADOW ONLY — its hook returns
        # nothing and is never allowed to replace or edit the live defensive call.
        self.def_bayes = def_bayes
        # Opt-in rules-only Phase 2 defense (CFB27-DEF2-NWT). None (the default) = the 4-2-5 scheme below, unchanged.
        self.p2: Any = None
        if defense_scheme == "p2-nwt":
            from cfb_coach.cfb_def2_nwt.coordinator import P2Coordinator
            self.p2 = P2Coordinator(db, game_type=self.game_type, opponent_id=opponent_id, dynasty=dynasty, team=team, rng=rng)
        elif defense_scheme:
            raise ValueError(f"unknown defense scheme {defense_scheme!r}")
        if db is not None:
            _ensure_tables(db)

    # make_call(sit, **kwargs) signature used by the CLI loop and LivePlayController
    def __call__(self, sit: Any, **kwargs: Any) -> Any:
        return self.call(sit, **kwargs)

    def call(self, sit: Any, **kwargs: Any) -> Any:
        from cfb_coach.madden.playcaller import make_call

        note = ""
        if getattr(sit, "side", "offense") == "defense" and not self.defense_on:
            sit.side = "offense"
            note = "defense calls are off this session (--no-civil-defense) — switched to O | "
        kwargs.pop("civil_book", None)
        if self.p2 is not None and getattr(sit, "side", "offense") == "defense":
            return self.p2.call(sit)      # logs to cfb27_def2_nwt_snaps only; no 4-2-5 table, sidecar or ravens path is touched
        if isinstance(getattr(sit, "extras", None), dict):
            # t550u: lead lean (prevent / protect) only in Q4 or the two-minute drill on CFB games.
            sit.extras["lead_lean_late_only"] = True
        kwargs.setdefault("cpu_defense", self.cpu_defense)
        kwargs.setdefault("live_macros", False)
        kwargs.setdefault("active_macros", {"offense": [], "defense": []})
        call = make_call(sit, self.opponent_id, self.db, rng=self.rng, civil_book="cfb27", **kwargs)
        if note:
            call.rationale = note + call.rationale
        if self.bayes is not None:
            try:
                call = self.bayes.after_call(sit, call)
            except Exception:  # noqa: BLE001 — the sidecar never blocks a live call
                self.bayes = None
        if self.def_bayes is not None and getattr(call, "side", None) == "defense":
            try:
                self.def_bayes.after_call(sit, call)      # return value ignored: shadow logging only
            except Exception:  # noqa: BLE001 — the defensive sidecar never blocks a live call
                self.def_bayes = None
        self._log(call, sit)
        return call

    # ---------------------------------------------------------------- Phase 3 execution evidence (live page hooks)
    def record_execution(self, **kw: Any) -> dict[str, Any] | None:
        """Per-snap execution evidence + optional pre-snap shell -> the Bayes sidecar (no-op with --bayes-policy off)."""
        if self.bayes is None:
            return None
        return self.bayes.mark_execution(**kw)

    def record_defense_execution(self, **kw: Any) -> dict[str, Any] | None:
        """Defensive Phase 1: per-snap defensive execution evidence -> the defensive shadow sidecar (no-op when off)."""
        if self.p2 is not None and kw.get("shown_call_id") is None:
            return self.p2.record_execution(**kw)   # Phase 2 calls carry no 4-2-5 call id
        if self.def_bayes is None:
            return None
        return self.def_bayes.mark_execution(**kw)

    @staticmethod
    def resolve_setup(setup_id: str) -> tuple[str, str] | None:
        if str(setup_id).startswith("p2d."):
            from cfb_coach.cfb_def2_nwt.coordinator import P2Coordinator
            return P2Coordinator.resolve_setup(setup_id)
        from cfb_coach.cfb_bayes import kb as kbm
        s = kbm.load().get(setup_id)
        if s is not None:
            return (s.formation, s.base_play)
        d = {c.call_id: c for c in bk.load().defense}.get(setup_id)   # a 4-2-5 call id from the defensive picker
        if d is not None:
            return (d.formation, "3 Double Cloud" if d.call_id == "h3_run_d" else d.play)
        return None

    @staticmethod
    def defense_override_options(call: Any) -> list[dict[str, str]]:
        """'Ran different' picker on DEFENSE: the 17 approved 4-2-5 calls (shown call first). Macro name only, as on
        the live card; nothing else about the call or its adjustments changes."""
        if getattr(call, "p2_nwt", None):
            from cfb_coach.cfb_def2_nwt.coordinator import P2Coordinator
            return P2Coordinator.override_options(call)
        rd = getattr(call, "ravens_defense", None) or {}
        shown = (rd.get("candidate") or {}).get("call_id")
        calls = list(bk.load().defense)
        calls.sort(key=lambda c: c.call_id != shown)
        out = []
        for c in calls:
            play = "3 Double Cloud" if c.call_id == "h3_run_d" else c.play
            mac = " / ".join(c.macros)
            out.append({"id": c.call_id, "label": f"{c.formation} — {play}" + (f" · {mac}" if mac else ""),
                        "formation": c.formation, "play": play})
        return out

    @staticmethod
    def override_options(call: Any) -> list[dict[str, str]]:
        """'Ran different' quick picker: the shown call's legal candidate setups, shown one first. Book names only."""
        from cfb_coach.cfb_bayes import kb as kbm
        if getattr(call, "side", None) == "defense":
            return CivilSchemeSession.defense_override_options(call)
        if getattr(call, "side", None) != "offense":
            return []
        sv = getattr(call, "scheme_variant", None) or {}
        kb = kbm.load()
        shown = sv.get("variant_id")
        ids = [shown] + [c for c in (sv.get("candidates") or []) if c != shown]
        out = []
        for sid in ids:
            s = kb.get(sid) if sid else None
            if s is not None:
                out.append({"id": sid, "label": f"{s.formation} — {s.base_play} · setup {s.setup_no}",
                            "formation": s.formation, "play": s.base_play})
        return out

    def _log(self, call: Any, sit: Any) -> None:
        if self.db is None:
            return
        try:
            sv = getattr(call, "scheme_variant", None) or {}
            rd = getattr(call, "ravens_defense", None) or {}
            if call.side == "defense":
                cand = rd.get("candidate") or {}
                call_id, variant = cand.get("call_id") or "", (rd.get("candidate_raw") or {}).get("situation_tab")
                trace = {k: rd.get(k) for k in ("status", "belief", "mixed", "look", "adjustment_lines",
                                                "macro_display", "ranked", "legal_candidates")}
            else:
                call_id, variant = sv.get("variant_id") or "", sv.get("variant_name")
                trace = {k: sv.get(k) for k in ("status", "explanation", "mix", "belief", "ranking", "warnings",
                                                "candidates", "parts")}
            extras = getattr(sit, "extras", None) or {}
            self.db.conn.execute(
                "INSERT INTO cfb27_civil_calls (ts, game_type, opponent_id, dynasty, team, side, down, distance,"
                " yardline, quarter, score_us, score_them, call_id, formation, play, variant, why, session_id,"
                " trace_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (datetime.now().isoformat(timespec="seconds"), self.game_type, self.opponent_id, self.dynasty,
                 self.team, call.side, getattr(sit, "down", None), getattr(sit, "distance", None),
                 getattr(sit, "yardline", None), extras.get("quarter"),
                 getattr(sit, "score_us", None), getattr(sit, "score_them", None), call_id,
                 call.formation, call.play, variant, call.rationale, extras.get("session_id"),
                 json.dumps(trace, default=str)),
            )
            self.db.conn.commit()
        except Exception:  # noqa: BLE001 — logging never blocks a live call
            pass
