"""DefBayesSidecar: the defensive Bayesian engine running in SHADOW next to the live CFB 27 defensive caller.

Modes (--def-bayes-policy):
  shadow (default)  log what the D4 engine would call + every model's forecast for the live call; NEVER changes it
  off               sidecar not started (instant rollback; identical to the pre-Phase-1 coach)
There is deliberately no active mode: promoting a defensive policy needs a new protocol version, Defensive Gate 1 and
Aidan's explicit approval. after_call() returns nothing and never touches the call object; every exception disables
the sidecar for the rest of the session (logged) and can never stop or alter a live call.
"""
from __future__ import annotations

import time
from typing import Any

from cfb_coach.cfb_def_bayes import ENGINE_VERSION, PROTOCOL_ID
from cfb_coach.cfb_def_bayes import data as dm
from cfb_coach.cfb_def_bayes import models as mm
from cfb_coach.cfb_def_bayes import protocol as pr
from cfb_coach.cfb_def_bayes import telemetry as tm

MODES = ("shadow", "off")


def check_mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError("--def-bayes-policy must be one of shadow, off (no active defensive policy exists)")


def _sit_obs(sit: Any) -> dict[str, Any]:
    ex = getattr(sit, "extras", None) or {}
    su, st = getattr(sit, "score_us", None), getattr(sit, "score_them", None)
    return {"down": getattr(sit, "down", None) or 1, "distance": getattr(sit, "distance", None),
            "yardline": getattr(sit, "yardline", None), "quarter": ex.get("quarter"),
            "score_diff": (int(su) - int(st)) if (su is not None and st is not None) else None}


class DefBayesSidecar:
    def __init__(self, db: Any, *, opponent_id: str, game_type: str, mode: str = "shadow",
                 code_version: str | None = None, obs: list[dict[str, Any]] | None = None):
        check_mode(mode)
        if mode == "off":
            raise ValueError("def-bayes off: do not construct the sidecar")
        self.db, self.mode, self.opponent_id, self.game_type = db, mode, opponent_id, game_type
        self.code_version = code_version
        self.disabled, self.error = False, None
        self.last_decision: dict[str, Any] | None = None
        t = time.perf_counter()
        conn = getattr(db, "conn", None)
        if conn is not None:
            tm.ensure_schema(conn)
        if obs is None:
            path = getattr(db, "path", None)
            obs = dm.modelable(dm.load(str(path)).obs) if path is not None else []
        self.n = len(obs)
        self.d0 = mm.D0().fit(obs) if obs else None
        self.d1 = mm.D1().fit(obs) if obs else None
        self.d2 = mm.D2().fit(obs) if obs else None
        self.d3 = mm.D3().fit(obs) if obs else None
        self.d4 = mm.D4()
        if obs:
            self._fit_d4(obs)
        else:
            self.d4 = None
        self.d5 = mm.D5()
        self.fit_ms = round((time.perf_counter() - t) * 1000, 1)

    def _fit_d4(self, obs):
        X = [self.d4.x(o) for o in obs]
        r = mm.map_logit(X, [o["success"] for o in obs], self.d4._sd(*pr.FROZEN_SIGMAS))
        self.d4.sigmas, self.d4.res, self.d4.beta, self.d4.cov = pr.FROZEN_SIGMAS, r, r["beta"], r["cov"]
        self.d4.n, self.d4.n_call = len(obs), sum(1 for o in obs if o.get("call_id"))

    def banner(self) -> str:
        return (f"DEF BAYES ENGINE: SHADOW (logs what it would call; live defensive calls unchanged) · fit {self.n} "
                f"defensive snaps in {self.fit_ms} ms · {PROTOCOL_ID} · rollback: --def-bayes-policy off")

    @staticmethod
    def _sid(sit: Any) -> str | None:
        ex = getattr(sit, "extras", None)
        return ex.get("session_id") if isinstance(ex, dict) else None

    # ------------------------------------------------------------------ live hook (returns None; call untouched)
    def after_call(self, sit: Any, call: Any) -> None:
        if self.disabled or getattr(call, "side", None) != "defense":
            return None
        t = time.perf_counter()
        try:
            self._after_call(sit, call, t)
        except Exception as exc:  # noqa: BLE001
            self.disabled = True
            self.error = f"{exc.__class__.__name__}: {exc}"
            try:
                tm.log_decision(self.db.conn, {"mode": self.mode, "session_id": self._sid(sit), "error": self.error,
                                               "opponent_id": self.opponent_id, "game_type": self.game_type,
                                               "latency_ms": round((time.perf_counter() - t) * 1000, 2)})
            except Exception:  # noqa: BLE001
                pass
        return None

    def _after_call(self, sit: Any, call: Any, t: float) -> None:
        rd = getattr(call, "ravens_defense", None) or {}
        if rd.get("status") != "CALL":
            return
        conn = self.db.conn
        sid = self._sid(sit)
        tm.reconcile(conn, sid)
        live = (rd.get("candidate") or {}).get("call_id")
        legal = [x.get("candidate_id") for x in (rd.get("ranked") or []) if x.get("candidate_id")]
        d5map = {x.get("candidate_id"): x.get("predicted_offense_success") for x in (rd.get("ranked") or [])}
        o = _sit_obs(sit)
        table = []
        if self.d4 is not None:
            for c in legal:
                p, s, lo, hi = self.d4.predict_dist(o, c)
                table.append({"call_id": c, "p": round(p, 4), "lo": round(lo, 4), "hi": round(hi, 4)})
        table.sort(key=lambda r: r["p"])
        shadow = table[0] if table else None
        lp = next((r for r in table if r["call_id"] == live), None)
        ex = getattr(sit, "extras", None) or {}
        look = rd.get("look")
        did = tm.log_decision(conn, {
            "session_id": sid, "opponent_id": self.opponent_id, "game_type": self.game_type, "mode": self.mode,
            "engine_version": ENGINE_VERSION, "protocol_id": PROTOCOL_ID, "code_version": self.code_version,
            "down": getattr(sit, "down", None), "distance": getattr(sit, "distance", None),
            "yardline": getattr(sit, "yardline", None), "quarter": ex.get("quarter"),
            "score_us": getattr(sit, "score_us", None), "score_them": getattr(sit, "score_them", None),
            "opp_formation": look, "opp_formation_source": "sit_line_look" if look else None,
            "live_call_id": live, "live_in_band_json": (rd.get("mixed") or {}).get("in_band"),
            "shadow_call_id": shadow["call_id"] if shadow else None,
            "shadow_p_success": shadow["p"] if shadow else None,
            "live_p_d0": self.d0.predict(o) if self.d0 else None, "live_p_d1": self.d1.predict(o) if self.d1 else None,
            "live_p_d2": self.d2.predict(o) if self.d2 else None,
            "live_p_d3": self.d3.predict({**o, "call_id": live}) if (self.d3 and live) else None,
            "live_p_d4": lp["p"] if lp else None, "live_p_d4_lo": lp["lo"] if lp else None,
            "live_p_d4_hi": lp["hi"] if lp else None, "live_p_d5": d5map.get(live),
            "candidates_json": table, "fit_n": self.n, "fit_n_call": getattr(self.d4, "n_call", 0) if self.d4 else 0,
            "sigmas_json": list(pr.FROZEN_SIGMAS), "latency_ms": round((time.perf_counter() - t) * 1000, 2)})
        self.last_decision = {"id": did, "session_id": sid, "live": live}

    def mark_execution(self, *, session_id: str | None, shown_call_id: str | None, executed_status: str,
                       verify_touched: bool, standing_attested: bool, executed_formation: str | None = None,
                       executed_play: str | None = None, executed_setup_id: str | None = None,
                       **_: Any) -> dict[str, Any] | None:
        """How the just-logged defensive snap was executed (explicit confirm / override / standing attestation)."""
        if self.disabled or self.db is None:
            return None
        try:
            d = self.last_decision
            if d is None or d.get("session_id") != session_id or d.get("live") != shown_call_id:
                return None
            st = str(executed_status or "unknown").strip().lower()
            _, book = dm.book_index()
            exc = None
            if standing_attested:
                source, exc = "standing_attestation", shown_call_id
            elif verify_touched and st in ("used_different", "different", "override"):
                source = "per_snap_override"
                if executed_setup_id in book:
                    exc = executed_setup_id
                else:
                    hits = dm.match_book(book, executed_formation, executed_play, None)
                    exc = hits[0] if len(hits) == 1 else None
            elif verify_touched and st in ("used_recommended", "identified", "confirmed"):
                source, exc = "per_snap_confirm", shown_call_id
            else:
                source = "none"
            tm.mark_execution(self.db.conn, d["id"], source=source, executed_call_id=exc,
                              executed_formation=executed_formation, executed_play=executed_play,
                              live_call_id=shown_call_id)
            self.last_decision = None
            try:
                tm.link_displayed(self.db.conn, d["id"], session_id)     # v1.1.1 direct displayed-decision link
            except Exception:  # noqa: BLE001 — the fallback linker still applies
                pass
            tm.reconcile(self.db.conn, session_id)
            row = self.db.conn.execute(f"SELECT execution_source, executed_call_id, override_flag, snap_id, yards, success "
                                       f"FROM {tm.TABLE} WHERE id=?", (d["id"],)).fetchone()
            return dict(zip(("execution_source", "executed_call_id", "override_flag", "snap_id", "yards", "success"),
                            tuple(row))) if row else None
        except Exception as exc:  # noqa: BLE001
            self.error = f"mark_execution {exc.__class__.__name__}: {exc}"
            return None
