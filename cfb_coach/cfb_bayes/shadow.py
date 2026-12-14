"""BayesSidecar: the Bayesian engine running next to the live CFB 27 civil coach.

Modes (`--bayes-policy`):
  shadow         (default) compute + log what the Bayes policy would call; the live call is NEVER changed
  off            sidecar not started (instant rollback; identical to the pre-Phase-2 coach)
  cpu-lab        CPU games only: the shown offensive call comes from CpuLabPolicy (top-two Thompson + queue)
  human-compete  human games only: the shown offensive call comes from HumanCompetePolicy
Active modes only replace an offensive CALL with another setup from the live coach's own legal candidate set,
re-validated by the existing `madden_offense.revalidate_call`; any error keeps the live call. Every exception
disables the sidecar for the rest of the session and is logged — it can never stop a live call.

Phase 3: `mark_execution` is called by the live page the moment a result is logged. It records HOW the executed
play was established (explicit confirm, explicit override + the exact setup when known, standing attestation, or
nothing) plus the OPTIONAL pre-snap shell, links the snap immediately (so the last snap of a game is never left
unlinked), updates the posterior and — in cpu-lab — advances the experiment queue and its stopping rules.
"""
from __future__ import annotations

import random
import time
from typing import Any

from cfb_coach.cfb_bayes import ENGINE_VERSION
from cfb_coach.cfb_bayes import context as cx
from cfb_coach.cfb_bayes import data as dm
from cfb_coach.cfb_bayes import experiments as ex
from cfb_coach.cfb_bayes import lab_tracking as lt
from cfb_coach.cfb_bayes import telemetry as tm
from cfb_coach.cfb_bayes.engine import HierarchicalBayesEngine
from cfb_coach.cfb_bayes.policy import CpuLabPolicy, HumanCompetePolicy

MODES = ("shadow", "off", "cpu-lab", "human-compete")
ACTIVE = ("cpu-lab", "human-compete")
LABELS = {"cpu-lab": "BAYES CPU LAB", "human-compete": "BAYES HUMAN COMPETE"}


def check_mode(mode: str, game_type: str) -> None:
    if mode not in MODES:
        raise ValueError(f"--bayes-policy must be one of {', '.join(MODES)}")
    if mode == "cpu-lab" and game_type != "cpu":
        raise ValueError("--bayes-policy cpu-lab is for CPU games only (CPU = laboratory)")
    if mode == "human-compete" and game_type != "human":
        raise ValueError("--bayes-policy human-compete is for human-opponent games only")


class BayesSidecar:
    def __init__(self, db: Any, *, opponent_id: str, game_type: str, mode: str = "shadow", team: str | None = None,
                 season: str | None = None, cpu_difficulty: str | None = None, roster_context: str | None = None,
                 game_version: str = "CFB 27", code_version: str | None = None, attestation: bool = True,
                 engine: HierarchicalBayesEngine | None = None, rng: random.Random | None = None,
                 lab_tracking: str = lt.DEFAULT_TRACKING):
        check_mode(mode, game_type)
        if lab_tracking not in lt.TRACKING_VERSIONS:
            raise ValueError(f"lab_tracking must be one of {lt.TRACKING_VERSIONS}")
        self.lab_tracking = lab_tracking
        self._hist_obs: list[dict[str, Any]] = []
        self._game_of: dict[str, str] = {}
        self.queue_error: str | None = None
        self.db, self.mode, self.opponent_id, self.game_type = db, mode, opponent_id, game_type
        self.meta = {"team": team, "season": season, "cpu_difficulty": cpu_difficulty, "roster_context": roster_context,
                     "game_version": game_version, "code_version": code_version, "engine_version": ENGINE_VERSION}
        self.attestation = attestation
        self.rng = rng or random.Random()
        self.disabled = False
        self.error: str | None = None
        self.history: list[dict[str, Any]] = []        # this session's labelled snaps (for adaptation + repetition)
        self.policy = CpuLabPolicy() if game_type == "cpu" else HumanCompetePolicy()
        self.queue: dict[str, Any] | None = None
        self.last_decision: dict[str, Any] | None = None   # the decision the next logged result belongs to
        self.session_obs: list[dict[str, Any]] = []         # labelled snaps this session (queue progress)
        t = time.perf_counter()
        conn = getattr(db, "conn", None)
        if conn is not None:
            tm.ensure_schema(conn)
        if engine is None:
            engine = HierarchicalBayesEngine()
            path = getattr(db, "path", None)
            if path is not None:
                ds = dm.load(str(path))
                engine.fit(dm.modelable(ds.obs))
        self.engine = engine
        if game_type == "cpu" and conn is not None:
            self.queue = tm.load_queue(conn)
            if mode == "cpu-lab":
                self.queue = self._fresh_queue(conn, self.queue)
        self.fit_ms = round((time.perf_counter() - t) * 1000, 1)

    def _fresh_queue(self, conn: Any, old: dict[str, Any] | None) -> dict[str, Any] | None:
        """Rebuild the queue from the evidence in this DB at session start; experiments that already met a stopping
        rule stay stopped (matched by title). Saved to the additive experiments table."""
        try:
            path = getattr(self.db, "path", None)
            obs = dm.modelable(dm.load(str(path)).obs) if path is not None else []
            q = ex.build_queue(self.engine, obs)
            if self.lab_tracking == "v2":
                return self._fresh_queue_v2(conn, q, obs)
            done = {it.get("title"): it for it in (old or {}).get("items", []) if it.get("status") == "done"}
            for it in q["items"]:
                prev = done.get(it.get("title"))
                if prev is not None:
                    it["status"], it["stop_reason"] = "done", prev.get("stop_reason")
            conn.execute("DELETE FROM cfb27_bayes_experiments")
            tm.save_queue(conn, q)
            return q
        except Exception as exc:  # noqa: BLE001 — a queue failure leaves cpu-lab on plain top-two Thompson
            self.queue_error = f"{exc.__class__.__name__}: {exc}"
            return old

    def _fresh_queue_v2(self, conn: Any, q: dict[str, Any], obs: list[dict[str, Any]]) -> dict[str, Any]:
        """Policy cpu-lab v2: stable keys, persisted stops, cumulative counts (lab_tracking.py). The rebuilt items
        themselves are exactly build_queue's; only their ids, persisted status and progress counting differ."""
        path = getattr(self.db, "path", None)
        self._hist_obs = obs
        try:
            ds11 = dm.load(str(path), reconcile="v1.1") if path is not None else None
            self._game_of = {s: g["game_id"] for g in (ds11.games if ds11 else []) for s in g["sessions"]}
        except Exception:  # noqa: BLE001 — game counts fall back to one game per session
            self._game_of = {}
        lt.register(conn, q, None)
        lt.advance(conn, q, self.engine, self._hist_obs, None, self._game_of)
        conn.execute("DELETE FROM cfb27_bayes_experiments")   # legacy snapshot table: current queue, stable ids
        tm.save_queue(conn, q)
        return q

    def banner(self) -> str:
        if self.mode == "shadow":
            return (f"BAYES ENGINE: SHADOW (logs what it would call; live calls unchanged) · fit {self.engine.n} snaps "
                    f"in {self.fit_ms} ms · rollback: --bayes-policy off")
        lab = ""
        if self.mode == "cpu-lab":
            if self.lab_tracking == "v2":
                sm = lt.summary(self.queue)
                lab = (f" · policy {lt.LAB_POLICY_VERSION} ({lt.LAB_PROTOCOL_ID}): {sm['active']} experiments active, "
                       f"{sm['stopped']} stopped, cumulative tracking")
            else:
                lab = " · policy cpu-lab v1 (legacy per-session tracking)"
        return (f"BAYES ENGINE: {LABELS[self.mode]} — EXPERIMENTAL, ACTIVE (shown offensive calls come from the Bayes "
                f"policy; legal set + checks unchanged){lab} · rollback: --bayes-policy shadow or off")

    # ------------------------------------------------------------------ live hook
    def after_call(self, sit: Any, call: Any) -> Any:
        if self.disabled or getattr(call, "side", None) != "offense":
            return call
        t = time.perf_counter()
        try:
            return self._after_call(sit, call, t)
        except Exception as exc:  # noqa: BLE001 — never block or alter a live call on a sidecar failure
            self.disabled = True
            self.error = f"{exc.__class__.__name__}: {exc}"
            try:
                tm.log_decision(self.db.conn, {"mode": self.mode, "side": "offense", "session_id": self._sid(sit),
                                               "opponent_id": self.opponent_id, "game_type": self.game_type,
                                               "error": self.error, "latency_ms": self._ms(t)})
            except Exception:  # noqa: BLE001
                pass
            return call

    @staticmethod
    def _sid(sit: Any) -> str | None:
        ex_ = getattr(sit, "extras", None)
        return ex_.get("session_id") if isinstance(ex_, dict) else None

    @staticmethod
    def _ms(t: float) -> float:
        return round((time.perf_counter() - t) * 1000, 2)

    def _after_call(self, sit: Any, call: Any, t: float) -> Any:
        sv = getattr(call, "scheme_variant", None) or {}
        if sv.get("status") != "CALL" or not sv.get("candidates"):
            return call
        conn = self.db.conn
        sid = self._sid(sit)
        self._absorb(sid)
        extras = sit.extras if isinstance(getattr(sit, "extras", None), dict) else {}
        shell = cx.shell_from_coverage(sit.coverage_hint) if getattr(sit, "coverage_source", "none") == "live" else None
        ctx = cx.Ctx(sit.down, sit.distance, sit.yardline, env=self.game_type, quarter=extras.get("quarter"),
                     score_us=getattr(sit, "score_us", None), score_them=getattr(sit, "score_them", None),
                     opponent_id=self.opponent_id, shell=shell)
        cands = [c for c in sv["candidates"] if c in self.engine.kb.setups]
        hist = [h for h in self.history if h.get("setup_id")]
        if isinstance(self.policy, CpuLabPolicy):
            dec = self.policy.decide(self.engine, cands, ctx, hist, rng=self.rng, queue_arms=ex.active_arms(self.queue))
        else:
            dec = self.policy.decide(self.engine, cands, ctx, hist, rng=self.rng)
        live_vid = sv.get("variant_id")
        live_p = tm.live_propensity(sv)
        shown, active = call, False
        if self.mode in ACTIVE:
            if dec.chosen == live_vid:
                active = True
            else:
                new = self._build(dec, sit, call)
                if new is not None:
                    shown, active = new, True
        shown_vid = (getattr(shown, "scheme_variant", None) or {}).get("variant_id")
        did = tm.log_decision(conn, {
            "session_id": sid, "opponent_id": self.opponent_id, "game_type": self.game_type, "side": "offense",
            "mode": self.mode, "active": int(active), **{k: v for k, v in self.meta.items()},
            "down": sit.down, "distance": sit.distance, "yardline": sit.yardline, "quarter": extras.get("quarter"),
            "score_us": getattr(sit, "score_us", None), "score_them": getattr(sit, "score_them", None),
            "game_clock": extras.get("game_clock") or extras.get("clock"), "drive_id": extras.get("drive_id"),
            "shell_observed": shell, "live_variant_id": live_vid, "live_propensity": live_p,
            "bayes_variant_id": dec.chosen, "bayes_propensity": dec.prob(dec.chosen),
            "bayes_prob_of_live": dec.prob(live_vid), "shown_variant_id": shown_vid,
            "shown_propensity": dec.prob(shown_vid) if active else live_p,
            "candidates_json": [[r["setup_id"], r.get("prob", 0.0), r["utility"], r["sd_utility"], r["p_success"]]
                                for r in list(dec.table) + list(dec.rest)],
            "policy_json": {"policy": dec.mode, **dec.meta, "candidate_set_size": len(cands),
                            **({"lab_tracking": self.lab_tracking,
                                "lab_policy_version": lt.LAB_POLICY_VERSION if self.lab_tracking == "v2" else "cpu-lab v1"}
                               if self.mode == "cpu-lab" else {})},
            "latency_ms": self._ms(t)})
        self.last_decision = {"id": did, "session_id": sid, "shown": shown_vid}
        return shown

    def _absorb(self, sid: str | None) -> int:
        """Link logged snaps to decisions, update the posterior incrementally, advance the CPU experiment queue."""
        new = tm.reconcile(self.db.conn, sid, attestation=self.attestation)
        for o in new:
            p = self.engine.predict(o["setup_id"], cx.Ctx(o["down"], o["distance"], o["yardline"], env=o["env"])).p_success \
                if o.get("setup_id") and o.get("down") and o.get("distance") is not None and o.get("yardline") is not None else None
            self.engine.update(o)           # incremental posterior update
            self.history.append({**o, "p_pred": p})
            self.session_obs.append(o)
        if new and self.queue and self.mode == "cpu-lab":
            if self.lab_tracking == "v2":
                lt.advance(self.db.conn, self.queue, self.engine, self._hist_obs, sid, self._game_of)
            else:
                ex.progress(self.queue, self.engine, self.session_obs)
            tm.save_queue(self.db.conn, self.queue)
        return len(new)

    def mark_execution(self, *, session_id: str | None, shown_variant_id: str | None, executed_status: str,
                       verify_touched: bool, standing_attested: bool, executed_formation: str | None = None,
                       executed_play: str | None = None, executed_setup_id: str | None = None,
                       presnap_shell: str | None = None) -> dict[str, Any] | None:
        """Record how the just-logged snap was executed. Never raises into the live page."""
        if self.disabled or self.db is None:
            return None
        try:
            d = self.last_decision
            if d is None or d.get("session_id") != session_id or d.get("shown") != shown_variant_id:
                return None                 # the result is not for a call this sidecar logged (e.g. defense)
            st = str(executed_status or "unknown").strip().lower()
            exv = None
            if standing_attested:
                source = "standing_attestation"
            elif verify_touched and st in ("used_different", "different", "override"):
                source = "per_snap_override"
                exv = tm.resolve_setup(executed_formation, executed_play, executed_setup_id)
                if exv is not None and not (executed_formation and executed_play):
                    s = self.engine.kb.get(exv)
                    executed_formation, executed_play = s.formation, s.base_play
            elif verify_touched and st in ("used_recommended", "identified", "confirmed"):
                source, exv = "per_snap_confirm", shown_variant_id
            else:
                source = "none"
            tm.mark_execution(self.db.conn, d["id"], source=source, executed_variant_id=exv,
                              executed_formation=executed_formation, executed_play=executed_play,
                              presnap_shell=presnap_shell)
            self.last_decision = None
            self._absorb(session_id)
            row = self.db.conn.execute("SELECT execution_status, executed_variant_id, override_flag, presnap_shell, "
                                       "snap_id FROM cfb27_bayes_decisions WHERE id = ?", (d["id"],)).fetchone()
            return dict(zip(("execution_status", "executed_variant_id", "override_flag", "presnap_shell", "snap_id"),
                            tuple(row))) if row else None
        except Exception as exc:  # noqa: BLE001
            self.error = f"mark_execution {exc.__class__.__name__}: {exc}"
            return None

    def _build(self, dec: Any, sit: Any, live_call: Any) -> Any:
        """The Bayes pick in the live call's exact display shape; None (keep the live call) on any doubt."""
        from cfb_coach.cfb_scheme import madden_offense as mo
        from cfb_coach.madden.scheme import beliefs as bl
        try:
            cat = mo.catalog()
            v = cat.get(dec.chosen)
            sv = live_call.scheme_variant
            if v is None or dec.chosen not in sv.get("candidates", []) or not v.allowed_at(sit.yardline):
                return None
            conn = getattr(self.db, "conn", None)
            belief = mo.belief_for(conn, sit, self.opponent_id) if conn is not None else bl.Belief({}, 0.0, {}, 0.0, 0.0, "none")
            scored = mo.score(cat, [v], down=sit.down, distance=sit.distance, yardline=sit.yardline, belief=belief)[0]
            new = mo.build_call(scored, [scored], belief)
            for k, val in vars(live_call).items():
                if k not in ("formation", "play", "adj_or_macro", "read_or_user", "rationale", "adjustment",
                             "scheme_variant", "guide_reads", "call_label"):
                    setattr(new, k, val)
            pr = self.engine.predict(dec.chosen, cx.Ctx(sit.down, sit.distance, sit.yardline, env=self.game_type))
            lo, hi = pr.ci90
            why = (f"{LABELS[self.mode]} — P(success) {pr.p_success:.0%} (90% {lo:.0%}-{hi:.0%}, n={pr.n_setup}); "
                   f"policy prob {dec.prob(dec.chosen):.0%}; live coach had {sv.get('variant_name')}")
            new.scheme_variant["candidates"] = list(sv.get("candidates") or [])
            new.scheme_variant["yardline"] = sit.yardline
            new.scheme_variant["mix"] = {"rule": f"bayes {self.mode}", "bayes": {"prob": dec.prob(dec.chosen), **dec.meta},
                                        "live_variant_id": sv.get("variant_id")}
            new.scheme_variant["explanation"] = why
            new.rationale = f"{why} | live: {live_call.rationale}"
            mo.revalidate_call(new, sit.yardline)        # the existing legality check, unchanged
            new.call_label = "EXPERIMENTAL"
            return new
        except Exception:  # noqa: BLE001 — any doubt keeps the live call
            return None
