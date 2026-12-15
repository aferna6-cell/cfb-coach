"""CFB27-DEF2-NWT coordinator: situation -> catalog setup -> offense-style card on a MaddenCall the live page already understands."""
from __future__ import annotations

import random
from typing import Any

from cfb_coach.cfb_def2_nwt import LABEL, LABEL_SHORT, RULES_VERSION, SCHEME_ID, card as cardm, catalog, rules, telemetry
from cfb_coach.madden.playcaller import MaddenCall

ID_PREFIX = "p2d."          # override / resolve ids: "p2d." + setup_id (cannot collide with 4-2-5 ids or offense ids)


class P2Call(MaddenCall):
    """A defensive call from CFB27-DEF2-NWT. Carries `p2_nwt` (card, rule, label); has no `ravens_defense`,
    so none of the 4-2-5 attestation / shadow paths see it."""

    def headline(self) -> str:
        return self.p2_nwt["card"]["title"]  # type: ignore[attr-defined]

    def format(self) -> str:
        p = self.p2_nwt  # type: ignore[attr-defined]
        rows = [p["card"]["title"] + " · DEF2-NWT v" + p["catalog_version"]] + ["  " + ln for ln in p["card"]["lines"]]   # first line lands in snaps.our_call
        rows.append("  why: " + p["reason"])
        rows.append("  LABEL: " + LABEL)
        return "\n".join(rows)


class P2Coordinator:
    def __init__(self, db: Any, *, game_type: str, opponent_id: str, dynasty: str = "civil", team: str | None = None,
                 rng: random.Random | None = None):
        self.db, self.game_type, self.opponent_id, self.dynasty, self.team = db, game_type, opponent_id, dynasty, team
        self.state = rules.State()
        self.cat = catalog.load()                  # fails closed on a broken catalog before the first snap
        self.setups = catalog.setups()
        if db is not None:
            telemetry.ensure_table(db)

    def call(self, sit: Any) -> P2Call:
        sit.side = "defense"
        ctx = rules.build_ctx(sit)
        obs = rules.parse_observations(getattr(sit, "raw", ""))
        pk = rules.pick_setup(ctx, obs, self.state, self.setups)
        setup = self.setups[pk.setup_id]
        c = cardm.render(setup, obs, pk.play)
        rules.commit(self.state, pk)
        why = "%s (%s)" % (pk.reason, pk.rule_id)
        data = {"setup_id": pk.setup_id, "rule_id": pk.rule_id, "reason": why, "label": LABEL, "label_short": LABEL_SHORT,
                "observations": sorted(obs), "candidates": pk.candidates, "catalog_version": self.cat["catalog_version"], "rules_version": RULES_VERSION,
                "card": {"title": c.title, "macro": c.macro, "user": c.user, "lines": c.lines},
                "block": cardm.block_text(c, why)}
        call = P2Call("defense", c.formation, c.play, c.macro or "", c.user or "", rationale=why, macro=None)
        call.p2_nwt = data
        call.call_label = "HEURISTIC"
        extras = getattr(sit, "extras", None) or {}
        telemetry.log_call(self.db, {
            "scheme_id": SCHEME_ID, "catalog_version": self.cat["catalog_version"], "rules_version": RULES_VERSION, "label": LABEL,
            "session_id": extras.get("session_id"), "game_type": self.game_type, "opponent_id": self.opponent_id,
            "dynasty": self.dynasty, "team": self.team, "snap_no": self.state.snaps,
            "down": ctx.down, "distance": ctx.distance, "yardline": ctx.yd, "quarter": ctx.quarter,
            "score_us": getattr(sit, "score_us", None), "score_them": getattr(sit, "score_them", None),
            "situation_raw": getattr(sit, "raw", None), "obs_json": sorted(obs), "rule_id": pk.rule_id, "rule_reason": pk.reason,
            "candidates_json": pk.candidates, "setup_id": pk.setup_id, "formation": c.formation, "play": c.play,
            "macro": c.macro, "card_json": data["card"]})
        return call

    def record_execution(self, **kw: Any) -> dict[str, Any] | None:
        sid = kw.pop("session_id", None)
        kw.pop("shown_call_id", None)
        return telemetry.mark_execution(self.db, sid, **kw)

    # ---- live-page helpers (the "ran different" picker and setup-id resolution) --------------------------------------------
    @staticmethod
    def override_options(call: Any) -> list[dict[str, str]]:
        p = getattr(call, "p2_nwt", None) or {}
        shown = p.get("setup_id")
        out = []
        for s in sorted(catalog.load()["setups"], key=lambda s: s["setup_id"] != shown):
            play = str(s["play"])
            out.append({"id": ID_PREFIX + s["setup_id"], "label": "%s — %s" % (s["formation"], play),
                        "formation": s["formation"], "play": play})
        return out

    @staticmethod
    def resolve_setup(setup_id: str) -> tuple[str, str] | None:
        if not str(setup_id).startswith(ID_PREFIX):
            return None
        s = catalog.setups().get(str(setup_id)[len(ID_PREFIX):])
        return (s["formation"], str(s["play"]).split(" / ")[0]) if s else None
