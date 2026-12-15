"""Read-only monitor of off-situation claim-queue boosts in CPU lab games (telemetry/report only, no behaviour change).

The cpu-lab policy mixes queue_mix of its probability mass over the active queue arms in every non-high-leverage spot,
including for setups that belong to an ebook situation-claim experiment, whatever the situation. This report counts, per
lab game, how many SHOWN calls were claim arms while the boost was on, and whether the snap's situation was inside the
claimed situation. It reads cfb27_bayes_decisions (policy_json.queue_arms_in_play / queue_mix) and the claim items of the
stored queue (cfb27_lab_experiments, else cfb27_bayes_experiments). Arms are taken from the stored (latest) item spec, so
for older games this is an approximation, labelled in the output. It never writes to the DB and changes nothing in play.

  python -m cfb_coach.cfb_bayes.lab_monitor --db <copy of coach.db>
"""
from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from typing import Any

from cfb_coach.cfb_bayes import lab_tracking as lt

CLAIM = lt.CLAIM_TYPE


def _claims(con: sqlite3.Connection) -> list[dict[str, Any]]:
    for tbl, col in (("cfb27_lab_experiments", "spec_json"), ("cfb27_bayes_experiments", "spec_json")):
        try:
            rows = [json.loads(r[0]) for r in con.execute(f"SELECT {col} FROM {tbl}")]
        except sqlite3.Error:
            continue
        if rows:
            return [r for r in rows if r.get("type") == CLAIM and r.get("arms")]
    return []


def _games(path: str) -> dict[str, str]:
    from cfb_coach.cfb_bayes import data as dm
    ds = dm.load(path, reconcile="v1.1")
    return {s: g["game_id"] for g in ds.games for s in g["sessions"]}


def report(path: str, game_of: dict[str, str] | None = None) -> dict[str, Any]:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    claims = _claims(con)
    game_of = game_of if game_of is not None else _games(path)
    rows = con.execute("SELECT d.id, d.session_id, d.shown_variant_id, d.policy_json, d.snap_id, d.down, d.distance, d.yardline,"
                       " d.ts FROM cfb27_bayes_decisions d WHERE d.mode='cpu-lab' AND d.side='offense' AND d.error IS NULL"
                       " ORDER BY d.id").fetchall()
    games: dict[str, dict[str, Any]] = {}
    for did, sid, shown, pj, snap, dn, ds_, yl, ts in rows:
        g = game_of.get(sid, f"session:{sid}")
        G = games.setdefault(g, {"game": g, "first_ts": ts, "lab_decisions": 0, "boost_on": 0, "shown_in_boosted_arms": 0,
                                 "shown_claim_arm": 0, "claim_arm_in_claimed_situation": 0, "claim_arm_off_situation": 0,
                                 "by_claim": defaultdict(lambda: {"in": 0, "off": 0})})
        G["lab_decisions"] += 1
        try:
            p = json.loads(pj) if pj else {}
        except ValueError:
            p = {}
        arms = set(p.get("queue_arms_in_play") or [])
        if not (p.get("queue_mix") or 0):
            continue
        G["boost_on"] += 1
        if shown not in arms:
            continue
        G["shown_in_boosted_arms"] += 1
        hit = [c for c in claims if shown in {a["setup_id"] for a in c["arms"]}]
        if not hit:
            continue
        G["shown_claim_arm"] += 1
        ins = [c for c in hit if lt.in_situation(c.get("situation"), dn, ds_, yl)]
        G["claim_arm_in_claimed_situation" if ins else "claim_arm_off_situation"] += 1
        for c in hit:
            G["by_claim"][c["title"]]["in" if c in ins else "off"] += 1
    out = sorted(games.values(), key=lambda x: x["first_ts"])
    for G in out:
        G["by_claim"] = dict(G["by_claim"])
    tot = {k: sum(G[k] for G in out) for k in ("lab_decisions", "boost_on", "shown_in_boosted_arms", "shown_claim_arm",
                                                "claim_arm_in_claimed_situation", "claim_arm_off_situation")}
    return {"note": "read-only monitor; arms from the latest stored claim items (approximation for older games)",
            "claim_items": len(claims), "games": out, "total": tot}


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Read-only monitor of off-situation claim boosts per CPU lab game")
    ap.add_argument("--db", required=True)
    a = ap.parse_args(argv)
    print(json.dumps(report(a.db), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
