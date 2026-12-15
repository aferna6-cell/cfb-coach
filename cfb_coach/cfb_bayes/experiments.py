"""CPU experiment queue: what to test next in CPU games, why, and when to stop.

Each item names its arms (ebook setups), the situation filter it applies to, the expected information gain of the
planned snaps (Gaussian entropy reduction of the arms' success posteriors), its decision relevance (chance an arm
beats the incumbent), and stopping rules. Plays that are already well established are listed as
`established` and get no extra lab snaps. Nothing here edits the book: an underperformer item asks for evidence,
it never retires a play.
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from datetime import datetime
from typing import Any, Iterable

from cfb_coach.cfb_bayes import context as cx
from cfb_coach.cfb_bayes.engine import HierarchicalBayesEngine

STOP = {"max_snaps_per_arm": 20, "p_best": 0.95, "ci90_width": 0.20}
REF_CTX = {"pass": cx.Ctx(1, 10, 35, env="cpu"), "rpo": cx.Ctx(1, 10, 35, env="cpu"), "run": cx.Ctx(1, 10, 35, env="cpu")}
CLAIM_TAGS = {
    "Short Yardage": {"down": [2, 3, 4], "distance_max": 3},
    "Medium Yardage": {"down": [2, 3], "distance_min": 4, "distance_max": 7},
    "Long Yardage": {"down": [2, 3], "distance_min": 8},
    "1st And 10": {"down": [1], "distance_min": 10, "distance_max": 10},
    "Redzone 10 20": {"yardline_min": 80, "yardline_max": 90},
    "Inside Own 10": {"yardline_max": 10},
}


def _phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def info_gain(sd: float, sigma2: float, m: int) -> float:
    v0 = sd * sd
    v1 = 1 / (1 / v0 + m / sigma2)
    return 0.5 * math.log(v0 / v1)


def _arm(engine: HierarchicalBayesEngine, sid: str, ctx: cx.Ctx | None = None) -> dict[str, Any]:
    s = engine.kb.get(sid)
    p = engine.predict(sid, ctx or REF_CTX[s.family])
    return {"setup_id": sid, "formation": s.formation, "base_play": s.base_play, "setup_no": s.setup_no,
            "n": p.n_setup, "n_cpu": p.n_setup_env, "p_success": round(p.p_success, 3), "sd": round(p.sd_success, 3),
            "ci90": [round(x, 3) for x in p.ci90], "utility": round(p.utility, 3), "_p": p}


def p_best(arms: list[dict[str, Any]], draws: int = 4000, seed: int = 7) -> dict[str, float]:
    rng = random.Random(seed)
    w = defaultdict(int)
    for _ in range(draws):
        b = max(arms, key=lambda a: rng.gauss(a["_p"].p_success, a["_p"].sd_success))
        w[b["setup_id"]] += 1
    return {a["setup_id"]: w[a["setup_id"]] / draws for a in arms}


def _item(kind: str, title: str, hypothesis: str, arms: list[dict[str, Any]], engine: HierarchicalBayesEngine,
          incumbent: dict[str, Any] | None, planned: int, situation: dict[str, Any] | None = None,
          extra: dict[str, Any] | None = None, exclude: set[str] | frozenset[str] = frozenset()) -> dict[str, Any] | None:
    arms = [a for a in arms if a["setup_id"] not in exclude]      # established plays get no extra lab snaps
    if not arms:
        return None
    sig = engine.sigma2
    ig = sum(info_gain(a["_p"].sd_success, sig, planned) for a in arms)
    rel = 1.0
    if incumbent is not None and arms:
        rel = max(_phi((a["_p"].p_success - incumbent["_p"].p_success) /
                       math.sqrt(a["_p"].sd_success ** 2 + incumbent["_p"].sd_success ** 2)) for a in arms)
    viab = min(1.0, max(0.2, 1.0 + (max((a["_p"].utility for a in arms), default=0) - engine_ref_u(engine))))
    pri = ig * (0.25 + rel) * viab
    return {"type": kind, "title": title, "hypothesis": hypothesis, "situation": situation or {"any": True},
            "arms": [{k: v for k, v in a.items() if k != "_p"} for a in arms],
            "incumbent": None if incumbent is None else {k: v for k, v in incumbent.items() if k != "_p"},
            "planned_snaps_per_arm": planned, "expected_info_gain_nats": round(ig, 3),
            "decision_relevance": round(rel, 3), "viability": round(viab, 3), "priority": round(pri, 4),
            "stopping": dict(STOP), "status": "active", **(extra or {})}


_REF_U: dict[int, float] = {}


def engine_ref_u(engine: HierarchicalBayesEngine) -> float:
    key = id(engine)
    if key not in _REF_U:
        us = sorted(engine.predict(sid, REF_CTX[s.family]).utility for sid, s in engine.kb.setups.items())
        _REF_U[key] = us[int(0.9 * (len(us) - 1))]
    return _REF_U[key]


def build_queue(engine: HierarchicalBayesEngine, obs: list[dict[str, Any]], *, max_items: int = 30) -> dict[str, Any]:
    kb = engine.kb
    arms_all = {sid: _arm(engine, sid) for sid in kb.setups}
    items: list[dict[str, Any]] = []
    established = []
    # 0) established: enough evidence that more lab snaps add little
    by_form: dict[str, list[str]] = defaultdict(list)
    by_play: dict[tuple, list[str]] = defaultdict(list)
    for sid, s in kb.setups.items():
        by_form[s.formation].append(sid)
        by_play[(s.formation, s.base_play)].append(sid)
    for sid, a in arms_all.items():
        if a["n"] >= 30 and a["ci90"][1] - a["ci90"][0] <= 0.5:
            established.append({k: v for k, v in a.items() if k != "_p"} | {"note": "well sampled: exploit, no extra lab snaps"})
    est_ids = {e["setup_id"] for e in established}
    # 1) sibling comparisons (same formation + base play, different setups) with some evidence
    for (f, pl), sids in by_play.items():
        if len(sids) < 2:
            continue
        arms = [arms_all[s] for s in sids]
        if sum(a["n"] for a in arms) < 3:
            continue
        pb = p_best(arms)
        if max(pb.values()) >= STOP["p_best"]:
            continue
        inc = max(arms, key=lambda a: a["n"])
        it = _item("setup_comparison", f"{f} — {pl}: which setup?",
                   f"setups of {pl} differ in success rate (P(best) now " + ", ".join(f"{k.rsplit('__',1)[-1]}={v:.2f}" for k, v in pb.items()) + ")",
                   arms, engine, inc, 8, extra={"p_best_now": pb}, exclude=est_ids)
        items.append(it)
    # 2) untested formations (every setup at n = 0): sample up to 3 setups at their prior
    fam_best = {}
    for fam in ("pass", "run", "rpo"):
        cands = [a for a in arms_all.values() if kb.get(a["setup_id"]).family == fam and a["n"] >= 5]
        if cands:
            fam_best[fam] = max(cands, key=lambda a: a["p_success"])
    for f, sids in by_form.items():
        if any(arms_all[s]["n"] for s in sids):
            continue
        arms = sorted((arms_all[s] for s in sids), key=lambda a: -a["utility"])[:3]
        fam = kb.get(arms[0]["setup_id"]).family
        items.append(_item("untested_formation", f"{f}: never called",
                           f"{f} performs at least at its {fam} family prior", arms, engine, fam_best.get(fam), 6,
                           exclude=est_ids))
    # 3) ebook situation claims: do tagged setups beat untagged ones in the tagged spot?
    from cfb_coach.cfb_bayes import kb as kbm
    for tag, flt in CLAIM_TAGS.items():
        def in_sit(o):
            d, x, y = o.get("down"), o.get("distance"), o.get("yardline")
            if d is None or x is None or y is None:
                return False
            return ((not flt.get("down") or int(d) in flt["down"]) and x >= flt.get("distance_min", -99)
                    and x <= flt.get("distance_max", 999) and y >= flt.get("yardline_min", -99) and y <= flt.get("yardline_max", 999))
        hit = [o["success"] for o in obs if o.get("setup_id") and in_sit(o) and tag in kb.get(o["setup_id"]).claimed_situations]
        miss = [o["success"] for o in obs if o.get("setup_id") and in_sit(o) and tag not in kb.get(o["setup_id"]).claimed_situations]
        if not hit and not miss:
            width = 2.0
        else:
            ph = (sum(hit) + 1) / (len(hit) + 2)
            pm = (sum(miss) + 1) / (len(miss) + 2)
            width = 2 * 1.645 * math.sqrt(ph * (1 - ph) / (len(hit) + 2) + pm * (1 - pm) / (len(miss) + 2))
        if width <= STOP["ci90_width"]:
            continue
        ctx = cx.Ctx((flt.get("down") or [2])[0], max(1, min(10, flt.get("distance_max", flt.get("distance_min", 10)))),
                     flt.get("yardline_min", 35 if "yardline_max" not in flt else 5), env="cpu")
        tagged = [sid for sid, s in kb.setups.items() if tag in s.claimed_situations]
        arms = sorted((_arm(engine, s, ctx) for s in tagged if s not in est_ids), key=lambda a: -a["utility"])[:4]
        it = _item("ebook_situation_claim", f"Ebook claim: '{tag}' setups work in {tag.lower()} spots",
                   f"tagged setups succeed more than untagged ones in {tag} situations (hit n={len(hit)}, miss n={len(miss)}, 90% CI width {width:.2f})",
                   arms, engine, None, 5, situation=flt, extra={"claim_hit_n": len(hit), "claim_miss_n": len(miss)},
                   exclude=est_ids)
        items.append(it)
    # 4) underperformer checks (formation effect below baseline with real volume) — evidence only, never retire
    for key in sorted({s.keys[1] for s in kb.setups.values()}):
        ne = engine.node_effect("formation", key)
        if ne is None:
            continue
        e, sd, n = ne                         # logit scale, posterior
        if n >= 15 and e + 1.0 * sd < 0:
            f = key[1]
            arms = sorted((arms_all[s] for s in by_form[f]), key=lambda a: -a["n"])[:3]
            items.append(_item("underperformer_check", f"{f}: below the situational baseline?",
                               f"{f} success is truly below baseline (posterior logit effect {e:+.3f} ± {sd:.3f}, n={n})",
                               arms, engine, fam_best.get(key[0]), 6, extra={"formation_effect_logit": round(e, 4)},
                               exclude=est_ids))
    # 5) situation gaps
    dd = defaultdict(int)
    for o in obs:
        if o.get("setup_id"):
            dd[cx.dd_band(o.get("down"), o.get("distance"))] += 1
    for band in ("1s", "1m", "1l", "2s", "2m", "2l", "3s", "3m", "3l", "4s", "4m", "4l"):
        if dd[band] < 15:
            items.append({"type": "situation_gap", "title": f"Thin data: {band[0]} & {'short' if band[1]=='s' else 'medium' if band[1]=='m' else 'long'}",
                          "hypothesis": f"situational baseline for {band} is under-identified (n={dd[band]})",
                          "situation": {"dd_band": band}, "arms": [], "planned_snaps_per_arm": 15 - dd[band],
                          "expected_info_gain_nats": round(0.5 * math.log((dd[band] + 10 + 15 - dd[band]) / (dd[band] + 10)), 3),
                          "decision_relevance": 1.0, "viability": 1.0,
                          "priority": round(0.5 * math.log((dd[band] + 10 + 15 - dd[band]) / (dd[band] + 10)) * 0.5, 4),
                          "stopping": {"min_snaps": 15}, "status": "passive",
                          "note": "collected passively whenever the spot comes up; never forced"})
    items.append({"type": "ebook_coverage_claim", "title": "Ebook coverage claims (Cover 2 / 3 / 4 / Man beaters)",
                  "hypothesis": "setups tagged as beating a shell succeed more against that shell",
                  "situation": {"any": True}, "arms": [], "priority": 0.0, "status": "blocked",
                  "note": "untestable without the OPTIONAL pre-snap shell (one-high / two-high); never inferred or assumed"})
    items = [it for it in items if it is not None]
    items.sort(key=lambda x: -x.get("priority", 0))
    now = datetime.now().isoformat(timespec="seconds")
    for i, it in enumerate(items[:max_items], 1):
        it["exp_id"] = f"exp{i:03d}"
        it["created_ts"] = now
    return {"engine": engine.hyper(), "stopping_defaults": STOP, "items": items[:max_items],
            "established": sorted(established, key=lambda e: -e["n"]),
            "n_untested_setups": sum(1 for a in arms_all.values() if a["n"] == 0)}


def active_arms(queue: dict[str, Any] | None) -> set[str]:
    out: set[str] = set()
    for it in (queue or {}).get("items", []):
        if it.get("status") == "active":
            out |= {a["setup_id"] for a in it.get("arms", [])}
    return out


def progress(queue: dict[str, Any], engine: HierarchicalBayesEngine, obs_since: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Count new snaps per arm and apply the stopping rules (P(best), CI width, max snaps)."""
    cnt = defaultdict(int)
    for o in obs_since:
        if o.get("setup_id"):
            cnt[o["setup_id"]] += 1
    for it in queue.get("items", []):
        if it.get("status") != "active" or not it.get("arms"):
            continue
        arms = [_arm(engine, a["setup_id"]) for a in it["arms"]]
        new = {a["setup_id"]: cnt[a["setup_id"]] for a in arms}
        it["progress"] = {"new_snaps": new, "now": [{k: v for k, v in a.items() if k != "_p"} for a in arms]}
        pb = p_best(arms) if len(arms) > 1 else {}
        widths = [a["ci90"][1] - a["ci90"][0] for a in arms]
        if pb and max(pb.values()) >= STOP["p_best"]:
            it["status"], it["stop_reason"] = "done", f"P(best) {max(pb.values()):.2f} >= {STOP['p_best']}"
        elif widths and max(widths) <= STOP["ci90_width"]:
            it["status"], it["stop_reason"] = "done", "every arm's 90% interval is narrow enough"
        elif new and min(new.values()) >= STOP["max_snaps_per_arm"]:
            it["status"], it["stop_reason"] = "done", "max snaps per arm reached (inconclusive: report, do not keep testing)"
    return queue


def dumps(queue: dict[str, Any]) -> str:
    return json.dumps(queue, indent=1, default=str)
