"""Two policies over the legal candidate set the live coach already computed (legality is never re-decided here).

CpuLabPolicy (CPU laboratory, `--bayes-policy cpu-lab`)
  Top-two Thompson sampling (Russo 2016) on the posterior utility, restricted to a competitive-viability set
  (posterior mean within FLOOR of the best; a tight floor and no queue boost in high-leverage spots: Q4 within
  one score, or 4th down). P1(a) = P(a is the sampled best) from seeded draws; the TTTS probability is
      pi(a) = beta*P1(a) + (1-beta)*P1(a)*sum_{I != a} P1(I)/(1-P1(I)),
  then mixed with a uniform share over active experiment-queue arms in the viable set. pi is the exact
  distribution the pick is drawn from, so the logged propensity is exact.

HumanCompetePolicy (human games, `--bayes-policy human-compete`)
  Pessimistic score = mean utility - kappa*sd - soft repetition cost - adaptation cost; a softmax mixed strategy
  over plays within MARGIN of the best (no quotas). Adaptation detector: per formation and per base play this game,
  the log likelihood ratio of "success rate dropped by DROP" vs the model's own predictions; LLR > log 3 flags a
  possible defensive adjustment and down-weights that concept. Opponent tendencies enter through the engine's
  opponent x family level. Coverage is never assumed: an optional shell is logged only.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from cfb_coach.cfb_bayes import context as cx
from cfb_coach.cfb_bayes.engine import HierarchicalBayesEngine, Pred


@dataclass
class Decision:
    mode: str
    chosen: str
    probs: dict[str, float]
    table: list[dict[str, Any]]
    meta: dict[str, Any] = field(default_factory=dict)
    rest: list[dict[str, Any]] = field(default_factory=list)   # legal candidates with probability 0 (logged pool)

    def prob(self, sid: str | None) -> float:
        return float(self.probs.get(sid or "", 0.0))


def draw(probs: dict[str, float], rng: random.Random) -> str:
    items = sorted(probs.items())
    u = rng.random() * sum(p for _, p in items)
    acc = 0.0
    for k, p in items:
        acc += p
        if u <= acc:
            return k
    return items[-1][0]


def _softmax(scores: dict[str, float], temp: float) -> dict[str, float]:
    m = max(scores.values())
    ex = {k: math.exp((v - m) / max(1e-6, temp)) for k, v in scores.items()}
    z = sum(ex.values())
    return {k: v / z for k, v in ex.items()}


class AdaptationDetector:
    """Sequential check that a concept stopped working this game (Wald-style likelihood ratio)."""

    def __init__(self, drop: float = 0.25, flag_llr: float = math.log(3.0), min_n: int = 2):
        self.drop, self.flag_llr, self.min_n = drop, flag_llr, min_n

    def scan(self, history: Iterable[dict[str, Any]]) -> dict[tuple, dict[str, Any]]:
        agg: dict[tuple, list[float]] = {}
        for h in history:
            if h.get("success") is None or h.get("p_pred") is None:
                continue
            p = min(0.97, max(0.05, float(h["p_pred"])))
            q = max(0.02, p - self.drop)
            y = int(h["success"])
            llr = y * math.log(q / p) + (1 - y) * math.log((1 - q) / (1 - p))
            for key in (("formation", h.get("formation")), ("play", h.get("formation"), h.get("play"))):
                a = agg.setdefault(key, [0.0, 0])
                a[0] += llr
                a[1] += 1
        return {k: {"llr": round(v[0], 3), "n": int(v[1]), "flag": v[1] >= self.min_n and v[0] > self.flag_llr}
                for k, v in agg.items()}


class HumanCompetePolicy:
    name = "human-compete"

    def __init__(self, kappa: float = 0.5, margin: float = 0.40, temperature: float = 0.12, rep_window: int = 8,
                 rep_penalty: float = 0.08, adapt_penalty: float = 0.20):
        self.kappa, self.margin, self.temperature = kappa, margin, temperature
        self.rep_window, self.rep_penalty, self.adapt_penalty = rep_window, rep_penalty, adapt_penalty
        self.detector = AdaptationDetector()

    def decide(self, engine: HierarchicalBayesEngine, candidates: Sequence[str], ctx: cx.Ctx,
               history: Sequence[dict[str, Any]] = (), rng: random.Random | None = None,
               preds: list[Pred] | None = None) -> Decision:
        rng = rng or random.Random()
        preds = preds if preds is not None else engine.rank(candidates, ctx)
        if not preds:
            raise ValueError("no candidate setups in the book")
        recent = list(history)[-self.rep_window:]
        flags = self.detector.scan(history)
        score: dict[str, float] = {}
        table = []
        for p in preds:
            s = engine.kb.get(p.setup_id)
            same = sum(1 for h in recent if h.get("setup_id") == p.setup_id)
            sib = sum(1 for h in recent if h.get("setup_id") != p.setup_id
                      and (h.get("formation"), h.get("play")) == (s.formation, s.base_play))
            rep = self.rep_penalty * same + 0.5 * self.rep_penalty * sib
            fl = [flags.get(("formation", s.formation)), flags.get(("play", s.formation, s.base_play))]
            adapt = self.adapt_penalty if any(f and f["flag"] for f in fl) else 0.0
            sc = p.utility - self.kappa * p.sd_utility - rep - adapt
            score[p.setup_id] = sc
            table.append({"setup_id": p.setup_id, "utility": round(p.utility, 4), "sd_utility": round(p.sd_utility, 4),
                          "p_success": round(p.p_success, 4), "repeat_cost": round(rep, 3), "adapt_cost": adapt,
                          "score": round(sc, 4)})
        best = max(score.values())
        # plays within ~1 posterior sd of the best are statistically indistinguishable: mix over them
        sd_best = next(p.sd_utility for p in preds if score[p.setup_id] == best)
        margin = max(self.margin, sd_best)
        temp = max(self.temperature, 0.5 * sd_best)
        elig = {k: v for k, v in score.items() if v >= best - margin}
        probs = _softmax(elig, temp)
        for row in table:
            row["prob"] = round(probs.get(row["setup_id"], 0.0), 6)
        chosen = draw(probs, rng)
        adapted = [{"key": list(k), **v} for k, v in flags.items() if v["flag"]]
        return Decision(self.name, chosen, probs, table,
                        {"kappa": self.kappa, "margin": round(margin, 4), "temperature": round(temp, 4),
                         "eligible": len(elig), "adaptation_flags": adapted,
                         "effective_options": round(math.exp(-sum(p * math.log(p) for p in probs.values() if p > 0)), 2)})


class CpuLabPolicy:
    name = "cpu-lab"

    def __init__(self, beta: float = 0.5, floor: float = 0.6, tight_floor: float = 0.2, draws: int = 400,
                 queue_mix: float = 0.35):
        self.beta, self.floor, self.tight_floor, self.draws, self.queue_mix = beta, floor, tight_floor, draws, queue_mix

    @staticmethod
    def high_leverage(ctx: cx.Ctx) -> bool:
        d = ctx.score_diff
        late_close = ctx.quarter is not None and int(ctx.quarter) >= 4 and d is not None and abs(d) <= 8
        return late_close or (ctx.down is not None and int(ctx.down) >= 4)

    def ttts(self, preds: Sequence[Pred], rng: random.Random) -> tuple[dict[str, float], dict[str, float]]:
        wins = {p.setup_id: 0 for p in preds}
        for _ in range(self.draws):
            best_id, best_v = None, -math.inf
            for p in preds:
                v = rng.gauss(p.utility, p.sd_utility)
                if v > best_v:
                    best_id, best_v = p.setup_id, v
            wins[best_id] += 1
        p1 = {k: v / self.draws for k, v in wins.items()}
        out = {}
        for a, pa in p1.items():
            if pa <= 0:
                out[a] = 0.0
                continue
            rest = sum(pi / (1 - pi) for i, pi in p1.items() if i != a and pi < 1)
            out[a] = self.beta * pa + (1 - self.beta) * pa * rest
        if sum(out.values()) <= 0:
            out = dict(p1)
        z = sum(out.values())
        return {k: v / z for k, v in out.items() if v > 0}, p1

    def decide(self, engine: HierarchicalBayesEngine, candidates: Sequence[str], ctx: cx.Ctx,
               history: Sequence[dict[str, Any]] = (), rng: random.Random | None = None,
               queue_arms: Iterable[str] = (), preds: list[Pred] | None = None) -> Decision:
        rng = rng or random.Random()
        preds = preds if preds is not None else engine.rank(candidates, ctx)
        if not preds:
            raise ValueError("no candidate setups in the book")
        lev = self.high_leverage(ctx)
        floor = self.tight_floor if lev else self.floor
        best = max(p.utility for p in preds)
        viable = [p for p in preds if p.utility >= best - floor]
        probs, p1 = self.ttts(viable, rng)
        arms = sorted(set(queue_arms) & {p.setup_id for p in viable})
        mix = 0.0 if (lev or not arms) else self.queue_mix
        if mix:
            probs = {k: (1 - mix) * probs.get(k, 0.0) + (mix / len(arms) if k in arms else 0.0)
                     for k in set(probs) | set(arms)}
        probs = {k: v for k, v in probs.items() if v > 0}
        chosen = draw(probs, rng)
        table = [{"setup_id": p.setup_id, "utility": round(p.utility, 4), "sd_utility": round(p.sd_utility, 4),
                  "p_success": round(p.p_success, 4), "p_best": round(p1.get(p.setup_id, 0.0), 4),
                  "queue_arm": p.setup_id in arms, "prob": round(probs.get(p.setup_id, 0.0), 6)} for p in viable]
        # Phase 3: legal candidates outside the viability floor (probability exactly 0) so the LOGGED pool is the
        # full candidate set; the draw itself is unchanged.
        vset = {p.setup_id for p in viable}
        rest = [{"setup_id": p.setup_id, "utility": round(p.utility, 4), "sd_utility": round(p.sd_utility, 4),
                 "p_success": round(p.p_success, 4), "prob": 0.0} for p in preds if p.setup_id not in vset]
        return Decision(self.name, chosen, probs, table, rest=rest, meta=
                        {"beta": self.beta, "floor": floor, "high_leverage": lev, "viable": len(viable),
                         "queue_arms_in_play": arms, "queue_mix": mix, "draws": self.draws})


def policy_for(mode: str):
    if mode == "cpu-lab":
        return CpuLabPolicy()
    if mode in ("human-compete", "shadow"):
        return HumanCompetePolicy()
    raise ValueError(f"unknown bayes policy {mode!r}")
