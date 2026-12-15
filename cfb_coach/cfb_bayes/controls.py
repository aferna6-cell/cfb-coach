"""Benchmark predictors of P(success) for chronological backtests. Each takes training rows and returns f(row)->p.

M0 global rate · M1 down-and-distance (Beta shrink to global, K=10) · M2 raw setup mean (Laplace) ·
M3 raw base-play mean · M4 Phase-1 EB (situation + shrunk play/formation success-over-expected, KP=27, KF=28) ·
M6 L2 logistic (down x distance one-hots, human, red zone, M4 effect) · live coach (logged utility parts, see validate).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable

from cfb_coach.cfb_bayes import context as cx

Pred = Callable[[dict[str, Any]], float]
CLIP = (0.01, 0.99)


def clip(p: float) -> float:
    return min(CLIP[1], max(CLIP[0], p))


def global_rate(tr: list[dict[str, Any]]) -> Pred:
    g = sum(r["success"] for r in tr) / len(tr)
    return lambda r: g


def down_distance(tr: list[dict[str, Any]], K: float = 10.0) -> Pred:
    g = sum(r["success"] for r in tr) / len(tr)
    cnt: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in tr:
        c = cnt[cx.dd_band(r["down"], r["distance"])]
        c[0] += r["success"]
        c[1] += 1
    sit = {k: (a + K * g) / (b + K) for k, (a, b) in cnt.items()}
    return lambda r: sit.get(cx.dd_band(r["down"], r["distance"]), g)


def raw_setup(tr: list[dict[str, Any]]) -> Pred:
    S = down_distance(tr)
    v: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in tr:
        v[r["setup_id"]][0] += r["success"]
        v[r["setup_id"]][1] += 1
    return lambda r: (v[r["setup_id"]][0] + 1) / (v[r["setup_id"]][1] + 2) if r["setup_id"] in v else S(r)


def raw_play(tr: list[dict[str, Any]]) -> Pred:
    S = down_distance(tr)
    v: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    for r in tr:
        k = (r["formation"], r["play"])
        v[k][0] += r["success"]
        v[k][1] += 1
    return lambda r: (v[(r["formation"], r["play"])][0] + 1) / (v[(r["formation"], r["play"])][1] + 2) \
        if (r["formation"], r["play"]) in v else S(r)


def eb_m4_effect(tr: list[dict[str, Any]], KP: float = 27.0, KF: float = 28.0) -> tuple[Pred, Pred]:
    """(situational baseline S, EB effect) exactly as the Phase-1 M4 benchmark."""
    S = down_distance(tr)
    sp: dict[tuple, list[float]] = defaultdict(list)
    sf: dict[str, list[float]] = defaultdict(list)
    for r in tr:
        sp[(r["formation"], r["play"])].append(r["success"] - S(r))
        sf[r["formation"]].append(r["success"] - S(r))

    def eff(r: dict[str, Any]) -> float:
        f = sf.get(r["formation"], [])
        fe = sum(f) / (len(f) + KF) if f else 0.0
        p = sp.get((r["formation"], r["play"]), [])
        return (sum(p) + KP * fe) / (len(p) + KP) if p else fe
    return S, eff


def eb_m4(tr: list[dict[str, Any]]) -> Pred:
    S, eff = eb_m4_effect(tr)
    return lambda r: clip(S(r) + eff(r))


_FEATS = ("1m", "1l", "2s", "2m", "2l", "3s", "3m", "3l", "4s", "4m", "4l")


def _x(r: dict[str, Any], eb: float) -> list[float]:
    b = cx.dd_band(r["down"], r["distance"])
    return [1.0] + [1.0 if b == f else 0.0 for f in _FEATS] + [
        1.0 if r["env"] == "human" else 0.0, 1.0 if (r["yardline"] or 0) >= 80 else 0.0, eb]


def l2_logistic(tr: list[dict[str, Any]], l2: float = 5.0, iters: int = 300, lr: float = 1.2) -> Pred:
    _, eff = eb_m4_effect(tr)
    X = [_x(r, eff(r)) for r in tr]
    y = [r["success"] for r in tr]
    w = [0.0] * len(X[0])
    n = len(X)
    for _ in range(iters):
        g = [l2 * wi / n for wi in w]
        g[0] = 0.0
        for xi, yi in zip(X, y):
            z = sum(a * b for a, b in zip(w, xi))
            p = 1 / (1 + math.exp(-z))
            for j, a in enumerate(xi):
                if a:
                    g[j] += (p - yi) * a / n
        w = [wi - lr * gi for wi, gi in zip(w, g)]
    return lambda r: clip(1 / (1 + math.exp(-sum(a * b for a, b in zip(w, _x(r, eff(r)))))))


def live_coach_p(trace: dict[str, Any] | None) -> float | None:
    """The existing live coach's own success logit from its logged utility parts (Phase-1 M7)."""
    pt = (trace or {}).get("parts") or {}
    if not isinstance(pt, dict) or not pt:
        return None
    z = sum(float(pt.get(k, 0) or 0) for k in ("guide_situation_logit", "expert_prior", "beater",
                                                 "red_zone_mix_bonus", "variant_residual", "novelty_bonus"))
    z -= float(pt.get("repeat_penalty") or 0)
    return clip(1 / (1 + math.exp(-z)))
