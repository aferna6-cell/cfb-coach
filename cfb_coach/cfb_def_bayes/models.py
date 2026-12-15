"""Defensive outcome models D0-D5 (pure Python; target = offensive success ALLOWED, the codebase's success rule).

D0  global success rate allowed (Jeffreys beta-binomial mean)
D1  down-and-distance cells shrunk to D0 (K_D1 pseudo-snaps)
D2  situation-adjusted logistic (down, distance, field position, red zone / goal-to-go, Q4, score) with an L2 prior
D3  D1 baseline + empirical-Bayes shrunk individual-call log-odds shifts (tau chosen by marginal likelihood)
D4  hierarchical Bayesian logistic: situation (D2 terms) + formation + coverage/pressure family + call random
    effects, Gaussian priors, sigmas by Laplace-approximate marginal likelihood on a fixed grid, MAP + Laplace
    posterior. Snaps whose executed call is unknown keep all group terms at 0 and inform the situation terms only.
D5  the existing live prior-only coordinator's own forecast (predicted_offense_success of the call it made),
    read from its logged trace, recomputed from the unchanged codebase when no trace was logged.

Every model: fit(train_obs) then predict(o) -> P(offense success).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable, Sequence

from cfb_coach.cfb_def_bayes.data import FAMILY

K_D1 = 8.0
SIT_PRIOR_SD = 1.0
INTERCEPT_PRIOR_SD = 2.0
SIGMA_GRID = (0.05, 0.15, 0.3, 0.5, 0.8)
TAU_GRID = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)
EPS = 1e-4


def sig(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def logit(p: float) -> float:
    p = min(1 - EPS, max(EPS, p))
    return math.log(p / (1 - p))


def clip(p: float) -> float:
    return min(1 - EPS, max(EPS, p))


# ------------------------------------------------------------------ small dense linear algebra
def _solve(A: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        d = M[c][c] if abs(M[c][c]) > 1e-12 else 1e-12
        for r in range(n):
            if r != c and M[r][c] != 0.0:
                f = M[r][c] / d
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [M[i][n] / (M[i][i] if abs(M[i][i]) > 1e-12 else 1e-12) for i in range(n)]


def _inv(A: list[list[float]]) -> list[list[float]]:
    n = len(A)
    cols = [_solve(A, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def _logdet(A: list[list[float]]) -> float:
    n = len(A)
    M = [r[:] for r in A]
    ld = 0.0
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        if piv != c:
            M[c], M[piv] = M[piv], M[c]
        d = M[c][c]
        if d <= 0:
            d = max(abs(d), 1e-12)
        ld += math.log(d)
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c] if M[c][c] else 0.0
            for k in range(c, n):
                M[r][k] -= f * M[c][k]
    return ld


def map_logit(X: Sequence[Sequence[float]], y: Sequence[int], prior_sd: Sequence[float],
              offset: Sequence[float] | None = None, iters: int = 50) -> dict[str, Any]:
    """MAP logistic regression with independent Normal(0, sd^2) priors (Newton). Returns beta, cov, log-evidence."""
    n, p = len(X), len(prior_sd)
    off = list(offset) if offset is not None else [0.0] * n
    b = [0.0] * p
    prec = [1.0 / (s * s) for s in prior_sd]
    H = None
    for _ in range(iters):
        g = [-prec[j] * b[j] for j in range(p)]
        H = [[0.0] * p for _ in range(p)]
        for j in range(p):
            H[j][j] = prec[j]
        for i in range(n):
            xi = X[i]
            mu = sig(off[i] + sum(xi[j] * b[j] for j in range(p) if xi[j]))
            w = mu * (1 - mu)
            r = y[i] - mu
            nz = [j for j in range(p) if xi[j]]
            for j in nz:
                g[j] += r * xi[j]
                for k in nz:
                    H[j][k] += w * xi[j] * xi[k]
        step = _solve(H, g)
        b = [b[j] + step[j] for j in range(p)]
        if max(abs(s) for s in step) < 1e-8:
            break
    ll = 0.0
    for i in range(n):
        mu = clip(sig(off[i] + sum(X[i][j] * b[j] for j in range(p) if X[i][j])))
        ll += y[i] * math.log(mu) + (1 - y[i]) * math.log(1 - mu)
    lp = sum(-0.5 * b[j] * b[j] * prec[j] - 0.5 * math.log(2 * math.pi * prior_sd[j] ** 2) for j in range(p))
    log_ev = ll + lp + 0.5 * p * math.log(2 * math.pi) - 0.5 * _logdet(H)
    return {"beta": b, "cov": _inv(H), "loglik": ll, "log_evidence": log_ev}


# ------------------------------------------------------------------ situation features
def d1_cell(down: Any, dist: Any) -> str:
    d, t = int(down or 1), int(dist if dist is not None else 10)
    if d == 1:
        return "1st"
    if d == 2:
        return "2nd&short(1-3)" if t <= 3 else "2nd&med(4-6)" if t <= 6 else "2nd&long(7+)"
    return "3rd/4th&short(1-2)" if t <= 2 else "3rd/4th&med(3-6)" if t <= 6 else "3rd/4th&long(7+)"


D1_CELLS = ("1st", "2nd&short(1-3)", "2nd&med(4-6)", "2nd&long(7+)", "3rd/4th&short(1-2)", "3rd/4th&med(3-6)",
            "3rd/4th&long(7+)")
SIT_NAMES = ("intercept", "down2", "down3", "down4", "log_distance", "short(<=3)", "red_zone(<=20)",
             "goal_to_go", "field_pos", "q4", "score_diff", "score_missing")


def sit_x(o: dict[str, Any]) -> list[float]:
    d = int(o.get("down") or 1)
    t = max(1, int(o["distance"] if o.get("distance") is not None else 10))
    yl = int(o["yardline"] if o.get("yardline") is not None else 50)
    sd = o.get("score_diff")
    return [1.0, float(d == 2), float(d == 3), float(d == 4), math.log(t) - math.log(10), float(t <= 3),
            float(yl <= 20), float(yl <= t or yl <= 10), (yl - 50) / 50.0, float((o.get("quarter") or 0) >= 4),
            0.0 if sd is None else max(-21, min(21, sd)) / 14.0, float(sd is None)]


SIT_SD = [INTERCEPT_PRIOR_SD] + [SIT_PRIOR_SD] * (len(SIT_NAMES) - 1)


class D0:
    name = "D0 global"

    def fit(self, obs):
        s, n = sum(o["success"] for o in obs), len(obs)
        self.p = (s + 0.5) / (n + 1.0)
        self.n = n
        return self

    def predict(self, o):
        return self.p


class D1:
    name = "D1 down-distance"

    def fit(self, obs):
        self.d0 = D0().fit(obs).p
        c = defaultdict(lambda: [0, 0])
        for o in obs:
            k = d1_cell(o["down"], o["distance"])
            c[k][0] += o["success"]
            c[k][1] += 1
        self.cells = {k: (v[0] + K_D1 * self.d0) / (v[1] + K_D1) for k, v in c.items()}
        self.counts = {k: tuple(v) for k, v in c.items()}
        return self

    def predict(self, o):
        return self.cells.get(d1_cell(o["down"], o["distance"]), self.d0)


class D2:
    name = "D2 situation logistic"

    def fit(self, obs):
        self.fitres = map_logit([sit_x(o) for o in obs], [o["success"] for o in obs], SIT_SD)
        self.beta = self.fitres["beta"]
        return self

    def lin(self, o):
        return sum(a * b for a, b in zip(sit_x(o), self.beta))

    def predict(self, o):
        return sig(self.lin(o))


class D3:
    """D1 baseline + EB-shrunk call log-odds shifts. Call key = EXECUTED call (unknown -> no shift)."""
    name = "D3 EB shrunk call"

    def fit(self, obs):
        self.base = D1().fit(obs)
        by = defaultdict(list)
        for o in obs:
            if o.get("call_id"):
                by[o["call_id"]].append((o["success"], logit(self.base.predict(o))))
        self.by = by
        best = None
        for tau in TAU_GRID:
            tot = 0.0
            for rows in by.values():
                r = map_logit([[1.0]] * len(rows), [y for y, _ in rows], [tau], [z for _, z in rows])
                tot += r["log_evidence"]
            if best is None or tot > best[0]:
                best = (tot, tau)
        self.tau = best[1] if best else TAU_GRID[0]
        self.effects = {}
        for c, rows in by.items():
            r = map_logit([[1.0]] * len(rows), [y for y, _ in rows], [self.tau], [z for _, z in rows])
            self.effects[c] = (r["beta"][0], math.sqrt(r["cov"][0][0]), len(rows))
        return self

    def predict(self, o):
        e = self.effects.get(o.get("call_id"), (0.0, self.tau, 0))[0] if o.get("call_id") else 0.0
        return sig(logit(self.base.predict(o)) + e)


class D4:
    """Hierarchical Bayesian logistic (formation -> family -> call random effects + situation)."""
    name = "D4 hierarchical Bayes"

    def __init__(self, calls: Sequence[str] | None = None, sigma_grid: Sequence[float] = SIGMA_GRID):
        from cfb_coach.cfb_def_bayes.data import FAMILIES, FORMATIONS
        self.calls = list(calls or sorted(FAMILY))
        self.forms, self.fams = list(FORMATIONS), list(FAMILIES)
        self.grid = sigma_grid
        self.formation_of = {}
        try:
            from cfb_coach.cfb_def_bayes.data import book_index
            _, book = book_index()
            self.formation_of = {c: book[c].formation for c in book}
        except Exception:  # noqa: BLE001
            pass
        ns = len(SIT_NAMES)
        self.idx_form = {f: ns + i for i, f in enumerate(self.forms)}
        self.idx_fam = {f: ns + len(self.forms) + i for i, f in enumerate(self.fams)}
        self.idx_call = {c: ns + len(self.forms) + len(self.fams) + i for i, c in enumerate(self.calls)}
        self.p = ns + len(self.forms) + len(self.fams) + len(self.calls)

    def x(self, o: dict[str, Any], call_id: str | None = None) -> list[float]:
        v = sit_x(o) + [0.0] * (self.p - len(SIT_NAMES))
        c = call_id if call_id is not None else o.get("call_id")
        if c and c in self.idx_call:
            f = self.formation_of.get(c)
            if f in self.idx_form:
                v[self.idx_form[f]] = 1.0
            fam = FAMILY.get(c)
            if fam in self.idx_fam:
                v[self.idx_fam[fam]] = 1.0
            v[self.idx_call[c]] = 1.0
        return v

    def _sd(self, sf, sm, sc):
        return SIT_SD + [sf] * len(self.forms) + [sm] * len(self.fams) + [sc] * len(self.calls)

    def fit(self, obs):
        X = [self.x(o) for o in obs]
        y = [o["success"] for o in obs]
        best = None
        self.evidence = {}
        for sf in self.grid:
            for sm in self.grid:
                for sc in self.grid:
                    r = map_logit(X, y, self._sd(sf, sm, sc))
                    self.evidence[(sf, sm, sc)] = r["log_evidence"]
                    if best is None or r["log_evidence"] > best[0]:
                        best = (r["log_evidence"], (sf, sm, sc), r)
        self.sigmas = best[1]
        self.res = best[2]
        self.beta, self.cov = self.res["beta"], self.res["cov"]
        self.n = len(obs)
        self.n_call = sum(1 for o in obs if o.get("call_id"))
        return self

    def predict(self, o, call_id: str | None = None):
        return sig(sum(a * b for a, b in zip(self.x(o, call_id), self.beta)))

    def predict_dist(self, o, call_id: str | None = None) -> tuple[float, float, float, float]:
        """(p, sd of the linear predictor, lo95, hi95) — Laplace posterior."""
        x = self.x(o, call_id)
        z = sum(a * b for a, b in zip(x, self.beta))
        nz = [j for j in range(self.p) if x[j]]
        var = sum(x[j] * x[k] * self.cov[j][k] for j in nz for k in nz)
        s = math.sqrt(max(var, 0.0))
        return sig(z / math.sqrt(1 + math.pi * var / 8)), s, sig(z - 1.96 * s), sig(z + 1.96 * s)

    def effect(self, kind: str, key: str) -> tuple[float, float]:
        j = {"formation": self.idx_form, "family": self.idx_fam, "call": self.idx_call}[kind][key]
        return self.beta[j], math.sqrt(self.cov[j][j])

    def total_effect(self, call_id: str) -> tuple[float, float]:
        """Formation + family + call log-odds shift of one call (posterior mean, sd)."""
        js = [self.idx_form.get(self.formation_of.get(call_id)), self.idx_fam.get(FAMILY.get(call_id)),
              self.idx_call.get(call_id)]
        js = [j for j in js if j is not None]
        m = sum(self.beta[j] for j in js)
        v = sum(self.cov[j][k] for j in js for k in js)
        return m, math.sqrt(max(v, 0.0))


# ------------------------------------------------------------------ D5: the live prior-only coordinator's forecast
_D5_CACHE: dict[Any, Any] = {}


def d5_recompute(call_id: str, down: Any, distance: Any, yardline: Any) -> float | None:
    """predicted_offense_success of one call from the unchanged live prior-only model (empty-history belief)."""
    try:
        if "model" not in _D5_CACHE:
            from cfb_coach.cfb_scheme import madden_defense as md
            from cfb_coach.madden.ravens_defense import coordinator as rcoord
            from cfb_coach.madden.ravens_defense import opponent as op
            cat = md.catalog()
            model = rcoord.prior_only_model(cat)
            snap = rcoord.SnapCtx("", "cfb27civ_d5", 0, 1, 10, 75)
            _D5_CACHE.update(model=model, cat=cat, op=op,
                             belief=op.belief(model.opponent, model.belief_method, model.history, [], snap))
        model, cat, op = _D5_CACHE["model"], _D5_CACHE["cat"], _D5_CACHE["op"]
        cand = cat.by_id().get(call_id)
        if cand is None:
            return None
        ctx = op.context_tokens(down, distance, yardline)
        return float(model.outcome.score(cand, _D5_CACHE["belief"], ctx)["predicted_offense_success"])
    except Exception:  # noqa: BLE001
        return None


class D5:
    name = "D5 live prior-only"

    def fit(self, obs):
        return self                         # prior-only: never trained on outcomes (by design)

    def predict(self, o):
        if o.get("d5_logged") is not None:
            return clip(float(o["d5_logged"]))
        cid = o.get("call_id") or o.get("rec_call_id")
        p = d5_recompute(cid, o.get("down"), o.get("distance"), o.get("yardline")) if cid else None
        return clip(p if p is not None else 0.5)


class D4o(D4):
    """EXPLORATORY (registered after the historical replay showed large between-opponent differences): D4 plus an
    opponent random intercept (human opponent id). Not one of the six pre-specified baselines; evaluated only
    prospectively under CFB27-DEF-P1-EVAL v1.0 as a secondary candidate."""
    name = "D4o hierarchical Bayes + opponent"

    def fit(self, obs):
        self.opps = sorted({o.get("opponent_id") for o in obs if o.get("opponent_id")})
        self.idx_opp = {k: self.p + i for i, k in enumerate(self.opps)}
        base_p = self.p
        X = [self.x(o) + [float(o.get("opponent_id") == k) for k in self.opps] for o in obs]
        y = [o["success"] for o in obs]
        best = None
        for sc in self.grid:
            for so in self.grid:
                sd = self._sd(0.05, 0.3, sc) + [so] * len(self.opps)
                r = map_logit(X, y, sd)
                if best is None or r["log_evidence"] > best[0]:
                    best = (r["log_evidence"], (0.05, 0.3, sc, so), r)
        self.sigmas, self.res = best[1], best[2]
        self.beta, self.cov = self.res["beta"], self.res["cov"]
        self._p_full = base_p + len(self.opps)
        self.n = len(obs)
        return self

    def predict(self, o, call_id=None):
        x = self.x(o, call_id) + [float(o.get("opponent_id") == k) for k in self.opps]
        return sig(sum(a * b for a, b in zip(x, self.beta)))


MODELS: dict[str, Callable[[], Any]] = {"D0": D0, "D1": D1, "D2": D2, "D3": D3, "D4": D4, "D5": D5}
EXPLORATORY: dict[str, Callable[[], Any]] = {"D4o": D4o}
