"""HierarchicalBayesEngine — interpretable empirical-Bayes play model for the CFB 27 civil book.

Success head (logit scale; see docs/cfb27_bayesian_engine.md)
    logit p(s, env, ctx) = logit p_global + b_dd(ctx) + b_rz(ctx) + b_env(env)            situational baseline
                         + theta(s, env)                                                  play hierarchy
                         + b_opp(opponent, family)  (human only)   [+ b_claim  only when enabled]
  theta is a nested Gaussian random-effect tree, family > formation > base play > setup > setup x env:
      theta_child = theta_parent + delta,  delta ~ N(0, tau_level^2).
  The setup x env leaves carry the one-step IRLS working data of each snap (r = y - p, w = p(1-p) at the
  baseline prediction). Posteriors are exact for this Gaussian tree (upward precision messages, downward
  cavity messages), so a play is never counted once per level. tau_level^2 = 1 / (k_level * mean w) with
  k_level ("equivalent snaps" of shrinkage) chosen by coordinate ascent on the exact log marginal likelihood
  plus a log-normal hyper-prior (log k ~ N(log 125, 1) per level, i.e. ~25 snaps for the whole path). CPU and human estimates are the two env leaves of each
  setup: separate estimates, shared priors, borrowing as much as the data's CPU/human spread allows.
  Baseline / opponent / claim effects are single crossed levels: b = sum r / (sum w + lambda), lambda MAP type-II.
  Posterior sd on the probability scale: p(1-p) * sqrt(sum of logit variances along the path).

Outcome head (Dirichlet tree with cavity priors)
  bucket distribution family > formation > base play > setup, each child centred on its parent's posterior
  mean computed WITHOUT the child's own counts; rows enter as situation-standardised counts; the situation
  cell (field third x early/late down) re-tilts the setup distribution at prediction time; a CPU/human tilt is
  estimated at family level. Concentrations are type-II ML on a grid.

update() adds one snap's sufficient statistics; the tree posterior is recomputed lazily (a few ms).
Hyper-parameters stay fixed until the next fit().
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from cfb_coach.cfb_bayes import context as cx
from cfb_coach.cfb_bayes import hier
from cfb_coach.cfb_bayes import kb as kbm
from cfb_coach.cfb_bayes import outcomes as oc

P_MIN, P_MAX = 0.02, 0.98
TREE_LEVELS = ("family", "formation", "play", "setup", "env")
# Hyper-prior centre per tree level. A priori the TOTAL effect of a setup (sum of 5 nested deviations) should
# shrink like ~25 snaps of data, so each of the 5 levels is centred at 5 x 25 = 125 equivalent snaps.
TREE_K0 = 125.0
# Risk-adjusted utility weights (provisional; documented, not tuned on test data).
CONV_W_EARLY, CONV_W_LATE = 0.6, 1.6         # value of staying on schedule (downs 1-2) vs converting (3-4)
PROTECT_TO, PROTECT_SACK, PROTECT_NEG = 1.5, 0.5, 0.3
CHASE_BIG = 1.0
DIST_FLOOR = 0.02                            # share of the situation-cell distribution mixed into every setup's


def ctx_of(o: dict[str, Any]) -> cx.Ctx:
    return cx.Ctx(o.get("down"), o.get("distance"), o.get("yardline"), env=o.get("env") or "cpu",
                  quarter=o.get("quarter"), score_us=o.get("score_us"), score_them=o.get("score_them"),
                  opponent_id=o.get("opponent_id"))


def _sig(z: float) -> float:
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


@dataclass
class Level:
    """A single crossed random-effect level. sums[key] = [sum(y - p), n, sum(p(1-p))]."""
    name: str
    key: Callable[[kbm.Setup | None, cx.Ctx], Any]
    k: float = hier.K_MAX
    lam: float = 100.0
    k_min: float = hier.K_MIN
    k0: float = 25.0                # hyper-prior centre (a priori, not fitted)
    sums: dict[Any, list[float]] = field(default_factory=dict)

    def effect(self, key: Any) -> tuple[float, int]:
        s, n, w = self.sums.get(key, (0.0, 0, 0.0))
        return s / (w + self.lam), int(n)

    def var(self, key: Any) -> float:
        return 1.0 / (self.sums.get(key, (0.0, 0, 0.0))[2] + self.lam)

    def fit(self, keys: Sequence[Any], ys: Sequence[float], z: list[float]) -> None:
        self.sums = {}
        used = [i for i, kk in enumerate(keys) if kk is not None]
        if not used:
            return
        p = {i: _sig(z[i]) for i in used}
        wbar = sum(p[i] * (1 - p[i]) for i in used) / len(used)
        for i in used:
            a = self.sums.setdefault(keys[i], [0.0, 0, 0.0])
            a[0] += ys[i] - p[i]
            a[1] += 1
            a[2] += p[i] * (1 - p[i])
        self.lam, self.k = hier.map_lambda(((a[0], a[2]) for a in self.sums.values()), wbar, k0=self.k0, k_min=self.k_min)
        for i in used:
            z[i] += self.effect(keys[i])[0]

    def add(self, key: Any, y: float, z: float) -> float:
        q = _sig(z)
        a = self.sums.setdefault(key, [0.0, 0, 0.0])
        a[0] += y - q
        a[1] += 1
        a[2] += q * (1 - q)
        return self.effect(key)[0]


@dataclass
class Pred:
    setup_id: str
    p_success: float
    sd_success: float
    dist: tuple[float, ...]
    concentration: float
    exp_epa: float
    sd_epa: float
    utility: float
    sd_utility: float
    n_setup: int
    n_setup_env: int
    parts: dict[str, Any]

    @property
    def ci90(self) -> tuple[float, float]:
        return (max(0.0, self.p_success - 1.645 * self.sd_success), min(1.0, self.p_success + 1.645 * self.sd_success))

    def p(self, bucket: str) -> float:
        return self.dist[oc.IDX[bucket]]

    def as_row(self) -> dict[str, Any]:
        return {"setup_id": self.setup_id, "p_success": round(self.p_success, 4), "sd": round(self.sd_success, 4),
                "ci90": [round(x, 3) for x in self.ci90], "utility": round(self.utility, 4),
                "sd_utility": round(self.sd_utility, 4), "exp_epa": round(self.exp_epa, 3),
                "dist": {b: round(p, 4) for b, p in zip(oc.BUCKETS, self.dist)}, "n": self.n_setup,
                "n_env": self.n_setup_env}


def _dd(s, c):
    return cx.dd_band(c.down, c.distance)


def _rz(s, c):
    """Red zone (opponent 20 and in) vs the field. Field position enters the success head only here; the full
    5-zone field position drives the outcome head and the provisional EPA (the 5-zone success term was tested and
    did not generalise — see the Phase 2 report, development history)."""
    try:
        return "rz" if int(c.yardline) >= 80 else "field"
    except (TypeError, ValueError):
        return "field"


def _env(s, c):
    return c.env


def _opp(s, c):
    return (c.opponent_id, s.family) if (c.env == "human" and c.opponent_id and s is not None) else None


def _claim(s, c):
    return None if s is None else ("hit" if kbm.situation_claim_hit(s, c.down, c.distance, c.yardline) else "miss")


def node_path(s: kbm.Setup, env: str) -> list[tuple]:
    return [("family",) + s.keys[0], ("formation",) + s.keys[1], ("play",) + s.keys[2], ("setup", s.setup_id),
            ("env", s.setup_id, env)]


class PlayTree:
    """Exact Gaussian posterior for the nested family > formation > play > setup > env random effects."""

    def __init__(self, kb: kbm.KB):
        self.kb = kb
        self.leaf: dict[tuple, list[float]] = {}         # ("env", sid, env) -> [sum r, n, sum w]
        self.k = {lv: TREE_K0 for lv in TREE_LEVELS}
        self.wbar = 0.22
        self.post: dict[tuple, tuple[float, float]] = {}
        self.dirty = True

    def tau2(self, level: str) -> float:
        return 1.0 / (self.k[level] * self.wbar)

    def _structure(self) -> tuple[dict[tuple, list[tuple]], list[tuple]]:
        children: dict[tuple, list[tuple]] = {("root",): []}
        for lk in self.leaf:
            s = self.kb.get(lk[1])
            path = node_path(s, lk[2])
            parent = ("root",)
            for nd in path:
                ch = children.setdefault(parent, [])
                if nd not in ch:
                    ch.append(nd)
                children.setdefault(nd, [])
                parent = nd
        order = []                                       # bottom-up order (deepest first)
        stack = [("root",)]
        seen = []
        while stack:
            v = stack.pop()
            seen.append(v)
            stack.extend(children.get(v, []))
        order = list(reversed(seen))
        return children, order

    def _up(self, children, order) -> tuple[dict[tuple, tuple[float, float]], float]:
        msg: dict[tuple, tuple[float, float]] = {}
        ll = 0.0
        for v in order:
            if v[0] == "env":
                s_, n, w = self.leaf[v]
                if w > 0:
                    msg[v] = (s_ / w, 1.0 / w)
                continue
            parts = []
            for c in children.get(v, []):
                if c in msg:
                    m, V = msg[c]
                    parts.append((m, V + self.tau2(c[0])))
            if v == ("root",):
                for m, V in parts:                       # theta_root = 0 exactly
                    ll += -0.5 * math.log(2 * math.pi * V) - 0.5 * m * m / V
                continue
            if not parts:
                continue
            M, S = parts[0]
            for m, V in parts[1:]:
                t = S + V
                ll += -0.5 * math.log(2 * math.pi * t) - 0.5 * (m - M) ** 2 / t
                prec = 1 / S + 1 / V
                M = (M / S + m / V) / prec
                S = 1 / prec
            msg[v] = (M, S)
        return msg, ll

    def log_ml(self) -> float:
        ch, order = self._structure()
        return self._up(ch, order)[1]

    def fit_k(self, sweeps: int = 3) -> None:
        ch, order = self._structure()
        for _ in range(sweeps):
            for lv in TREE_LEVELS:
                best_k, best = self.k[lv], -math.inf
                for k in hier.K_GRID:
                    self.k[lv] = k
                    val = self._up(ch, order)[1] - 0.5 * (math.log(k / TREE_K0)) ** 2
                    if val > best:
                        best_k, best = k, val
                self.k[lv] = best_k
        self.dirty = True

    def _down(self) -> None:
        ch, order = self._structure()
        msg, _ = self._up(ch, order)
        post: dict[tuple, tuple[float, float]] = {}
        outside: dict[tuple, tuple[float, float]] = {}
        for c in ch.get(("root",), []):
            outside[c] = (0.0, self.tau2(c[0]))
        for v in reversed(order):                         # top-down
            if v == ("root",) or v not in outside:
                continue
            mo, so = outside[v]
            terms = [(mo, so)]
            kids = [c for c in ch.get(v, []) if c in msg]
            kid_terms = {c: (msg[c][0], msg[c][1] + self.tau2(c[0])) for c in kids}
            terms += list(kid_terms.values())
            if v[0] == "env" and v in msg:
                terms.append(msg[v])
            prec = sum(1 / t for _, t in terms)
            mean = sum(m / t for m, t in terms) / prec
            post[v] = (mean, 1 / prec)
            for c in ch.get(v, []):
                if c in kid_terms:
                    m, t = kid_terms[c]
                    pc = prec - 1 / t
                    mc = (mean * prec - m / t) / pc
                    outside[c] = (mc, 1 / pc + self.tau2(c[0]))
                else:
                    outside[c] = (mean, 1 / prec + self.tau2(c[0]))
        self.post = post
        self.dirty = False

    def effect(self, s: kbm.Setup, env: str) -> tuple[float, float]:
        if self.dirty:
            self._down()
        mean, var = 0.0, 0.0
        for nd in node_path(s, env):
            if nd in self.post:
                mean, var = self.post[nd]
            else:
                var += self.tau2(nd[0])
        return mean, var

    def node(self, nd: tuple) -> tuple[float, float] | None:
        if self.dirty:
            self._down()
        return self.post.get(nd)

    def add(self, sid: str, env: str, r: float, w: float) -> None:
        a = self.leaf.setdefault(("env", sid, env), [0.0, 0, 0.0])
        a[0] += r
        a[1] += 1
        a[2] += w
        self.dirty = True


class HierarchicalBayesEngine:
    def __init__(self, kb: kbm.KB | None = None, *, use_ebook_claims: bool = False, opponent_level: bool = True):
        self.kb = kb or kbm.load()
        self.use_ebook_claims = use_ebook_claims
        self.base_levels: list[Level] = [Level("down_distance", _dd, k0=10.0), Level("red_zone", _rz, k0=50.0),
                                         Level("env", _env, k0=50.0)]
        self.tail_levels: list[Level] = []
        if opponent_level:
            self.tail_levels.append(Level("opponent_family", _opp, k_min=20.0, k0=50.0))
        if use_ebook_claims:
            self.tail_levels.append(Level("ebook_situation_claim", _claim, k0=50.0))
        self.tree = PlayTree(self.kb)
        self.p_global = 0.6
        self.sigma2 = 0.24
        self.n = 0
        # outcome head
        self.cell_counts: dict[str, list[float]] = {}
        self.marg: list[float] = [1.0 / oc.NB] * oc.NB
        self.alpha_cell = 20.0
        self.tree_counts: list[dict[Any, list[float]]] = [{}, {}, {}, {}]
        self.env_counts: dict[Any, list[float]] = {}
        self.setup_env_n: dict[tuple[str, str], int] = {}
        self.alpha_tree = [20.0, 20.0, 20.0, 20.0]
        self.alpha_env = 50.0
        self.yards_by_bucket = dict(oc.DEFAULT_BUCKET_YARDS)
        self._tree_cache: dict[tuple[str, str], tuple[list[float], float]] = {}
        self._cell_cache: dict[str, list[float]] = {}

    @property
    def levels(self) -> list[Level]:
        return self.base_levels + self.tail_levels

    # ------------------------------------------------------------------ fitting
    def _rows(self, obs: Iterable[dict[str, Any]]) -> list[tuple[dict[str, Any], kbm.Setup, cx.Ctx]]:
        out = []
        for o in obs:
            s = self.kb.get(o.get("setup_id") or "")
            if s is None or o.get("success") is None or o.get("down") is None or o.get("distance") is None or o.get("yardline") is None:
                continue
            out.append((o, s, ctx_of(o)))
        return out

    def fit(self, obs: Iterable[dict[str, Any]]) -> "HierarchicalBayesEngine":
        rows = self._rows(obs)
        self.n = len(rows)
        ys = [float(o["success"]) for o, _, _ in rows]
        self.p_global = (sum(ys) + 1.0) / (len(ys) + 2.0)
        self.sigma2 = self.p_global * (1 - self.p_global)
        z = [_logit(self.p_global)] * len(rows)
        for lv in self.base_levels:
            lv.fit([lv.key(s, c) for _, s, c in rows], ys, z)
        self.tree = PlayTree(self.kb)
        ws = []
        for i, (o, s, c) in enumerate(rows):
            q = _sig(z[i])
            self.tree.add(s.setup_id, c.env, ys[i] - q, q * (1 - q))
            ws.append(q * (1 - q))
        self.tree.wbar = sum(ws) / len(ws) if ws else self.sigma2
        if rows:
            self.tree.fit_k()
        for i, (o, s, c) in enumerate(rows):
            z[i] += self.tree.effect(s, c.env)[0]
        for lv in self.tail_levels:
            lv.fit([lv.key(s, c) for _, s, c in rows], ys, z)
        self._fit_outcomes([(o, s, c) for o, s, c in rows if o.get("bucket")])
        return self

    def _fit_outcomes(self, rows: list[tuple[dict[str, Any], kbm.Setup, cx.Ctx]]) -> None:
        self._tree_cache.clear()
        self._cell_cache.clear()
        tot = [0.0] * oc.NB
        ysum: dict[str, list[float]] = {}
        self.cell_counts = {}
        for o, s, c in rows:
            b = oc.IDX[o["bucket"]]
            tot[b] += 1
            self.cell_counts.setdefault(cx.dist_cell(c.yardline, c.down), [0.0] * oc.NB)[b] += 1
            if o.get("yards") is not None and o["bucket"] not in ("td", "turnover"):
                ysum.setdefault(o["bucket"], []).append(float(o["yards"]))
        n = sum(tot)
        self.marg = [(t + 0.5) / (n + 0.5 * oc.NB) for t in tot]
        self.alpha_cell = hier.eb_alpha((cc, self.marg) for cc in self.cell_counts.values())
        for b, v in ysum.items():
            if len(v) >= 5:
                self.yards_by_bucket[b] = sum(v) / len(v)
        self.tree_counts = [{}, {}, {}, {}]
        self.env_counts = {}
        self.setup_env_n = {}
        for o, s, c in rows:
            self._add_counts(o, s, c)
        # EB alpha per level against the cavity prior of the parent (parent mean without the child's counts)
        for lvl in range(4):
            groups = []
            for kk, a in self.tree_counts[lvl].items():
                groups.append((self._std(a), self._cavity_prior(kk, lvl)))
            self.alpha_tree[lvl] = hier.eb_alpha(groups)
        fam_mean = {kk[0]: self._post_level(kk, 0) for kk in self.tree_counts[0]}
        self.alpha_env = hier.eb_alpha((self._std(a), fam_mean.get(k[0], self.marg)) for k, a in self.env_counts.items())

    def _add_counts(self, o: dict[str, Any], s: kbm.Setup, c: cx.Ctx) -> None:
        self.setup_env_n[(s.setup_id, c.env)] = self.setup_env_n.get((s.setup_id, c.env), 0) + 1
        b = oc.IDX[o["bucket"]]
        cell = self.cell_dist(cx.dist_cell(c.yardline, c.down))
        w = self.marg[b] / max(1e-9, cell[b])            # situation-standardised count
        for lvl, kk in enumerate(s.keys):
            a = self.tree_counts[lvl].setdefault(kk, [0.0] * (oc.NB + 2))
            a[b] += w
            a[oc.NB] += 1          # raw n
            a[oc.NB + 1] += w      # weighted mass
        a = self.env_counts.setdefault((s.family, c.env), [0.0] * (oc.NB + 2))
        a[b] += w
        a[oc.NB] += 1
        a[oc.NB + 1] += w

    def _parent_key(self, kk: Any, lvl: int) -> Any:
        if lvl < 3:
            return kk[:-1]
        return self.kb.get(kk[0]).keys[2]

    @staticmethod
    def _std(a: Sequence[float] | None) -> list[float]:
        if not a:
            return [0.0] * oc.NB
        n, m = a[oc.NB], a[oc.NB + 1]
        f = n / m if m > 0 else 0.0
        return [x * f for x in a[:oc.NB]]

    def _cavity_prior(self, kk: Any, lvl: int) -> list[float]:
        """Prior mean for node kk: its parent's posterior mean computed without kk's own counts."""
        if lvl == 0:
            return self.marg
        pk = self._parent_key(kk, lvl)
        par_prior = self._cavity_prior(pk, lvl - 1)
        pc = self._std(self.tree_counts[lvl - 1].get(pk))
        cc = self._std(self.tree_counts[lvl].get(kk))
        rest = [max(0.0, a - b) for a, b in zip(pc, cc)]
        return hier.post_mean(rest, par_prior, self.alpha_tree[lvl - 1])

    def _post_level(self, kk: Any, lvl: int) -> list[float]:
        return hier.post_mean(self._std(self.tree_counts[lvl].get(kk)), self._cavity_prior(kk, lvl), self.alpha_tree[lvl])

    # ------------------------------------------------------------------ incremental update
    def update(self, o: dict[str, Any]) -> bool:
        """Add one executed snap. Returns False when the snap cannot be used (unknown setup / no label)."""
        rows = self._rows([o])
        if not rows:
            return False
        o, s, c = rows[0]
        y = float(o["success"])
        z = _logit(self.p_global)
        for lv in self.base_levels:
            kk = lv.key(s, c)
            if kk is not None:
                z += lv.add(kk, y, z)
        q = _sig(z)
        self.tree.add(s.setup_id, c.env, y - q, q * (1 - q))
        z += self.tree.effect(s, c.env)[0]
        for lv in self.tail_levels:
            kk = lv.key(s, c)
            if kk is not None:
                z += lv.add(kk, y, z)
        self.n += 1
        if o.get("bucket"):
            self.cell_counts.setdefault(cx.dist_cell(c.yardline, c.down), [0.0] * oc.NB)[oc.IDX[o["bucket"]]] += 1
            self._cell_cache.clear()
            self._add_counts(o, s, c)
            self._tree_cache.clear()
        return True

    # ------------------------------------------------------------------ prediction
    def cell_dist(self, cell: str) -> list[float]:
        d = self._cell_cache.get(cell)
        if d is None:
            d = hier.post_mean(self.cell_counts.get(cell, [0.0] * oc.NB), self.marg, self.alpha_cell)
            self._cell_cache[cell] = d
        return d

    def tree_dist(self, s: kbm.Setup, env: str) -> tuple[list[float], float]:
        ck = (s.setup_id, env)
        hit = self._tree_cache.get(ck)
        if hit is not None:
            return hit
        par = self._post_level(s.keys[3], 3)
        a = self.tree_counts[3].get(s.keys[3])
        conc = self.alpha_tree[3] + (a[oc.NB] if a else 0.0)
        fam_mean = self._post_level(s.keys[0], 0)
        e = self.env_counts.get((s.family, env))
        if e:
            envm = hier.post_mean(self._std(e), fam_mean, self.alpha_env)
            par = [p * x / max(1e-9, f) for p, x, f in zip(par, envm, fam_mean)]
            zz = sum(par)
            par = [p / zz for p in par]
        self._tree_cache[ck] = (par, conc)
        return par, conc

    def success(self, s: kbm.Setup, c: cx.Ctx) -> tuple[float, float, dict[str, Any]]:
        z = _logit(self.p_global)
        var = 0.0
        parts: dict[str, Any] = {"global": round(self.p_global, 4)}
        for lv in self.base_levels:
            kk = lv.key(s, c)
            if kk is not None:
                e_, _ = lv.effect(kk)
                z += e_
                var += lv.var(kk)
                parts[lv.name] = round(e_, 4)
        m, v = self.tree.effect(s, c.env)
        z += m
        var += v
        parts["play_tree"] = round(m, 4)
        for lv in self.tail_levels:
            kk = lv.key(s, c)
            if kk is not None:
                e_, _ = lv.effect(kk)
                z += e_
                var += lv.var(kk)
                parts[lv.name] = round(e_, 4)
        p = min(P_MAX, max(P_MIN, _sig(z)))
        return p, p * (1 - p) * math.sqrt(var), parts

    def distribution(self, s: kbm.Setup, c: cx.Ctx) -> tuple[list[float], float]:
        tree, conc = self.tree_dist(s, c.env)
        cell = self.cell_dist(cx.dist_cell(c.yardline, c.down))
        d = [t * ce / max(1e-9, m) for t, ce, m in zip(tree, cell, self.marg)]
        z = sum(d)
        # robustness floor: never treat an outcome as impossible because a small tree never saw it
        d = [(1 - DIST_FLOOR) * x / z + DIST_FLOOR * ce for x, ce in zip(d, cell)]
        if s.family == "run":
            d[oc.IDX["sack"]] *= 0.25        # designed runs: sacks are rare by construction (soft, not zero)
        z = sum(d)
        return [x / z for x in d], conc

    def predict(self, setup_id: str, c: cx.Ctx) -> Pred:
        s = self.kb.get(setup_id)
        if s is None:
            raise KeyError(f"{setup_id} is not a setup in the committed book")
        p, sd, parts = self.success(s, c)
        dist, conc = self.distribution(s, c)
        down = int(c.down or 1)
        dist_to = int(c.distance or 10)
        yl = int(c.yardline if c.yardline is not None else 25)
        vals = [oc.bucket_epa(down, dist_to, yl, b, self.yards_by_bucket) for b in oc.BUCKETS]
        e_epa = sum(pi * v for pi, v in zip(dist, vals))
        var_epa = max(0.0, sum(pi * v * v for pi, v in zip(dist, vals)) - e_epa ** 2) / (conc + 1.0)
        conv = CONV_W_LATE if down >= 3 else CONV_W_EARLY
        u = e_epa + conv * p
        state = cx.late_state(c)
        if state == "protect":
            u -= PROTECT_TO * dist[oc.IDX["turnover"]] + PROTECT_SACK * dist[oc.IDX["sack"]] + PROTECT_NEG * dist[oc.IDX["negative"]]
        elif state == "chase":
            u += CHASE_BIG * (dist[oc.IDX["long"]] + dist[oc.IDX["explosive"]] + dist[oc.IDX["td"]])
        sd_u = math.sqrt(conv * conv * sd * sd + var_epa)
        a = self.tree_counts[3].get(s.keys[3])
        n_setup = int(a[oc.NB]) if a else 0
        n_env = int(self.setup_env_n.get((s.setup_id, c.env), 0))
        parts["late_state"] = state
        return Pred(setup_id, p, sd, tuple(dist), conc, e_epa, math.sqrt(var_epa), u, sd_u, n_setup, n_env, parts)

    def rank(self, candidates: Iterable[str], c: cx.Ctx) -> list[Pred]:
        out = [self.predict(sid, c) for sid in candidates if sid in self.kb.setups]
        out.sort(key=lambda p: (-p.utility, p.setup_id))
        return out

    def node_effect(self, level: str, key: tuple) -> tuple[float, float, int] | None:
        """(posterior logit mean, sd, n) of a tree node, e.g. node_effect('formation', ('pass', 'Gun Bunch'))."""
        nd = (level,) + tuple(key)
        post = self.tree.node(nd)
        if post is None:
            return None
        n = 0
        for lk, (_, cnt, _) in self.tree.leaf.items():
            s = self.kb.get(lk[1])
            if nd in node_path(s, lk[2]):
                n += int(cnt)
        return post[0], math.sqrt(post[1]), n

    def hyper(self) -> dict[str, Any]:
        return {"n": self.n, "p_global": round(self.p_global, 4),
                "k_crossed": {lv.name: round(lv.k, 1) for lv in self.levels},
                "k_tree": {k: round(v, 1) for k, v in self.tree.k.items()},
                "alpha_cell": self.alpha_cell, "alpha_tree": dict(zip(("family", "formation", "play", "setup"), self.alpha_tree)),
                "alpha_env": self.alpha_env, "yards_by_bucket": {k: round(v, 2) for k, v in self.yards_by_bucket.items()}}
