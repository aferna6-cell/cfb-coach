"""Empirical-Bayes shrinkage primitives.

Normal-normal level (success residuals). The engine uses map_k (type-II likelihood + log-normal hyper-prior);
mom_k is the plain method-of-moments estimator kept as a reference. For groups g with n_g residuals r (each residual has sampling
variance sigma2 ~ p(1-p)), the group effect theta_g ~ N(0, tau2). The one-way ANOVA (method-of-moments)
estimator gives tau2; the shrinkage constant is k = sigma2 / tau2 and the posterior is
    E[theta_g | r] = sum(r_g) / (n_g + k),   Var[theta_g | r] = sigma2 / (n_g + k).
An unseen group has prior variance tau2 = sigma2 / k.

Dirichlet level (outcome buckets). Child distribution pi_g ~ Dirichlet(alpha * parent_g). alpha is chosen on a
grid by maximising the Dirichlet-multinomial marginal likelihood of all groups (type-II maximum likelihood).
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

K_MIN, K_MAX = 3.0, 400.0
ALPHA_GRID = (1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0, 50.0, 80.0, 130.0, 200.0, 400.0)


def mom_k(groups: Iterable[tuple[float, int]], sigma2: float, *, k_min: float = K_MIN, k_max: float = K_MAX) -> tuple[float, float]:
    """(k, tau2) from (sum_of_residuals, n) per group. Groups with n == 0 are ignored."""
    gs = [(s, n) for s, n in groups if n > 0]
    if len(gs) < 2 or sigma2 <= 0:
        return k_max, sigma2 / k_max
    N = sum(n for _, n in gs)
    mbar = sum(s for s, _ in gs) / N
    between = sum(n * (s / n - mbar) ** 2 for s, n in gs)
    denom = N - sum(n * n for _, n in gs) / N
    if denom <= 0:
        return k_max, sigma2 / k_max
    tau2 = max(0.0, (between - (len(gs) - 1) * sigma2) / denom)
    if tau2 <= 0:
        return k_max, sigma2 / k_max
    k = min(k_max, max(k_min, sigma2 / tau2))
    return k, sigma2 / k


K_GRID = tuple(round(3.0 * (400.0 / 3.0) ** (i / 39), 3) for i in range(40))   # geometric 3 .. 400


def map_k(groups: Iterable[tuple[float, int]], sigma2: float, *, k0: float = 25.0, log_sd: float = 1.0,
          k_min: float = K_MIN, k_max: float = K_MAX) -> tuple[float, float]:
    """(k, tau2) by maximum a posteriori type-II likelihood: group means m_g ~ N(0, sigma2/n_g + tau2),
    with a log-normal hyper-prior log k ~ N(log k0, log_sd^2). The hyper-prior keeps k stable when there are
    few groups (method of moments swings between 3 and 400 on the first games); with many groups the
    likelihood dominates."""
    gs = [(s / n, n) for s, n in groups if n > 0]
    best_k, best = k0, -math.inf
    for k in K_GRID:
        if k < k_min or k > k_max:
            continue
        tau2 = sigma2 / k
        ll = -0.5 * ((math.log(k) - math.log(k0)) / log_sd) ** 2
        for m, n in gs:
            v = sigma2 / n + tau2
            ll += -0.5 * math.log(v) - 0.5 * m * m / v
        if ll > best:
            best_k, best = k, ll
    return best_k, sigma2 / best_k


def map_lambda(groups: Iterable[tuple[float, float]], wbar: float, *, k0: float = 25.0, log_sd: float = 1.0,
               k_min: float = K_MIN, k_max: float = K_MAX) -> tuple[float, float]:
    """Logit-scale random effect (one-step penalised quasi-likelihood). Each group carries (sum r, sum w) with
    r = y - p and w = p(1-p) at the current prediction; its logit effect has the normal approximation
    m_g = sum r / sum w with variance 1 / sum w. Random effect eta_g ~ N(0, 1/lambda). lambda is the MAP type-II
    estimate with log k ~ N(log k0, log_sd^2) where k = lambda / wbar is the shrinkage in 'equivalent snaps'.
    Returns (lambda, k)."""
    gs = [(s / w, 1.0 / w) for s, w in groups if w > 0]
    best_k, best = k0, -math.inf
    for k in K_GRID:
        if k < k_min or k > k_max:
            continue
        tau2 = 1.0 / (k * wbar)
        ll = -0.5 * ((math.log(k) - math.log(k0)) / log_sd) ** 2
        for m, v in gs:
            ll += -0.5 * math.log(v + tau2) - 0.5 * m * m / (v + tau2)
        if ll > best:
            best_k, best = k, ll
    return best_k * wbar, best_k


def dm_loglik(counts: Sequence[float], parent: Sequence[float], alpha: float) -> float:
    n = sum(counts)
    out = math.lgamma(alpha) - math.lgamma(alpha + n)
    for c, p in zip(counts, parent):
        a = max(1e-9, alpha * p)
        out += math.lgamma(a + c) - math.lgamma(a)
    return out


def eb_alpha(groups: Iterable[tuple[Sequence[float], Sequence[float]]], grid: Sequence[float] = ALPHA_GRID) -> float:
    """alpha maximising sum_g DM(counts_g | alpha * parent_g)."""
    gs = [(c, p) for c, p in groups if sum(c) > 0]
    if not gs:
        return grid[len(grid) // 2]
    best, best_ll = grid[0], -math.inf
    for a in grid:
        ll = sum(dm_loglik(c, p, a) for c, p in gs)
        if ll > best_ll:
            best, best_ll = a, ll
    return best


def post_mean(counts: Sequence[float], parent: Sequence[float], alpha: float) -> list[float]:
    n = sum(counts)
    return [(c + alpha * p) / (n + alpha) for c, p in zip(counts, parent)]
