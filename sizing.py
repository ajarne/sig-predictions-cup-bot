"""
sizing.py - fractional-Kelly sizing for binary bets that share races and a national swing.

Model: in each simulated election every race has one winner drawn from its fair values. A common national
swing z ~ N(0, 1) moves every race's Democratic-vs-Republican log-odds by beta * z, so races move together the
way they do on a real election night. Each race's starting log-odds are calibrated so that, averaged over the
swing, every party still wins exactly as often as its fair value says (a plain shift would pull every
probability toward 0.5).

Sizing: choose how much more to stake on each candidate bet so as to maximise expected CRRA utility of final
wealth with risk aversion gamma = 1 / k (k = Kelly fraction, e.g. 0.10 -> gamma 10), counting what is already
held, with a cash budget, a cap per race and a cap per bet. All amounts are fractions of current equity.

The random draws are fixed per race (seeded by the race key), so re-running with slightly different prices gives
nearly the same answer instead of jittering from one cycle to the next.
"""

import zlib

import numpy as np
from scipy.optimize import minimize

BETA_RACE = 0.5      # national swing, log-odds per standard deviation, single races
BETA_CONTROL = 0.8   # chamber control


class Scenarios:
    def __init__(self, n=20000, seed=2026):
        self.n = n
        self.seed = seed
        self.z = np.random.default_rng(seed).standard_normal(n)
        self._u = {}

    def uniforms(self, key):
        u = self._u.get(key)
        if u is None:
            h = zlib.crc32(repr(key).encode("utf-8"))
            u = self._u[key] = np.random.default_rng([self.seed, h]).random(self.n)
        return u

    def calibrated_logit(self, s, beta):
        """L such that the average over the swing of sigmoid(L + beta z) equals s."""
        s = min(max(s, 1e-6), 1 - 1e-6)
        L = np.log(s / (1 - s)) * np.sqrt(1 + np.pi * beta ** 2 / 8)
        for _ in range(50):
            q = 1.0 / (1.0 + np.exp(-(L + beta * self.z)))
            err = q.mean() - s
            if abs(err) < 1e-9:
                break
            L -= err / max(1e-12, (q * (1 - q)).mean())
        return L

    def winners(self, key, names, probs, beta):
        """names: parties in the race; probs: their win probabilities (any shortfall from 1 = someone else).
        Returns an int array: index into names, or len(names) when someone else wins."""
        p = np.clip(np.asarray(probs, float), 0.0, 1.0)
        tot = p.sum()
        if tot > 1.0:
            p = p / tot
        other = max(0.0, 1.0 - p.sum())
        probs_s = np.tile(np.append(p, other), (self.n, 1))
        if "D" in names and "R" in names and beta > 0:
            d, r = names.index("D"), names.index("R")
            pair = p[d] + p[r]
            if pair > 0:
                L = self.calibrated_logit(p[d] / pair, beta)
                s = 1.0 / (1.0 + np.exp(-(L + beta * self.z)))
                probs_s[:, d], probs_s[:, r] = s * pair, (1 - s) * pair
        u = self.uniforms(key)[:, None]
        return (u > np.cumsum(probs_s, axis=1)).sum(axis=1).astype(np.int16)


def utility_parts(gamma):
    if abs(gamma - 1.0) < 1e-9:
        return (lambda w: -np.mean(np.log(w))), (lambda w: 1.0 / w)
    return (lambda w: -np.mean(w ** (1.0 - gamma)) / (1.0 - gamma)), (lambda w: w ** -gamma)


def project(x, groups, group_caps, bet_caps, budget):
    """Push a solution back inside the per-bet caps, the per-race caps and the budget."""
    x = np.clip(x, 0.0, bet_caps)
    for idx, cap in zip(groups, group_caps):
        s = x[idx].sum()
        if s > cap > 0:
            x[idx] *= cap / s
        elif s > 0 and cap <= 0:
            x[idx] = 0.0
    if x.sum() > budget:
        x *= budget / x.sum() if budget > 0 else 0.0
    return x


def optimise(base, wins, costs, groups, group_caps, bet_caps, budget, gamma):
    """base: (n,) wealth per scenario from cash + holdings (fractions of equity).
    wins: (n, m) bool, bet j pays 1 per contract in scenario s.  costs: (m,) price per contract.
    groups: list of index arrays (bets in one race); group_caps: extra stake allowed per group.
    bet_caps: (m,) max stake per bet; budget: max total extra stake.
    Returns (stakes (m,), scipy result or None). A failed solve stakes nothing."""
    m = len(costs)
    if m == 0 or budget <= 1e-6:
        return np.zeros(m), None
    n = len(base)
    R = wins / np.asarray(costs, float)[None, :] - 1.0  # return per unit staked
    f_u, marg = utility_parts(gamma)
    scale = abs(f_u(np.maximum(base, 1e-9))) or 1.0  # keeps the objective near 1 so the solver's tolerances fit

    def neg_u(x):
        return f_u(np.maximum(base + R @ x, 1e-9)) / scale

    def grad(x):
        return -(marg(np.maximum(base + R @ x, 1e-9)) @ R) / n / scale

    bet_caps = np.clip(np.minimum(np.asarray(bet_caps, float), budget), 0.0, None)
    group_caps = [max(0.0, c) for c in group_caps]
    cons = [{"type": "ineq", "fun": lambda x: budget - x.sum(), "jac": lambda x: -np.ones(m)}]
    for idx, cap in zip(groups, group_caps):
        a = np.zeros(m)
        a[idx] = 1.0
        cons.append({"type": "ineq", "fun": lambda x, a=a, cap=cap: cap - a @ x, "jac": lambda x, a=a: -a})
    res = minimize(neg_u, np.zeros(m), jac=grad, bounds=list(zip(np.zeros(m), bet_caps)),
                   constraints=cons, method="SLSQP", options={"maxiter": 500, "ftol": 1e-10})
    if not res.success:
        return np.zeros(m), res
    return project(np.asarray(res.x, float), groups, group_caps, bet_caps, budget), res
