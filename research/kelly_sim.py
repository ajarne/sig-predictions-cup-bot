#!/usr/bin/env python3
"""
research/kelly_sim.py - how the money paths change with the Kelly fraction (25%, 15%, 10%).

Assumes the Kalshi/Polymarket fair values are the true probabilities and SIG's prices (best bid/ask from the
latest research snapshot, one tick worse for slippage) are what we pay.

1. Candidates: in every race, buying YES or NO on each party where the edge is at least --min-edge.
2. Outcomes: --scenarios simulated elections. One winner per race from the fair values; a national swing moves
   every race's Democratic share on the log-odds scale (beta 0.5 for single races, 0.8 for chamber control).
3. Sizing per Kelly fraction k: maximise expected CRRA utility with risk aversion 1/k (fractional Kelly for a
   portfolio), with at most --invest of the bankroll staked and at most --race-cap in any one race.
4. Paths: election night with each race settling at its state's poll close plus a delay that grows with how
   close it is; the bankroll path counts settled races at their payout and open ones at cost.

Prints a table and writes kelly_sim.json (summary + path percentiles) next to the inputs.
Run:  python3 research/kelly_sim.py [--fractions 0.25,0.15,0.10]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "data" / "research" / "latest"
TICK = 0.005
# poll close, hours after 19:00 ET on 3 November (where a state has two closes, the later one)
CLOSE = {"GA": 0, "IN": 0, "KY": 0, "SC": 0, "VT": 0, "VA": 0, "NC": .5, "OH": .5, "WV": .5,
         "AL": 1, "CT": 1, "DE": 1, "FL": 1, "IL": 1, "ME": 1, "MD": 1, "MA": 1, "MS": 1, "MO": 1, "NH": 1,
         "NJ": 1, "OK": 1, "PA": 1, "RI": 1, "TN": 1, "TX": 2, "KS": 2, "MI": 2, "SD": 2, "AR": 1.5,
         "AZ": 2, "CO": 2, "LA": 2, "MN": 2, "NE": 2, "NM": 2, "NY": 2, "WI": 2, "WY": 2, "IA": 2, "ND": 2,
         "MT": 3, "NV": 3, "UT": 3, "ID": 4, "CA": 4, "OR": 4, "WA": 4, "HI": 5, "AK": 6, "US": 99}
LATE = 99  # not called on election night: settles at the end (tournament close, noon ET 4 November)


def load_races():
    return json.loads((BASE / "kelly_inputs.json").read_text())


def build(races, min_edge):
    cands, race_probs, timing, betas = [], [], [], []
    for ri, r in enumerate(races):
        parties = r["parties"]
        names = sorted(parties)
        fv = np.array([parties[p]["fv"] for p in names], float)
        tot = fv.sum()
        if 0.97 <= tot <= 1.03:
            fv = fv / tot
            other = 0.0
        else:
            fv = fv / max(tot, 1.0)
            other = max(0.0, 1 - fv.sum())
        race_probs.append((names, fv, other))
        lead = max(fv.max(), other)
        delay = 0 if lead >= .95 else 1 if lead >= .85 else 2.5 if lead >= .70 else LATE
        timing.append(min(LATE, CLOSE.get(r.get("state"), 2) + delay))
        betas.append(0.8 if r.get("office") == "control" else 0.5)
        for pi, p in enumerate(names):
            q = parties[p]
            if q.get("ask") is not None:
                c = q["ask"] + TICK
                if c < 1 and fv[pi] - c >= min_edge:
                    cands.append({"race": ri, "name": r["race"], "bet": "Yes on %s" % p, "party": pi, "yes": True,
                                  "cost": c, "p": fv[pi]})
            if q.get("bid") is not None:
                c = 1 - q["bid"] + TICK
                if c < 1 and (1 - fv[pi]) - c >= min_edge:
                    cands.append({"race": ri, "name": r["race"], "bet": "No on %s" % p, "party": pi, "yes": False,
                                  "cost": c, "p": 1 - fv[pi]})
    return cands, race_probs, np.array(timing), np.array(betas)


def simulate(race_probs, betas, n, rng):
    """winner index per race per scenario (len(names) = 'other')"""
    z = rng.standard_normal(n)
    winners = np.zeros((n, len(race_probs)), dtype=np.int16)
    for ri, (names, fv, other) in enumerate(race_probs):
        probs = np.tile(np.append(fv, other), (n, 1))
        if "D" in names and "R" in names:
            d, rr = names.index("D"), names.index("R")
            pair = probs[:, d] + probs[:, rr]
            s = np.clip(probs[:, d] / np.where(pair > 0, pair, 1), 1e-6, 1 - 1e-6)
            s = 1 / (1 + np.exp(-(np.log(s / (1 - s)) + betas[ri] * z)))
            probs[:, d], probs[:, rr] = s * pair, (1 - s) * pair
        u = rng.random(n)[:, None]
        winners[:, ri] = (u > np.cumsum(probs, axis=1)).sum(axis=1)
    return winners


def payoff_matrix(cands, winners):
    """scenario x candidate: 1/cost when the bet wins (return per unit staked + 1), else 0"""
    m = np.zeros((winners.shape[0], len(cands)))
    for j, c in enumerate(cands):
        w = winners[:, c["race"]] == c["party"]
        m[:, j] = np.where(w if c["yes"] else ~w, 1.0 / c["cost"], 0.0)
    return m


def optimise(M, cands, gamma, invest, race_cap):
    n_c = len(cands)

    def wealth(x):
        return 1.0 - x.sum() + M @ x

    def neg_u(x):
        w = np.maximum(wealth(x), 1e-9)
        return -np.mean(w ** (1 - gamma)) / (1 - gamma)

    def grad(x):
        w = np.maximum(wealth(x), 1e-9)
        return -((w ** -gamma) @ (M - 1.0)) / len(w)

    cons = [{"type": "ineq", "fun": lambda x: invest - x.sum(), "jac": lambda x: -np.ones(n_c)}]
    races = sorted({c["race"] for c in cands})
    for ri in races:
        idx = np.array([j for j, c in enumerate(cands) if c["race"] == ri])
        a = np.zeros(n_c)
        a[idx] = 1.0
        cons.append({"type": "ineq", "fun": lambda x, a=a: race_cap - a @ x, "jac": lambda x, a=a: -a})
    x0 = np.full(n_c, min(invest / n_c, race_cap / 3))
    res = minimize(neg_u, x0, jac=grad, bounds=[(0, race_cap)] * n_c, constraints=cons, method="SLSQP",
                   options={"maxiter": 500, "ftol": 1e-12})
    return np.clip(res.x, 0, None), res


def desired_scale(M, x, gamma):
    """If borrowing were allowed: how far this mix would be scaled up (1 = as invested)."""
    r = M @ x - x.sum()

    def f(lam):
        w = 1 + lam * r
        if w.min() <= 0:
            return 1e9
        return -np.mean(w ** (1 - gamma)) / (1 - gamma)
    hi = 0.999 / max(1e-12, -r.min()) if r.min() < 0 else 100
    return minimize_scalar(f, bounds=(0, hi), method="bounded").x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fractions", default="0.25,0.15,0.10")
    ap.add_argument("--scenarios", type=int, default=20000)
    ap.add_argument("--min-edge", type=float, default=0.03)
    ap.add_argument("--invest", type=float, default=0.90, help="max share of the bankroll staked")
    ap.add_argument("--race-cap", type=float, default=0.15, help="max share of the bankroll in one race")
    ap.add_argument("--bankroll", type=float, default=100000)
    args = ap.parse_args()
    rng = np.random.default_rng(2026)
    races = load_races()
    cands, race_probs, timing, betas = build(races, args.min_edge)
    print("%d races, %d candidate bets with %.0fc+ edge after one tick of slippage" % (len(races), len(cands), 100 * args.min_edge))
    winners = simulate(race_probs, betas, args.scenarios, rng)
    M = payoff_matrix(cands, winners)
    times = sorted(set([0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, LATE]))
    B = args.bankroll
    out = {"times": times, "fractions": {}}
    for k in [float(v) for v in args.fractions.split(",")]:
        gamma = 1 / k
        x, res = optimise(M, cands, gamma, args.invest, args.race_cap)
        pnl = (M @ x - x.sum()) * B
        sd = pnl.std()
        # election-night path: settled races at payout, open ones at cost
        race_of = np.array([c["race"] for c in cands])
        paths = []
        for t in times:
            settled = timing[race_of] <= t
            paths.append(((M[:, settled] @ x[settled]) - x[settled].sum()) * B)
        paths = np.array(paths)  # time x scenario
        low = paths.min(axis=0)
        held = [(cands[j], x[j]) for j in np.argsort(-x) if x[j] * B >= 100]
        summ = {
            "k": k, "invested": float(x.sum() * B), "positions": len(held),
            "races": len({c["race"] for c, _ in held}),
            "mean": float(pnl.mean()), "median": float(np.median(pnl)), "sd": float(sd),
            "sharpe": float(pnl.mean() / sd) if sd else None,
            "p_loss": float((pnl < 0).mean()), "p5": float(np.percentile(pnl, 5)), "p1": float(np.percentile(pnl, 1)),
            "p95": float(np.percentile(pnl, 95)), "max": float(pnl.max()),
            "log_growth": float(np.mean(np.log1p(pnl / B))),
            "night_low_median": float(np.median(low)), "night_low_p5": float(np.percentile(low, 5)),
            "desired_scale_if_borrowing": float(desired_scale(M, x, gamma)),
            "solver": str(res.message)[:60],
            "paths": {q: [float(np.percentile(paths[i], q)) for i in range(len(times))] for q in (5, 25, 50, 75, 95)},
            "top": [{"race": c["name"], "bet": c["bet"], "cost": round(c["cost"], 3), "p": round(float(c["p"]), 3),
                     "stake": round(float(s * B))} for c, s in held[:12]],
        }
        out["fractions"][str(k)] = summ
        print("\n== %.0f%% Kelly: invested %s in %d positions over %d races (solver: %s)" % (
            100 * k, "{:,.0f}".format(summ["invested"]), summ["positions"], summ["races"], summ["solver"]))
        print("   expected {mean:+,.0f}  median {median:+,.0f}  sd {sd:,.0f}  Sharpe {sharpe:.2f}  chance of loss {pl:.1f}%  "
              "5% worst {p5:+,.0f}  1% worst {p1:+,.0f}  best {mx:+,.0f}".format(
                  mean=summ["mean"], median=summ["median"], sd=summ["sd"], sharpe=summ["sharpe"], pl=100 * summ["p_loss"],
                  p5=summ["p5"], p1=summ["p1"], mx=summ["max"]))
        print("   lowest point during election night: median {a:+,.0f}, 5% worst {b:+,.0f}; "
              "would scale this mix x{c:.1f} if it could borrow".format(
                  a=summ["night_low_median"], b=summ["night_low_p5"], c=summ["desired_scale_if_borrowing"]))
        for c, s in held[:8]:
            print("     %-26s %-16s cost %.3f  win %.1f%%  stake %8s" % (c["name"][:26], c["bet"], c["cost"], 100 * c["p"], "{:,.0f}".format(s * B)))
    (BASE / "kelly_sim.json").write_text(json.dumps(out))
    print("\nsaved %s" % (BASE / "kelly_sim.json"))


if __name__ == "__main__":
    main()
