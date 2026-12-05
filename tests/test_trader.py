#!/usr/bin/env python3
"""
tests/test_trader.py - offline tests for trader.py and sizing.py (no network: fake venues and a fake SIG exchange).

Run:  python3 tests/test_trader.py      prints PASS/FAIL per check; exit code 1 if anything fails.

1. planning: the paper portfolio builds within the reserve and race caps; exits sell overpriced holdings.
2. safeguards: fair-value rescaling, venue outages, the national-swing calibration, optimiser caps,
   buy sizing within the stake, the checks on the exchange's replies, the price grid.
3. live loop against a fake exchange: one small trial order per kind, full build-up, caps, no churn, exits,
   stop on a mismatched reply, cancel-and-skip after a resting order.
"""
import copy
import sys
import threading
import time
import urllib.request
from collections import deque
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

import sig_discover  # noqa: E402
import sizing  # noqa: E402
import trader  # noqa: E402
from sizing import Scenarios  # noqa: E402
from trader import Bet, Market  # noqa: E402

# race: (office, state, parties {P: (fv, bid, ask)})
RACES = {
    "Colorado Senate": ("senate", "CO", {"R": (0.0075, 0.10, 0.105), "D": (0.9838, 0.92, 0.925)}),
    "Idaho Senate": ("senate", "ID", {"R": (0.9463, 0.935, 0.94), "D": (0.0023, 0.065, 0.075)}),
    "Rhode Island Senate": ("senate", "RI", {"R": (0.0159, 0.155, 0.16), "D": (0.98, 0.855, 0.86)}),
    "Rhode Island Governor": ("governor", "RI", {"R": (0.0224, 0.11, 0.115), "D": (0.9638, 0.90, 0.905),
                                                "I": (0.0215, 0.105, 0.11)}),
    "Montana Senate": ("senate", "MT", {"I": (0.0705, 0.065, 0.075), "R": (0.9247, 0.92, 0.925),
                                        "D": (0.0066, 0.06, 0.065)}),
    "Florida Senate": ("senate", "FL", {"R": (0.9101, 0.80, 0.81), "D": (0.0932, 0.205, 0.21)}),
    "Delaware Senate": ("senate", "DE", {"R": (0.0207, 0.085, 0.09), "D": (0.9798, 0.925, 0.935)}),
    "Alaska Senate": ("senate", "AK", {"R": (0.265, 0.325, 0.33), "D": (0.74, 0.69, 0.695)}),
    "Texas Senate": ("senate", "TX", {"R": (0.355, 0.39, 0.395), "D": (0.6425, 0.61, 0.615)}),
    "Kansas Senate": ("senate", "KS", {"R": (0.625, 0.595, 0.60), "D": (0.375, 0.425, 0.43)}),
    "Georgia Governor": ("governor", "GA", {"R": (0.5417, 0.545, 0.55), "D": (0.4572, 0.445, 0.45)}),
    "New York Governor": ("governor", "NY", {"R": (0.0514, 0.095, 0.10), "D": (0.9527, 0.87, 0.875)}),
    "Tennessee Senate": ("senate", "TN", {"R": (0.9387, 0.895, 0.90), "D": (0.053, 0.13, 0.135)}),
    "U.S. Senate": ("senate_control", "US", {"R": (0.3681, 0.455, 0.46), "D": (0.6312, 0.555, 0.56)}),
    "U.S. House": ("house_control", "US", {"R": (0.0963, 0.13, 0.135), "D": (0.9042, 0.88, 0.885)}),
    "Maine Senate": ("senate", "ME", {"R": (0.432, 0.43, 0.435), "D": (0.5778, 0.575, 0.58)}),
}


class FakeSig:
    def __init__(self, prices):
        self.prices_ = prices
        self.reads = 0

    def book(self, xid):
        self.reads += 1
        pr = self.prices_[xid]
        bids = [(round(pr["bid"] - i * 0.005, 3), 68000.0 if i else 3000.0) for i in range(6) if pr["bid"] - i * 0.005 > 0]
        asks = [(round(pr["ask"] + i * 0.005, 3), 68000.0 if i else 3000.0) for i in range(6) if pr["ask"] + i * 0.005 < 1]
        return bids, asks


def build():
    markets, fv, prices = [], {}, {}
    i = 1000
    for name, (office, st, parties) in RACES.items():
        key = (office, st, "", False)
        for p, (f, b, a) in parties.items():
            i += 1
            m = trader.Market(xid=str(i), mid=str(i), title="Will the %s win the %s?" % (p, name), race=key,
                              race_name=name, party=p, control=office.endswith("_control"))
            markets.append(m)
            fv[m.xid] = {"raw": f, "fv": f, "k": f, "p": f, "wk": 0.5, "ok": True, "why": ""}
            prices[m.xid] = {"bid": b, "ask": a, "last": (a + b) / 2}
    # normalise like FairValues.refresh
    races = defaultdict(list)
    for m in markets:
        races[m.race].append(m)
    for ms in races.values():
        tot = sum(fv[m.xid]["raw"] for m in ms)
        for m in ms:
            fv[m.xid]["fv"] = fv[m.xid]["raw"] / tot if tot >= 0.97 else fv[m.xid]["raw"]
    return markets, fv, prices


class A:
    kelly = 0.10; reserve = 0.20; news_reserve = 0.10; race_cap = 0.15; min_edge = 0.03; exit_edge = 0.005
    max_edge = 0.20; min_order = 250.0; max_order = 0.0; max_spend = 20000.0; max_orders = 25; expire = 30
    live = False; plan_only = False; dry_run = False; trial_stake = 1000.0
    news_move = 0.03; news_confirm = 10.0; news_cooldown = 300.0; news_per_min = 6; news_max_order = 0.0
    news_take = 0.01; news_min_gain = 0.01; news_retry = 3.0; sig_patience = 8.0; tick = 1.0
    dip_move = 0.03; dip_edge = 0.05; no_dips = False; pot_kelly = 0.5
    no_swaps = False; swap_margin = 0.05; swap_max = 15000.0; swap_day_max = 40000.0; swap_every = 0.0
    swap_cooldown = 6 * 3600.0; swap_wait = 1800.0



RESULTS = []


def check(cond, msg):
    RESULTS.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + msg)

def suite_planning():
    tmp = Path(tempfile.mkdtemp())
    trader.PAPER_FILE = tmp / "paper.json"
    trader.TRADER_DIR = tmp
    markets, fv, prices = build()
    ctx = trader.Ctx()
    ctx.args = A()
    ctx.markets = markets
    ctx.by_xid = {m.xid: m for m in markets}
    ctx.members = defaultdict(list)
    for m in markets:
        ctx.members[m.race].append(m)
    ctx.scen = Scenarios(20000)
    ctx.sig = FakeSig(prices)
    paper = trader.Paper(100000.0)
    prev = {x: r["fv"] for x, r in fv.items()}
    for cyc in range(8):
        exits, picks, target, info = trader.make_plan(ctx, fv, prev, prices, paper.cash, dict(paper.holdings),
                                                      dict(paper.cost), None)
        send = [b for b in exits + picks if trader.size_against_book(ctx.sig, b) > 0]
        print("cycle %d: equity %.0f cash %.0f candidates %d target %.0f (+%.0f) solver %s; orders %d spend %.0f" % (
            cyc, info["equity"], info["cash"], info["candidates"], info["target_stake"], info["target_ev"],
            info["solver"], len(send), sum(b.fill_cash for b in send)))
        for b in send:
            print("   ", trader.describe(b))
        trader.execute_paper(paper, send)
    print("\nfinal paper: cash %.0f, %d holdings" % (paper.cash, len(paper.holdings)))
    for xid, q in sorted(paper.holdings.items(), key=lambda t: -paper.cost[t[0]]):
        m = ctx.by_xid[xid]
        print("   %-24s %-3s %s %8.0f contracts cost %8.0f" % (m.race_name, m.party, "YES" if q > 0 else "NO ",
                                                                  abs(q), paper.cost[xid]))
    # invariants
    tot_cost = sum(paper.cost.values())
    check(paper.cash >= 0.1999 * (paper.cash + tot_cost) - 1, "planning: core keeps 20%% in cash (cash %.0f)" % paper.cash)
    by_race = defaultdict(float)
    for xid, c in paper.cost.items():
        by_race[ctx.by_xid[xid].race] += c
    worst = max(by_race.values())
    print("largest race stake %.0f (cap %.0f)" % (worst, 0.15 * 100000))
    check(worst <= 0.15 * (paper.cash + tot_cost) * 1.02 + 1, "planning: race cap kept (%.0f)" % worst)
    # exit: push one held market's bid above fair and see it sold
    xid = min(paper.holdings, key=lambda x: abs(fv[x]['fv'] - 0.5))
    q = paper.holdings[xid]
    pr = dict(prices[xid])
    f = fv[xid]["fv"]
    if q > 0:
        pr["bid"], pr["ask"] = round(f + 0.02, 3), round(f + 0.025, 3)
    else:
        pr["bid"], pr["ask"] = round(f - 0.025, 3), round(f - 0.02, 3)
    prices2 = dict(prices)
    prices2[xid] = pr
    ctx.sig = FakeSig(prices2)
    exits, picks, target, info = trader.make_plan(ctx, fv, prev, prices2, paper.cash, dict(paper.holdings),
                                                  dict(paper.cost), None)
    send = [b for b in exits if trader.size_against_book(ctx.sig, b) > 0]
    print("\nexit test on %s: %s" % (ctx.by_xid[xid].title, [trader.describe(b) for b in send]))
    check(send and send[0].sell and send[0].qty == int(abs(q)), "planning: exit generated for an overpriced holding")
    if not send:
        return
    o = trader.api_order(send[0], "TID", 30)
    print("    api:", o)
    check(o["action"] == "sell" and o["side"] == ("yes" if q > 0 else "no") and trader.on_tick(o["price"]), "planning: exit order fields")




def suite_safeguards():

    # 1. single priced market in a race is not scaled to certainty
    ms = [Market("1", "1", "Will the Republican Party win the X Senate?", ("senate", "XX", "", False), "X Senate", "R", False, kalshi="KR", poly=None),
          Market("2", "2", "Will the Democratic Party win the X Senate?", ("senate", "XX", "", False), "X Senate", "D", False, kalshi=None, poly=None)]
    fair = trader.FairValues(ms, 0.05, 0.10, 0.05)
    fair.kalshi_books = lambda t: {"KR": {"bids": [(0.97, 1000)], "asks": [(0.98, 1000)]}}
    fair.poly.books = lambda t: {}
    out = fair.refresh()
    check(abs(out["1"]["fv"] - 0.975) < 1e-9, "lone priced party keeps raw fair value 0.975 (got %s)" % out["1"]["fv"])

    # both priced, sum 0.99 -> rescaled
    ms[1].kalshi = "KD"
    fair = trader.FairValues(ms, 0.05, 0.10, 0.05)
    fair.kalshi_books = lambda t: {"KR": {"bids": [(0.97, 1000)], "asks": [(0.98, 1000)]}, "KD": {"bids": [(0.01, 1000)], "asks": [(0.02, 1000)]}}
    fair.poly.books = lambda t: {}
    out = fair.refresh()
    check(abs(out["1"]["fv"] + out["2"]["fv"] - 1) < 1e-9, "complete race rescaled to 1 (%.4f + %.4f)" % (out["1"]["fv"], out["2"]["fv"]))
    # kalshi answers nothing while Polymarket does -> degraded, nothing trusted
    ms[0].poly, ms[1].poly = "PR", "PD"
    fair = trader.FairValues(ms, 0.05, 0.10, 0.05)
    fair.kalshi_books = lambda t: {}
    fair.poly.books = lambda t: {"PR": {"bids": [(0.97, 1000)], "asks": [(0.98, 1000)]}, "PD": {"bids": [(0.01, 1000)], "asks": [(0.02, 1000)]}}
    out = fair.refresh()
    check(not out["1"]["ok"] and "answered" in out["1"]["why"], "venue outage marks fair values untrusted (%s)" % out["1"]["why"])

    # 2. swing calibration keeps marginals
    sc = sizing.Scenarios(40000)
    for p, beta in ((0.75, 0.8), (0.25, 0.8), (0.9, 0.8), (0.98, 0.5), (0.5, 0.5)):
        w = sc.winners(("t", p, beta), ["D", "R"], [p, 1 - p], beta)
        check(abs((w == 0).mean() - p) < 0.007, "swing keeps P(D)=%.2f at beta %.1f (sim %.4f)" % (p, beta, (w == 0).mean()))
    w = sc.winners(("t3",), ["D", "R", "I"], [0.6, 0.3, 0.1], 0.5)
    check(abs((w == 2).mean() - 0.1) < 0.007 and abs((w == 0).mean() - 0.6) < 0.01, "three-way race keeps marginals")
    # races move together
    w1 = sc.winners(("a",), ["D", "R"], [0.5, 0.5], 0.5); w2 = sc.winners(("b",), ["D", "R"], [0.5, 0.5], 0.5)
    c = np.corrcoef(w1 == 0, w2 == 0)[0, 1]
    check(c > 0.01, "races positively correlated (%.3f)" % c)

    # 3. optimiser never breaks caps on random problems
    rng = np.random.default_rng(1)
    viol = fails = 0
    for t in range(120):
        n, m = 4000, rng.integers(3, 25)
        p = rng.uniform(0.05, 0.98, m)
        edge = rng.uniform(0.0, 0.12, m)
        cost = np.clip(p - edge, 0.01, 0.99)
        wins = rng.random((n, m)) < p
        race = rng.integers(0, max(1, m // 2), m)
        groups = [np.where(race == r)[0] for r in np.unique(race)]
        caps = rng.uniform(0.0, 0.15, len(groups))
        base = np.full(n, rng.uniform(0.3, 1.0)) + (rng.random(n) < 0.5) * rng.uniform(0, 0.5)
        budget = rng.uniform(0.0, 0.6)
        x, res = sizing.optimise(base, wins, cost, groups, caps, np.full(m, 0.15), budget, 10.0)
        if res is not None and not res.success:
            fails += 1
        if x.sum() > budget + 1e-7 or any(x[g].sum() > c + 1e-7 for g, c in zip(groups, caps)) or (x > 0.15 + 1e-7).any() or (x < -1e-12).any():
            viol += 1
    check(viol == 0, "optimiser: 0 cap/budget violations in 120 random problems (failed solves %d)" % fails)

    # 4. buy quantity stays within the stake
    m0 = Market("9", "9", "t", ("senate", "ZZ", "", False), "Z", "D", False)
    b = Bet(m0, True, 0.10, 0.005, 0.015, 0.095, 0.01)
    b.extra["cycle_stake"] = 2000.0
    class FB:
        def book(self, xid): return [(0.001, 10)], [(0.005, 10.0), (0.015, 1e9)]
    trader.size_against_book(FB(), b)
    check(b.fill_cash <= 2000 + 1e-6, "buy within stake: %d contracts for %.2f" % (b.qty, b.fill_cash))

    # 5. live guard on fake batch replies
    class A: expire = 10
    def bet(side_yes, sell, qty, limit):
        bb = Bet(m0, side_yes, 0.6, limit - 0.01, limit, 0.05, limit, qty=qty, sell=sell)
        return bb
    class FakeSig:
        tid = "T"
        def __init__(self, reply): self.reply = reply
        def post(self, path, body, retry, timeout=None): return self.reply(body)
    def echo(body, **over):
        res = []
        for i, o in enumerate(body["orders"]):
            d = {"orderId": i + 1, "open": False, "action": o["action"], "side": o["side"], "price": o["price"],
                 "quantity": o["quantity"], "quantityTraded": o["quantity"], "totalCost": round(o["quantity"] * (o["price"] - 0.005), 4),
                 "fillPrice": o["price"] - 0.005 if o["action"] == "buy" else o["price"] + 0.005, "terminalReasonCode": None}
            d.update(over)
            res.append({"index": i, "ok": True, "status": 200, "data": d})
        return 200, {"results": res}
    bets = [bet(False, False, 100, 0.35)]
    r, stop, cd = trader.execute_live(FakeSig(lambda body: echo(body)), bets, A)
    check(not stop and not cd, "clean echo accepted")
    r, stop, cd = trader.execute_live(FakeSig(lambda body: echo(body, fillPrice=0.65, totalCost=65.0)), bets, A)
    check(bool(stop), "NO fill reported at 0.65 for limit 0.35 stops: %s" % stop[:1])
    r, stop, cd = trader.execute_live(FakeSig(lambda body: echo(body, quantity=1000)), bets, A)
    check(bool(stop), "10x quantity echo stops")
    r, stop, cd = trader.execute_live(FakeSig(lambda body: echo(body, side=None)), bets, A)
    check(bool(stop), "missing canonical fields stops")
    r, stop, cd = trader.execute_live(FakeSig(lambda body: (422, {"results": [{"index": 0, "ok": False, "status": 400, "data": {"error": "insufficient funds"}}]})), bets, A)
    check(not stop and cd, "all-failed batch -> cooldown, no stop")
    r, stop, cd = trader.execute_live(FakeSig(lambda body: (403, {"error": {"code": "TERMS_NOT_ACKNOWLEDGED", "message": "x"}})), bets, A)
    check(bool(stop), "terms not acknowledged stops: %s" % stop[:1])
    r, stop, cd = trader.execute_live(FakeSig(lambda body: (503, {"error": {"code": "SERVICE_UNAVAILABLE"}})), bets, A)
    check(not stop and cd, "503 -> cooldown only")
    r, stop, cd = trader.execute_live(FakeSig(lambda body: echo(body, open=True, quantityTraded=40, totalCost=13.8)), bets, A)
    check(not stop and cd and r.get("resting"), "resting remainder -> cancel next cycle")
    sell = [bet(True, True, 100, 0.63)]
    r, stop, cd = trader.execute_live(FakeSig(lambda body: echo(body, fillPrice=0.60, totalCost=60.0)), sell, A)
    check(bool(stop), "sell filled below limit stops")

    # 6. on_tick grid
    check(trader.on_tick(0.855) and not trader.on_tick(0.8575) and not trader.on_tick(1.0) and not trader.on_tick(0.0), "on_tick checks the grid")



class FakeFair:
    def __init__(self, fv): self.fv = fv; self.errors = []; self.degraded = ""; self.coverage = {}
    def refresh(self): return {k: dict(v) for k, v in self.fv.items()}

class FakeExchange:
    """Book per exchange: top level 3,000 then 68,000 per 0.5c step. Orders fill at book prices up to the limit
    (side terms), the rest rests (if rest=True) or expires."""
    tid = "T"
    def __init__(self, prices, bug=None, rest=False, fill_frac=1.0):
        self.p = prices; self.cash = 100000.0; self.hold = defaultdict(float); self.cost = defaultdict(float)
        self.open = []; self.bug = bug; self.rest = rest; self.fill_frac = fill_frac; self.posts = []; self.cancels = 0; self.enrolled = False
    def prices(self, xids): return {x: dict(self.p[x]) for x in xids}
    def cancel_all(self):
        n = len(self.open); self.open = []; self.cancels += 1
        return n
    def book(self, xid):
        pr = self.p[xid]
        bids = [(round(pr["bid"] - i * 0.005, 3), 68000.0 if i else 3000.0) for i in range(6) if pr["bid"] - i * 0.005 > 0]
        asks = [(round(pr["ask"] + i * 0.005, 3), 68000.0 if i else 3000.0) for i in range(6) if pr["ask"] + i * 0.005 < 1]
        return bids, asks
    def state(self):
        return self.cash, {x: q for x, q in self.hold.items() if q}, {x: c for x, c in self.cost.items() if self.hold[x]}, list(self.open)
    def post(self, path, body, retry, timeout=None):
        self.posts.append((path, copy.deepcopy(body)))
        if path.endswith("cancel-all"):
            n = len(self.open); self.open = []; self.cancels += 1
            return 200, {"cancelled": n}
        res = []
        for i, o in enumerate(body["orders"]):
            self.enrolled = True
            xid, side, action, qty, limit = o["exchangeId"], o["side"], o["action"], o["quantity"], o["price"]
            bids, asks = self.book(xid)
            if action == "buy":
                levels = asks if side == "yes" else [(round(1 - p, 4), q) for p, q in bids]
                okp = lambda p: p <= limit + 1e-9
            else:
                levels = bids if side == "yes" else [(round(1 - p, 4), q) for p, q in asks]
                okp = lambda p: p >= limit - 1e-9
            got, cash = trader.walk(levels, okp, max_qty=int(qty * self.fill_frac))
            sgn = 1 if side == "yes" else -1
            if action == "buy":
                self.cash -= cash; self.hold[xid] += sgn * got; self.cost[xid] += cash
            else:
                frac = got / abs(self.hold[xid]); self.cost[xid] *= (1 - frac); self.cash += cash; self.hold[xid] -= sgn * got
            left = qty - got
            is_open = bool(self.rest and left > 0)
            if is_open:
                self.open.append({"id": len(self.posts), "exchangeId": xid, "side": side, "action": action, "quantity": qty,
                                  "quantityFilled": got, "priceLimit": limit, "open": True})
            fill = (cash / got) if got else None
            d = {"orderId": 100 + i, "exchangeId": xid, "open": is_open, "remainingQuantity": left, "action": action,
                 "side": side, "price": limit, "quantity": qty, "terminalReasonCode": None if is_open else "Expired",
                 "quantityTraded": got, "totalCost": round(cash, 6), "fillPrice": fill, "all": None}
            if self.bug == "yes_terms" and side == "no":
                d["price"] = round(1 - limit, 3); d["fillPrice"] = None if fill is None else round(1 - fill, 4)
            res.append({"index": i, "ok": True, "status": 200, "data": d})
        return 200, {"results": res}

class LA(A):
    live = True; dry_run = False; plan_only = False; trial_stake = 1000.0; expire = 10

def make_ctx(ex):
    tmp = Path(tempfile.mkdtemp())
    trader.TRADER_DIR = tmp; trader.STATUS_FILE = tmp / "status.txt"; trader.STOP_FILE = tmp / "STOP"
    markets, fv, prices = build()
    ctx = trader.Ctx(); ctx.args = LA(); ctx.cycles = 0
    ctx.hist = trader.FvHistory(); ctx.prices = {}; ctx.news = trader.NewsBook(tmp / "news.json")
    ctx.news_seen, ctx.news_cool, ctx.news_times, ctx.news_events = {}, {}, deque(), deque(maxlen=50)
    ctx.pending_cancel, ctx.cooldown, ctx.sent_any, ctx.validated = False, False, False, set()
    ctx.expected_sign = {}
    ctx.markets = markets; ctx.by_xid = {m.xid: m for m in markets}
    ctx.members = defaultdict(list)
    for m in markets: ctx.members[m.race].append(m)
    ctx.xids = [m.xid for m in markets]; ctx.fair = FakeFair(fv); ctx.sig = ex; ctx.scen = Scenarios(20000)
    return ctx, fv, prices, tmp


def suite_live_loop():
    # --- normal exchange
    markets, fv, prices = build()
    ex = FakeExchange(prices)
    ctx, fv, prices, tmp = make_ctx(ex)
    prev = {x: r["fv"] for x, r in fv.items()}
    prev = trader.run_cycle(ctx, prev)
    first = ex.posts[0][1]["orders"] if ex.posts else []
    kinds = [(o["action"], o["side"]) for o in first]
    cost1 = sum(o["quantity"] * o["price"] for o in first)
    check(len(first) == len(set(kinds)) and all(o["quantity"] * o["price"] <= 1000 * 1.05 for o in first),
          "cycle 1 sends one small order per kind: %s" % [(k, o["quantity"], o["price"]) for k, o in zip(kinds, first)])
    for i in range(7):
        prev = trader.run_cycle(ctx, prev)
    cash, hold, cost, orders = ex.state()
    by_race = defaultdict(float)
    for x, c in cost.items(): by_race[ctx.by_xid[x].race_name] += c
    check(cash >= 0.1999 * (cash + sum(cost.values())), "core keeps 20%% in cash: %.0f" % cash)
    check(max(by_race.values()) <= 15000 + 1, "race cap kept: max %.0f" % max(by_race.values()))
    check(len(ex.posts) >= 4 and sum(cost.values()) > 75000, "portfolio built live: %d batches, %.0f invested in %d markets" % (
        sum(1 for p, _ in ex.posts if p.endswith("batch")), sum(cost.values()), len(hold)))
    check(not trader.STOP_FILE.exists(), "no stop on a well-behaved exchange")
    check(all(o["quantity"] > 0 and trader.on_tick(o["price"]) for _, b in ex.posts if "orders" in b for o in b["orders"]), "every order on tick with positive quantity")
    check(max(len(b["orders"]) for _, b in ex.posts if "orders" in b) <= 50, "batches within 50 orders")
    # every buy: limit <= fair - min edge
    bad = []
    for _, b in ex.posts:
        for o in b.get("orders", []):
            f = fv[o["exchangeId"]]["fv"]; p = f if o["side"] == "yes" else 1 - f
            if o["action"] == "buy" and o["price"] > trader.floor_tick(p - 0.03) + 1e-9: bad.append(o)
    check(not bad, "every buy limit at least 3c under fair (%d bad)" % len(bad))
    # quiet afterwards: no more orders once built
    n = len(ex.posts)
    for i in range(3): prev = trader.run_cycle(ctx, prev)
    check(len(ex.posts) == n, "no churn once the portfolio is built (%d extra posts)" % (len(ex.posts) - n))
    # move one price so a holding is rich -> exit; first sell of a kind is a small trial
    xid = min(hold, key=lambda x: abs(fv[x]["fv"] - 0.5))
    q = hold[xid]; f = fv[xid]["fv"]
    if q > 0: ex.p[xid].update(bid=round(f + 0.02, 3), ask=round(f + 0.025, 3))
    else: ex.p[xid].update(bid=round(f - 0.025, 3), ask=round(f - 0.02, 3))
    for i in range(3): prev = trader.run_cycle(ctx, prev)
    sells = [o for _, b in ex.posts if "orders" in b for o in b["orders"] if o["action"] == "sell"]
    check(sells and sells[0]["quantity"] * 0.65 <= 1000 * 1.1 and abs(ex.hold[xid]) < abs(q), "exit: small trial sell first, then the rest (%s, left %s of %s)" % (
        [(s["quantity"], s["price"]) for s in sells], ex.hold[xid], q))

    # --- exchange echoing NO prices in YES terms -> stop after the first NO trial
    ex2 = FakeExchange(build()[2], bug="yes_terms")
    ctx2, fv2, prices2, tmp2 = make_ctx(ex2)
    prev = {x: r["fv"] for x, r in fv2.items()}
    for i in range(3):
        if trader.STOP_FILE.exists(): break
        prev = trader.run_cycle(ctx2, prev)
    check(trader.STOP_FILE.exists() and ex2.cancels >= 1, "mismatched NO echo -> cancel-all + STOP: %s" % (trader.STOP_FILE.read_text().strip()[:120] if trader.STOP_FILE.exists() else ""))
    no_orders = [o for _, b in ex2.posts if "orders" in b for o in b["orders"] if o["side"] == "no"]
    check(len(no_orders) == 1, "only one NO order was ever sent before stopping (%d)" % len(no_orders))

    # --- exchange that leaves remainders resting -> next cycle cancels and skips
    ex3 = FakeExchange(build()[2], rest=True, fill_frac=0.5)  # someone else took half the liquidity first
    ctx3, fv3, prices3, tmp3 = make_ctx(ex3)
    prev = {x: r["fv"] for x, r in fv3.items()}
    prev = trader.run_cycle(ctx3, prev)
    n_batches = sum(1 for p, _ in ex3.posts if p.endswith("batch"))
    prev = trader.run_cycle(ctx3, prev)
    batches3 = [b for p, b in ex3.posts if p.endswith("batch")]
    check(ex3.cancels >= 1 and len(batches3) == n_batches, "resting remainder: next cycle cancels and does not trade (cancels %d, batches %d -> %d)" % (ex3.cancels, n_batches, len(batches3)))
    prev = trader.run_cycle(ctx3, prev)
    check(sum(1 for p, _ in ex3.posts if p.endswith("batch")) > n_batches, "trading resumes the cycle after")


# ----------------------------------------------------------------------------------------------- news

class FakeFeeds:
    """Both venues quote mid +/- 0.5c with 5,000 on each side; mids can be moved by the test."""
    def __init__(self, markets, mids):
        self.markets, self.mids = markets, mids
    def snapshot(self, now=None):
        kb, pb = {}, {}
        for m in self.markets:
            for book_set, key, venue in ((kb, m.kalshi, "k"), (pb, m.poly, "p")):
                mid = self.mids[(venue, m.xid)]
                book_set[key] = {"bids": [(round(mid - 0.005, 4), 5000.0)], "asks": [(round(mid + 0.005, 4), 5000.0)]}
        return kb, pb, {"poly_connected": True, "poly_books": len(pb), "poly_want": len(pb), "kalshi_books": len(kb),
                        "kalshi_want": len(kb), "kalshi_age": 1.0, "poly_msgs": 0, "poly_reconnects": 0}


class FakeSigP:
    def __init__(self, prices): self.p = prices
    def prices(self, xids): return {x: dict(self.p[x]) for x in xids}
    def book(self, xid):
        pr = self.p[xid]
        bids = [(round(pr["bid"] - i * 0.005, 3), 68000.0 if i else 3000.0) for i in range(6) if pr["bid"] - i * 0.005 > 0]
        asks = [(round(pr["ask"] + i * 0.005, 3), 68000.0 if i else 3000.0) for i in range(6) if pr["ask"] + i * 0.005 < 1]
        return bids, asks


def suite_news():
    # 1. Polymarket message handling
    import feeds as feeds_mod
    pf = feeds_mod.PolyFeed(["T1", "T2"], log=lambda m: None)
    pf.handle([{"event_type": "book", "asset_id": "T1", "bids": [{"price": "0.40", "size": "100"}, {"price": "0.41", "size": "50"}],
                "asks": [{"price": "0.43", "size": "70"}]},
               {"event_type": "book", "asset_id": "T9", "bids": [{"price": "0.5", "size": "1"}], "asks": []}])
    pf.handle({"event_type": "price_change", "market": "0x1", "price_changes": [
        {"asset_id": "T1", "price": "0.41", "size": "0", "side": "BUY"},
        {"asset_id": "T1", "price": "0.42", "size": "30", "side": "SELL"},
        {"asset_id": "T1-NO", "price": "0.58", "size": "30", "side": "BUY"}]})
    pf.handle({"event_type": "book", "asset_id": "T2", "bids": [], "asks": [{"price": "0.9", "size": "5"}]})
    pf.handle({"event_type": "price_change", "asset_id": "T2", "changes": [{"price": "0.85", "side": "BUY", "size": "12"}]})
    books, _ = pf.snapshot()
    check(books.get("T1") == {"bids": [(0.40, 100.0)], "asks": [(0.42, 30.0), (0.43, 70.0)]} and "T9" not in books,
          "Polymarket feed: snapshot, removal, new level, other tokens ignored (%s)" % books.get("T1"))
    check(books.get("T2") == {"bids": [(0.85, 12.0)], "asks": [(0.9, 5.0)]}, "Polymarket feed: older message format")

    # 2. a fresh move both venues agree on is bought from news money, within ~10 s, and sold when SIG catches up
    tmp = Path(tempfile.mkdtemp())
    trader.TRADER_DIR = tmp; trader.STATUS_FILE = tmp / "status.txt"; trader.STOP_FILE = tmp / "STOP"
    trader.PAPER_FILE = tmp / "paper.json"
    markets, fv0, prices = build()
    for m in markets:
        m.kalshi, m.poly = "K" + m.xid, "P" + m.xid
    mids = {}
    for m in markets:
        mids[("k", m.xid)] = mids[("p", m.xid)] = fv0[m.xid]["raw"]
    ctx = trader.Ctx(); ctx.args = A(); ctx.cycles = 0
    ctx.pending_cancel, ctx.cooldown, ctx.sent_any, ctx.validated = False, False, False, set()
    ctx.expected_sign = {}
    ctx.markets = markets; ctx.by_xid = {m.xid: m for m in markets}
    ctx.members = defaultdict(list)
    for m in markets: ctx.members[m.race].append(m)
    ctx.xids = [m.xid for m in markets]
    ctx.fair = trader.FairValues(markets, 0.05, 0.10, 0.05)
    ctx.feeds = FakeFeeds(markets, mids)
    ctx.sig = FakeSigP(prices); ctx.scen = Scenarios(20000)
    ctx.hist = trader.FvHistory(); ctx.prices = {}
    ctx.news = trader.NewsBook(tmp / "news_paper.json")
    ctx.news_seen, ctx.news_cool, ctx.news_times, ctx.news_events = {}, {}, deque(), deque(maxlen=50)
    ctx.paper = trader.Paper(100000.0); ctx.paper_start = 100000.0
    seed, src = trader.current_fair_values(ctx)
    check(src == "live", "fair values come from the live feeds (%s)" % src)
    prev = {x: r["fv"] for x, r in seed.items() if r["fv"] is not None and r["ok"]}
    for i in range(7):
        prev = trader.run_cycle(ctx, prev)
    cap_base = ctx.paper.cash + sum(ctx.paper.cost.values())
    check(abs(ctx.paper.cash - 0.2 * cap_base) < 600, "core built, 20%% left in cash (%.0f)" % ctx.paper.cash)
    T0 = time.monotonic() + 10000
    for t in range(0, 200):
        trader.news_tick(ctx, now=T0 + t)
    check(not ctx.news_events and not ctx.news.open, "no news while outside prices are flat")
    # Georgia Governor: D +6c, R -6c on both venues; SIG doesn't move
    ga = [m for m in markets if m.race_name == "Georgia Governor"]
    d = next(m for m in ga if m.party == "D"); r = next(m for m in ga if m.party == "R")
    for v in ("k", "p"):
        mids[(v, d.xid)] += 0.06; mids[(v, r.xid)] -= 0.06
    cash_before = ctx.paper.cash
    traded_at = None
    for t in range(200, 230):
        n_before = len(ctx.news.open)
        trader.news_tick(ctx, now=T0 + t)
        if len(ctx.news.open) > n_before and traded_at is None:
            traded_at = t - 200
    opened = list(ctx.news.open)
    check(opened and traded_at is not None and 10 <= traded_at <= 12,
          "news trade %s s after the move: %s" % (traded_at, [(e["title"][-30:], e["side"], round(e["qty"]), round(e["cost"])) for e in opened]))
    spent = cash_before - ctx.paper.cash
    check(spent <= cash_before - 0.1 * cap_base + 1,
          "news buys within the news money (spent %.0f, cash now %.0f)" % (spent, ctx.paper.cash))
    check(ctx.paper.cash >= 0.1 * cap_base - 1, "election money (10%%) untouched: cash %.0f" % ctx.paper.cash)
    # a one-venue move and a 5-second blip are ignored
    tn = [m for m in markets if m.race_name == "Texas Senate"]
    td = next(m for m in tn if m.party == "D"); tr = next(m for m in tn if m.party == "R")
    mids[("k", td.xid)] += 0.08; mids[("k", tr.xid)] -= 0.08  # Kalshi only (Polymarket unchanged): disagreement
    for t in range(230, 260):
        trader.news_tick(ctx, now=T0 + t)
    mids[("k", td.xid)] -= 0.08; mids[("k", tr.xid)] += 0.08
    ks = [m for m in markets if m.race_name == "Kansas Senate"]
    kd = next(m for m in ks if m.party == "D"); kr = next(m for m in ks if m.party == "R")
    for v in ("k", "p"):
        mids[(v, kd.xid)] += 0.07; mids[(v, kr.xid)] -= 0.07
    for t in range(260, 265):
        trader.news_tick(ctx, now=T0 + t)
    for v in ("k", "p"):
        mids[(v, kd.xid)] -= 0.07; mids[(v, kr.xid)] += 0.07
    for t in range(265, 290):
        trader.news_tick(ctx, now=T0 + t)
    check(len(ctx.news.open) == len(opened), "single-venue move and a 5 s blip not traded (%d news positions)" % len(ctx.news.open))
    # SIG catches up on Georgia: the news positions are sold and the money comes back
    fvd = mids[("k", d.xid)]
    prices[d.xid].update(bid=round(fvd - 0.005, 3), ask=round(fvd, 3))
    prices[r.xid].update(bid=round(1 - fvd - 0.005, 3), ask=round(1 - fvd, 3))
    cash_mid = ctx.paper.cash
    for i in range(3):
        prev = trader.run_cycle(ctx, prev)
    closed = [c for c in ctx.news.closed if c.get("reason") == "sold after SIG caught up"]
    check(not ctx.news.open and closed and all(c["pnl"] > 0 for c in closed),
          "news positions sold at a profit once SIG caught up: %s" % [(c["side"], round(c["qty"]), round(c["pnl"])) for c in closed])
    check(ctx.paper.cash > cash_mid, "news money back in cash (%.0f -> %.0f)" % (cash_mid, ctx.paper.cash))

    # news in favour of a position we already hold: buys more from news money, Kelly counting what is held
    t = 300
    kq_before = ctx.paper.holdings.get(kd.xid, 0.0)
    for v in ("k", "p"):
        mids[(v, kd.xid)] -= 0.05; mids[(v, kr.xid)] += 0.05
    for t in range(300, 315):
        trader.news_tick(ctx, now=T0 + t)
    kq_after = ctx.paper.holdings.get(kd.xid, 0.0)
    added = [e for e in ctx.news.open if e["xid"] == kd.xid]
    check(kq_before < 0 and kq_after < kq_before and added,
          "news adds to an existing Kansas NO position: %.0f -> %.0f contracts (news part %s)" % (
              kq_before, kq_after, [round(e["qty"]) for e in added]))
    # a big jump in a lopsided direction: more than 5k when Kelly says so (only the news money limits it)
    ms_ = [m for m in markets if m.race_name == "Maine Senate"]
    md = next(m for m in ms_ if m.party == "D"); mr = next(m for m in ms_ if m.party == "R")
    news_left = ctx.paper.cash - 0.1 * (ctx.paper.cash + sum(ctx.paper.cost.values()))
    for v in ("k", "p"):
        mids[(v, md.xid)] = 0.93; mids[(v, mr.xid)] = 0.07
    for t in range(320, 335):
        trader.news_tick(ctx, now=T0 + t)
    big = [e for e in ctx.news.open if e["xid"] in (md.xid, mr.xid)]
    check(big and sum(e["cost"] for e in big) > 5000 and sum(e["cost"] for e in big) <= news_left + 1,
          "big Maine jump bought for %s (news money was %.0f)" % ([round(e["cost"]) for e in big], news_left))
    check(ctx.paper.cash >= 0.1 * (ctx.paper.cash + sum(ctx.paper.cost.values())) - 1,
          "election money still untouched after the big news buy (cash %.0f)" % ctx.paper.cash)
    # news against a position we hold: Colorado R +12c, SIG still pays the old price for our NO -> sold within ~10 s
    co = [m for m in markets if m.race_name == "Colorado Senate"]
    cr = next(m for m in co if m.party == "R"); cd = next(m for m in co if m.party == "D")
    held = ctx.paper.holdings.get(cr.xid, 0.0)
    for v in ("k", "p"):
        mids[(v, cr.xid)] += 0.12; mids[(v, cd.xid)] -= 0.12
    sold_at = None
    for t in range(340, 360):
        trader.news_tick(ctx, now=T0 + t)
        if sold_at is None and abs(ctx.paper.holdings.get(cr.xid, 0.0)) < abs(held):
            sold_at = t - 340
    fills = [f for f in ctx.paper.fills if f["xid"] == cr.xid and f["action"] == "sell"]
    p_no = 1 - (0.0075 / (0.0075 + 0.9838) + 0.12)
    check(held < 0 and sold_at is not None and 10 <= sold_at <= 12 and fills and all(f["price"] >= p_no + 0.005 - 1e-6 for f in fills),
          "news against our Colorado NO: sold %s s after the move, %s contracts at %s (fair now ~%.3f)" % (
              sold_at, [f["qty"] for f in fills], [f["price"] for f in fills], p_no))
    st = (tmp / "status.txt").read_text()
    check("NEWS" in st and "FEEDS" in st, "status shows feeds and news")


def suite_positions():
    # the account reports a NO position with a positive quantity: stop before anything else is sent
    class FlippedExchange(FakeExchange):
        def state(self):
            cash, hold, cost, orders = FakeExchange.state(self)
            return cash, {x: abs(q) for x, q in hold.items()}, cost, orders
    ex = FlippedExchange(build()[2])
    ctx, fv, prices, tmp = make_ctx(ex)
    prev = {x: r["fv"] for x, r in fv.items()}
    for i in range(3):
        if trader.STOP_FILE.exists():
            break
        prev = trader.run_cycle(ctx, prev)
    sent = [o for _, b in ex.posts if "orders" in b for o in b["orders"]]
    check(trader.STOP_FILE.exists() and "account shows quantity" in trader.STOP_FILE.read_text() and len(sent) <= 2,
          "positions on the wrong side -> stop after the trial orders only (%d orders sent): %s" % (
              len(sent), trader.STOP_FILE.read_text().strip()[:110] if trader.STOP_FILE.exists() else ""))
    # lots that say NO under a positive quantity are caught too
    class LotsExchange(FakeExchange):
        def state(self):
            out = FakeExchange.state(self)
            self.lot_sides = {x: {"no"} for x in out[1]}
            return out[0], {x: abs(q) for x, q in out[1].items()}, out[2], out[3]
    ex2 = LotsExchange(build()[2])
    ctx2, fv2, prices2, tmp2 = make_ctx(ex2)
    ex2.hold["1001"] = -500.0; ex2.cost["1001"] = 450.0
    prev = {x: r["fv"] for x, r in fv2.items()}
    trader.run_cycle(ctx2, prev)
    check(trader.STOP_FILE.exists() and "lots say" in trader.STOP_FILE.read_text() and not ex2.posts,
          "lots on the other side of the quantity -> stop, nothing sent")
    # a trial sell is small enough that even a flipped sell costs at most the trial stake
    m0 = Market("9", "9", "t", ("senate", "ZZ", "", False), "Z", "R", False)
    b = Bet(m0, True, 0.008, 0.095, 0.015, 0.087, 0.095, qty=16000, sell=True)
    ctx3 = trader.Ctx(); ctx3.args = LA(); ctx3.validated = set(); ctx3.sig = None
    out = trader.apply_trial_rules(ctx3, [b])
    check(out and out[0].qty * (1 - out[0].limit) <= 1000 + 1, "trial sell of YES at 0.015 limited to %d contracts" % out[0].qty)


# ----------------------------------------------------------------------------------------------- threads

class SlowExchange(FakeExchange):
    """prices() can be made slow (a busy SIG) while book/state/post stay quick."""
    def __init__(self, prices):
        FakeExchange.__init__(self, prices)
        self.slow = 0.0; self.in_prices = threading.Event(); self.prices_done = threading.Event()
    def prices(self, xids):
        if self.slow:
            self.in_prices.set(); time.sleep(self.slow); self.prices_done.set()
        return FakeExchange.prices(self, xids)


class BusyExchange(FakeExchange):
    """book() fails like a busy SIG `busy_books` times; order batches get a 503 reply (nothing placed) `busy_posts`
    times."""
    def __init__(self, prices, busy_books=0, busy_posts=0):
        FakeExchange.__init__(self, prices)
        self.busy_books, self.busy_posts = busy_books, busy_posts
    def book(self, xid):
        if self.busy_books:
            self.busy_books -= 1
            raise trader.ApiError(503, "SERVICE_UNAVAILABLE", "busy", path="/orderbook")
        return FakeExchange.book(self, xid)
    def post(self, path, body, retry, timeout=None):
        if self.busy_posts and path.endswith("batch"):
            self.busy_posts -= 1
            self.posts.append((path, copy.deepcopy(body)))
            return 503, {"error": {"code": "SERVICE_UNAVAILABLE", "message": "busy"}}
        return FakeExchange.post(self, path, body, retry)


class FlakyExchange(FakeExchange):
    """Order batches are carried out, but the reply is lost (504) `lost` times, or every time while `forever`. Sending
    the same idempotency key again returns the stored reply, as SIG does, once a reply gets through."""
    def __init__(self, prices):
        FakeExchange.__init__(self, prices)
        self.lost, self.forever, self.done = 0, False, {}
    def post(self, path, body, retry, timeout=None):
        if not path.endswith("batch"):
            return FakeExchange.post(self, path, body, retry)
        key = body["idempotencyKey"]
        if key in self.done:
            self.posts.append((path, copy.deepcopy(body)))
            reply = self.done[key]
        else:
            reply = self.done[key] = FakeExchange.post(self, path, body, retry)
        if self.forever or self.lost > 0:
            self.lost = max(0, self.lost - 1)
            return 504, {"raw": "Gateway Timeout"}
        return reply


class DeadlineExchange(FakeExchange):
    """Book reads can be slow, and honour the reading thread's deadline the way the real client does."""
    def __init__(self, prices):
        FakeExchange.__init__(self, prices)
        self.c = sig_discover.Client("https://sig.example/api/v1", "k", rpm=6000)
        self.delay = 0.0
    def book(self, xid):
        dl = getattr(self.c._local, "deadline", None)
        if self.delay:
            time.sleep(self.delay)
        if dl is not None and time.monotonic() > dl:
            raise trader.ApiError(0, "DEADLINE", "gave up (deadline)", path="/orderbook")
        return FakeExchange.book(self, xid)


class LT(LA):
    tick = 0.05; news_confirm = 0.3


class LQ(LA):
    expire = 0.2  # orders "expire" fast, so the hold after an unanswered batch is short (with UNSURE_MARGIN 0.3)


def live_news_ctx(ex, args=None, build_cycles=8):
    """Live context on a fake exchange with fake feeds (both venues at the fair values), portfolio built."""
    ctx, fv, prices, tmp = make_ctx(ex)
    if args is not None:
        ctx.args = args
    for m in ctx.markets:
        m.kalshi, m.poly = "K" + m.xid, "P" + m.xid
    mids = {}
    for m in ctx.markets:
        mids[("k", m.xid)] = mids[("p", m.xid)] = fv[m.xid]["raw"]
    ctx.feeds = FakeFeeds(ctx.markets, mids)
    ctx.fair = trader.FairValues(ctx.markets, 0.05, 0.10, 0.05)
    seed, _ = trader.current_fair_values(ctx)
    prev = {x: r["fv"] for x, r in seed.items() if r["fv"] is not None and r["ok"]}
    for i in range(build_cycles):
        prev = trader.run_cycle(ctx, prev)
    return ctx, mids, prev, tmp


def move_race(ctx, mids, race, party, by):
    ms = [m for m in ctx.markets if m.race_name == race]
    up = next(m for m in ms if m.party == party)
    for v in ("k", "p"):
        for m in ms:
            mids[(v, m.xid)] += by if m is up else -by / (len(ms) - 1)
    return up


def georgia_cost(ctx, ex):
    return sum(ex.cost[m.xid] for m in ctx.markets if m.race_name == "Georgia Governor")


def batches(ex, since=0):
    return [b for p, b in ex.posts[since:] if p.endswith("batch")]


def suite_threads():
    import io
    import urllib.error
    saved = (trader.RESEND_WAITS, trader.UNSURE_MARGIN)
    trader.RESEND_WAITS, trader.UNSURE_MARGIN = (0.01, 0.02, 0.04), 0.3

    # 1. which errors are "SIG busy" (retry, keep going) and which are bugs (count towards stopping)
    E = trader.ApiError
    check(all(trader.transient(e) for e in (E(503, "SERVICE_UNAVAILABLE", "x"), E(504, None, "x"), E(429, "RATE", "x"),
                                             E(0, "NETWORK", "x"), E(0, "DEADLINE", "x"), TimeoutError("t"),
                                             urllib.error.HTTPError("u", 503, "busy", {}, None)))
          and not any(trader.transient(e) for e in (E(400, "BAD_REQUEST", "x"), E(0, "NO_BALANCE", "x"),
                                                    E(403, "FORBIDDEN", "x"), ValueError("v"), KeyError("k"),
                                                    urllib.error.HTTPError("u", 400, "bad", {}, None))),
          "busy/unreachable SIG counts as transient; bad requests, missing data and bugs don't")

    # 2. a batch SIG doesn't answer is sent again unchanged (same key); still no answer -> unknown, no stop
    class OneReply:
        tid = "T"
        def __init__(self, status, body): self.reply = (status, body); self.keys = []
        def post(self, path, body, retry, timeout=None):
            self.keys.append(body["idempotencyKey"]); return self.reply
    m0 = Market("9", "9", "t", ("senate", "ZZ", "", False), "Z", "R", False)
    b = Bet(m0, True, 0.6, 0.5, 0.55, 0.1, 0.5, qty=10)
    r504 = OneReply(504, {"raw": "Gateway Timeout"})
    res504, stop504, cool504 = trader.execute_live(r504, [b], LA())
    r418 = OneReply(418, {"raw": "teapot"})
    _, stop418, _ = trader.execute_live(r418, [b], LA())
    check(not stop504 and cool504 and res504.get("unknown") and len(r504.keys) == 4 and len(set(r504.keys)) == 1
          and stop418 and len(r418.keys) == 1,
          "batch HTTP 504: sent 4 times with the same key, then 'unknown' (no stop); unexpected HTTP 418 stops at once")
    r409 = OneReply(409, {"error": {"code": "REQUEST_IN_FLIGHT", "message": "in flight"}})
    res409, stop409, _ = trader.execute_live(r409, [b], LA())
    r409c = OneReply(409, {"error": {"code": "CONFLICT", "message": "conflict"}})
    _, stop409c, _ = trader.execute_live(r409c, [b], LA())
    r429 = OneReply(429, {"error": {"code": "RATE_LIMITED", "message": "slow down"}})
    res429, stop429, cool429 = trader.execute_live(r429, [b], LA())
    check(res409.get("unknown") and not stop409 and len(r409.keys) == 4 and stop409c and len(r409c.keys) == 1
          and res429.get("busy") and not res429.get("unknown") and not stop429 and cool429 and len(r429.keys) == 1,
          "409 REQUEST_IN_FLIGHT: resent, then unknown; other 409: stop; 429: nothing placed (no resend, no hold, no stop)")
    class SeqReply(OneReply):
        def __init__(self, replies): self.replies = list(replies); self.keys = []
        def post(self, path, body, retry, timeout=None):
            self.keys.append(body["idempotencyKey"])
            return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
    busy429 = (429, {"error": {"code": "RATE_LIMITED", "message": "slow down"}})
    rs = SeqReply([(504, {"raw": "Gateway Timeout"}), busy429])
    res_s, stop_s, _ = trader.execute_live(rs, [b], LA())
    rs2 = SeqReply([(504, {"raw": "Gateway Timeout"}), busy429, (400, {"error": {"code": "VALIDATION_ERROR"}})])
    res_s2, stop_s2, _ = trader.execute_live(rs2, [b], LA())
    check(res_s.get("unknown") and not res_s.get("busy") and not stop_s and len(rs.keys) == 4 and len(set(rs.keys)) == 1
          and res_s2.get("unknown") and not stop_s2,
          "504 then 429 (or 400) on the resends: still 'unknown' (the first try may have gone through), no stop")

    # 3. SIG client: inside deadline() a busy server gives up within the deadline instead of ~45 s of retries
    real_urlopen = urllib.request.urlopen
    calls = []
    def busy_urlopen(req, timeout=None, context=None):
        calls.append((time.monotonic(), timeout))
        raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {},
                                     io.BytesIO(b'{"error": {"code": "SERVICE_UNAVAILABLE", "message": "busy"}}'))
    urllib.request.urlopen = busy_urlopen
    try:
        c = sig_discover.Client("https://sig.example/api/v1", "k", rpm=6000)
        t0 = time.monotonic(); err = None
        try:
            with c.deadline(1.5):
                c.get("/exchanges/prices")
        except trader.ApiError as e:
            err = e
        took = time.monotonic() - t0
        check(err is not None and err.code == "DEADLINE" and trader.transient(err) and took < 2.5
              and all(2.0 <= t <= 40 for _, t in calls),
              "busy SIG inside deadline(1.5): gave up after %.1f s and %d tries (%s)" % (took, len(calls), err))
        check(getattr(c._local, "deadline", None) is None, "the deadline ends with its block")
    finally:
        urllib.request.urlopen = real_urlopen

    # 4. SIG client: two threads share the read pacing (one request per interval across both)
    class Resp:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"ok": true}'
    stamps = []
    lk = threading.Lock()
    def ok_urlopen(req, timeout=None, context=None):
        with lk: stamps.append(time.monotonic())
        return Resp()
    urllib.request.urlopen = ok_urlopen
    try:
        c = sig_discover.Client("https://sig.example/api/v1", "k", rpm=600)  # one read every 0.1 s
        ths = [threading.Thread(target=lambda: [c.get("/x") for _ in range(5)]) for _ in range(2)]
        for t in ths: t.start()
        for t in ths: t.join()
        gaps = [b2 - a2 for a2, b2 in zip(sorted(stamps), sorted(stamps)[1:])]
        check(len(stamps) == 10 and min(gaps) >= 0.08, "two threads, 10 reads: smallest gap %.3f s (pacing 0.1 s)" % min(gaps))
    finally:
        urllib.request.urlopen = real_urlopen

    # 4b. SIG client: a 429 makes every thread sit out its Retry-After; inside a deadline nothing is sent meanwhile;
    #     the pace returns to normal afterwards
    seq = []
    def limited_urlopen(req, timeout=None, context=None):
        with lk:
            seq.append(time.monotonic()); n = len(seq)
        if n == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "0.3"},
                                         io.BytesIO(b'{"error": {"code": "RATE_LIMITED", "message": "slow down"}}'))
        return Resp()
    real_uniform = sig_discover.random.uniform
    sig_discover.random.uniform = lambda lo, hi: lo  # jitter 0.2 s: the pause is 0.5 s
    urllib.request.urlopen = limited_urlopen
    try:
        c = sig_discover.Client("https://sig.example/api/v1", "k", rpm=6000)
        ta = threading.Thread(target=lambda: c.get("/a")); ta.start()
        time.sleep(0.05)
        c.get("/b")
        ta.join()
        check(len(seq) == 3 and min(seq[1:]) >= seq[0] + 0.45,
              "429 (Retry-After 0.3 s + jitter): both threads waited it out (next request after %.2f s)" % (min(seq[1:]) - seq[0]))
        c._rate_limited(1.0)
        n_before = len(seq); err = None
        try:
            with c.deadline(0.3):
                c.get("/c")
        except trader.ApiError as e:
            err = e
        check(err is not None and err.code == "DEADLINE" and len(seq) == n_before,
              "during a rate-limit pause a news read gives up at once, without sending a request")
        c.last = 0.0
        for _ in range(60):
            c.get("/d")
        check(abs(c.interval - c.base_interval) < 1e-12, "the pace is back to normal after a while (%.4f s)" % c.interval)
    finally:
        urllib.request.urlopen = real_urlopen
        sig_discover.random.uniform = real_uniform

    # 5. real threads: the main cycle stuck on a slow SIG read doesn't delay a news trade
    ex = SlowExchange(build()[2])
    ctx, mids, prev, tmp = live_news_ctx(ex, LT())
    ctx.hist = trader.FvHistory(every=0.05, keep=30, lo=0.2, hi=10)
    ctx.fair_news = trader.FairValues(ctx.markets, 0.05, 0.10, 0.05)
    ctx.news_thread = threading.Thread(target=trader.news_loop, args=(ctx,), daemon=True)
    ctx.news_thread.start()
    time.sleep(0.8)  # an hour's history, compressed
    n_open, n_posts = len(ctx.news.open), len(ex.posts)
    ex.slow = 3.0
    out = []
    core = threading.Thread(target=lambda: out.append(trader.run_cycle(ctx, prev)))
    core.start()
    ex.in_prices.wait(2)
    t_move = time.monotonic()
    up = move_race(ctx, mids, "Georgia Governor", "D", 0.06)
    t_news = None
    while time.monotonic() - t_move < 2.5:
        if len(ctx.news.open) > n_open:
            t_news = time.monotonic(); break
        time.sleep(0.02)
    core_blocked = not ex.prices_done.is_set()
    core.join(6)
    st = trader.STATUS_FILE.read_text()
    ga = {m.xid for m in ctx.markets if m.race_name == "Georgia Governor"}
    batches_by_core = [b for b in batches(ex, n_posts) if not all(o["exchangeId"] in ga for o in b["orders"])]
    check(t_news is not None and core_blocked,
          "news bought %.2f s after the move while the main cycle was still stuck on SIG (3 s)" % ((t_news or 0) - t_move))
    check(not core.is_alive() and "a news trade went through" in st and not batches_by_core,
          "the main cycle that read the account during the news trade didn't trade on it")
    check(any(e["xid"] == up.xid for e in ctx.news.open), "the news position is still in the news ledger after that cycle")
    ex.slow = 0.0
    time.sleep(0.5)  # let the news thread finish with this race
    prev = trader.run_cycle(ctx, out[0] if out else prev)
    check(any(e["xid"] == up.xid for e in ctx.news.open) and "a news trade went through" not in trader.STATUS_FILE.read_text(),
          "next cycle reads fresh and keeps the news position")
    ctx.halt.set(); ctx.news_thread.join(2)
    check(not ctx.news_thread.is_alive(), "news thread ends when stopping")
    check(not trader.STOP_FILE.exists(), "no stop in the threaded run")

    # 6. account read overtaken by a news trade (deterministic): no orders, ledger and holdings view untouched
    class RacyExchange(FakeExchange):
        inject = None
        def state(self):
            snap = FakeExchange.state(self)
            if self.inject:
                xid, qty, px = self.inject; self.inject = None
                self.hold[xid] += qty; self.cash -= qty * px; self.cost[xid] += qty * px
                self.ctx.news.add(xid, "yes", qty, qty * px, 0.98, 0.1, "news fill")
                self.ctx.expected_sign[xid] = 1
                self.ctx.trade_gen += 1
            return snap
    ex6 = RacyExchange(build()[2])
    ctx6, fv6, _, _ = make_ctx(ex6)
    ex6.ctx = ctx6
    ri = next(m for m in ctx6.markets if m.race_name == "Rhode Island Senate" and m.party == "D")
    ex6.inject = (ri.xid, 1000.0, 0.86)
    prev6 = {x: r["fv"] for x, r in fv6.items()}
    prev6 = trader.run_cycle(ctx6, prev6)
    check(not ex6.posts and [e["xid"] for e in ctx6.news.open] == [ri.xid] and not getattr(ctx6, "holdings_seen", None),
          "stale account read: no orders, news ledger kept, holdings view not overwritten")
    prev6 = trader.run_cycle(ctx6, prev6)
    check(ex6.posts and [e["xid"] for e in ctx6.news.open] == [ri.xid] and ctx6.holdings_seen.get(ri.xid) == 1000.0
          and not trader.STOP_FILE.exists(), "next cycle: fresh read, trades, news position kept")
    # ...and a news trade while the main cycle reads SIG's books (after planning): that cycle's orders aren't sent
    class RacyBooks(FakeExchange):
        inject = False
        def book(self, xid):
            if self.inject:
                self.inject = False
                self.ctx.trade_gen += 1
            return FakeExchange.book(self, xid)
    ex6b = RacyBooks(build()[2])
    ctx6b, fv6b, _, _ = make_ctx(ex6b)
    ex6b.ctx, ex6b.inject = ctx6b, True
    prev6b = trader.run_cycle(ctx6b, {x: r["fv"] for x, r in fv6b.items()})
    n6b, st6b = len(batches(ex6b)), trader.STATUS_FILE.read_text()
    prev6b = trader.run_cycle(ctx6b, prev6b)
    check(n6b == 0 and "a news trade went through" in st6b and len(batches(ex6b)) > 0,
          "news trade while the main cycle read the books: nothing sent that cycle, trading resumes the next")

    # 7. SIG busy while a news action reads: retried 3 s later, not after the 5-minute cooldown
    ex7 = BusyExchange(build()[2])
    ctx7, mids7, prev7, _ = live_news_ctx(ex7)
    T0 = time.monotonic() + 10000
    for t in range(0, 200):
        trader.news_tick(ctx7, now=T0 + t)
    n7 = len(ctx7.news.open)
    ex7.busy_books = 2  # both Georgia candidates hit a busy SIG once
    move_race(ctx7, mids7, "Georgia Governor", "D", 0.06)
    traded7 = None
    for t in range(200, 240):
        trader.news_tick(ctx7, now=T0 + t)
        if traded7 is None and len(ctx7.news.open) > n7:
            traded7 = t - 200
    check(traded7 is not None and 12 <= traded7 <= 15 and ex7.busy_books == 0,
          "book read failed (503) at the first try: news bought %s s after the move (10 s confirm + 3 s retry)" % traded7)

    # 7b. the order batch answered 503 (nothing placed) twice: resent with the same key, placed once
    ex8 = BusyExchange(build()[2])
    ctx8, mids8, prev8, _ = live_news_ctx(ex8)
    for t in range(0, 200):
        trader.news_tick(ctx8, now=T0 + t)
    n8, p8 = len(ctx8.news.open), len(ex8.posts)
    ex8.busy_posts = 2
    move_race(ctx8, mids8, "Georgia Governor", "D", 0.06)
    traded8 = None
    for t in range(200, 240):
        trader.news_tick(ctx8, now=T0 + t)
        if traded8 is None and len(ctx8.news.open) > n8:
            traded8 = t - 200
    first_keys = [b["idempotencyKey"] for b in batches(ex8, p8)][:3]
    check(traded8 == 10 and len(set(first_keys)) == 1 and not trader.STOP_FILE.exists(),
          "order answered 503 twice: resent with the same key, bought %s s after the move, no stop" % traded8)

    # 7c. the batch went through but its reply was lost once: the resend (same key) gets the stored reply; one fill
    ex9 = FlakyExchange(build()[2])
    ctx9, mids9, _, _ = live_news_ctx(ex9)
    for t in range(0, 200):
        trader.news_tick(ctx9, now=T0 + t)
    n9, p9, d9 = len(ctx9.news.open), len(ex9.posts), len(ex9.done)
    ex9.lost = 1
    move_race(ctx9, mids9, "Georgia Governor", "D", 0.06)
    for t in range(200, 240):
        trader.news_tick(ctx9, now=T0 + t)
    new9 = ctx9.news.open[n9:]
    check(new9 and len(ex9.done) - d9 == len(new9) and len(batches(ex9, p9)) == len(new9) + 1
          and abs(sum(e["cost"] for e in new9) - georgia_cost(ctx9, ex9)) < 1,
          "reply lost once: resent with the same key, %d fill(s) placed once and in the news ledger" % len(new9))

    # 7d. never any answer: nothing is traded until the orders have expired, then a fresh read (no double buy)
    exc = FakeExchange(build()[2])
    ctxc, midsc, _, _ = live_news_ctx(exc, LQ())
    for t in range(0, 200):
        trader.news_tick(ctxc, now=T0 + t)
    cost_c0 = georgia_cost(ctxc, exc)
    move_race(ctxc, midsc, "Georgia Governor", "D", 0.06)
    for t in range(200, 240):
        trader.news_tick(ctxc, now=T0 + t)
    clean = georgia_cost(ctxc, exc) - cost_c0
    exf = FlakyExchange(build()[2])
    ctxf, midsf, _, _ = live_news_ctx(exf, LQ())
    for t in range(0, 200):
        trader.news_tick(ctxf, now=T0 + t)
    cost_f0, pf = georgia_cost(ctxf, exf), len(exf.posts)
    exf.forever = True
    move_race(ctxf, midsf, "Georgia Governor", "D", 0.06)
    for t in range(200, 211):
        trader.news_tick(ctxf, now=T0 + t)
    exf.forever = False
    held = time.monotonic() < ctxf.unsure_until
    keys_in_hold = {b["idempotencyKey"] for b in batches(exf, pf)}
    for t in range(211, 213):
        trader.news_tick(ctxf, now=T0 + t)  # still on hold: the twin candidate must wait too
    keys_after_hold_ticks = {b["idempotencyKey"] for b in batches(exf, pf)}
    time.sleep(max(0.0, ctxf.unsure_until - time.monotonic()) + 0.05)
    for t in range(213, 240):
        trader.news_tick(ctxf, now=T0 + t)
    flaky = georgia_cost(ctxf, exf) - cost_f0
    check(held and len(keys_in_hold) == 1 and keys_after_hold_ticks == keys_in_hold and 0 < flaky <= 1.25 * clean + 1
          and not trader.STOP_FILE.exists(),
          "no answer at all: on hold, no other order meanwhile, then a fresh read: spent %.0f vs %.0f without the outage"
          % (flaky, clean))

    # 7e. a news action that waited for the lock while the main cycle's batch went unanswered doesn't trade then;
    #     it trades once the hold is over
    ex14 = FakeExchange(build()[2])
    ctx14, mids14, _, _ = live_news_ctx(ex14, LQ())
    ga14 = {m.xid for m in ctx14.markets if m.race_name == "Georgia Governor"}
    for t in range(0, 200):
        trader.news_tick(ctx14, now=T0 + t)
    move_race(ctx14, mids14, "Georgia Governor", "D", 0.06)
    for t in range(200, 209):
        trader.news_tick(ctx14, now=T0 + t)
    p14 = len(ex14.posts)
    got_lock = threading.Event()
    def core_batch_unanswered():
        with ctx14.lock:
            got_lock.set()
            time.sleep(0.3)
            ctx14.unsure_until = time.monotonic() + 5.0  # what send() does when a batch goes unanswered
    th = threading.Thread(target=core_batch_unanswered); th.start(); got_lock.wait(2)
    trader.news_tick(ctx14, now=T0 + 210)  # ready: passes the first hold check, then waits for the lock
    th.join()
    waited = len(ex14.posts) == p14 and any(k[0] in ga14 for k in ctx14.news_seen) and len(ctx14.news_times) == 0
    ctx14.unsure_until = 0.0
    trader.news_tick(ctx14, now=T0 + 211)
    check(waited and len(batches(ex14, p14)) >= 1,
          "news waiting for the lock while a batch went unanswered: no order then, traded once the hold ended")

    # 7f. outside prices catch up with SIG while the main cycle reads the books: the orders are dropped, not sent
    class ConvergeExchange(FakeExchange):
        mids = None
        def book(self, xid):
            if self.mids is not None:
                for m in self.markets:
                    pr = self.p[m.xid]
                    self.mids[("k", m.xid)] = self.mids[("p", m.xid)] = (pr["bid"] + pr["ask"]) / 2
                self.mids = None
            return FakeExchange.book(self, xid)
    ex15 = ConvergeExchange(build()[2])
    ctx15, mids15, prev15, _ = live_news_ctx(ex15, build_cycles=0)
    ex15.markets, ex15.mids = ctx15.markets, mids15
    trader.run_cycle(ctx15, prev15)
    st15 = trader.STATUS_FILE.read_text()
    check(not batches(ex15) and "edge is gone on fresh outside prices" in st15,
          "outside prices caught up during the book reads: planned orders dropped, nothing sent")

    # 8. news thread: twenty real failures in a row pause news (the main cycle goes on); SIG busy never does
    real_tick = trader.news_tick
    try:
        ctx10 = trader.Ctx(); ctx10.args = LT(); ctx10.args.tick = 0.005; ctx10.sent_any = False
        calls10 = []
        def bad_tick(c, now=None):
            calls10.append(1); raise ValueError("bug")
        trader.news_tick = bad_tick
        th = threading.Thread(target=trader.news_loop, args=(ctx10,), daemon=True); th.start()
        t_end = time.monotonic() + 5
        while len(calls10) < 20 and time.monotonic() < t_end:
            time.sleep(0.02)
        time.sleep(0.3)  # paused now: no further checks
        n10, alive10 = len(calls10), th.is_alive()
        ctx10.halt.set(); th.join(2)
        check(n10 == 20 and alive10 and not th.is_alive(),
              "news thread: 20 failures in a row -> news paused (%d checks), thread alive, ends on stop" % n10)
        ctx11 = trader.Ctx(); ctx11.args = LT(); ctx11.args.tick = 0.02; ctx11.sent_any = False
        trader.news_tick = lambda c, now=None: (_ for _ in ()).throw(trader.ApiError(503, "SERVICE_UNAVAILABLE", "busy"))
        th = threading.Thread(target=trader.news_loop, args=(ctx11,), daemon=True); th.start(); time.sleep(0.5)
        alive = th.is_alive(); ctx11.halt.set(); th.join(2)
        check(alive and not th.is_alive(), "news thread: SIG busy for 0.5 s of checks -> keeps going, ends on stop")
    finally:
        trader.news_tick = real_tick

    # 9. stopping waits for a news action in flight, then cancels open orders
    ex12 = FakeExchange(build()[2])
    ctx12, _, _, _ = make_ctx(ex12)
    released = []
    def busy_news():
        with ctx12.lock:
            time.sleep(0.4); released.append(time.monotonic())
    th = threading.Thread(target=busy_news); th.start(); time.sleep(0.05)
    trader.shut_down(ctx12)
    check(released and ex12.cancels == 1 and ctx12.stopping, "stop waits for the news action holding the lock, then cancels")
    th.join()

    # 10. the main cycle has no SIG deadline: many exits with slow book reads all go through (a short --sig-patience
    #     only ever applies to news actions)
    ex13 = DeadlineExchange(build()[2])
    ctx13, fv13, _, _ = make_ctx(ex13)
    ctx13.args = LA(); ctx13.args.sig_patience = 0.2
    prev13 = {x: r["fv"] for x, r in fv13.items()}
    for i in range(8):
        prev13 = trader.run_cycle(ctx13, prev13)
    # holdings whose fair value leaves room to price them 2c rich on the 0.5c grid
    held13 = {x: q for x, q in ex13.hold.items() if q and 0.03 <= fv13[x]["fv"] <= 0.97}
    for x, q in held13.items():
        f = fv13[x]["fv"]
        if q > 0:
            ex13.p[x].update(bid=round(f + 0.02, 3), ask=round(f + 0.025, 3))
        else:
            ex13.p[x].update(bid=round(f - 0.025, 3), ask=round(f - 0.02, 3))
    ex13.delay = 0.1  # 0.1 s per book read: a cycle's reads take far longer than the 0.2 s news patience
    errors13 = []
    for i in range(6):
        try:
            prev13 = trader.run_cycle(ctx13, prev13)
        except Exception as e:  # noqa: BLE001
            errors13.append(str(e)[:80])
    left13 = [x for x in held13 if abs(ex13.hold[x]) >= 1]
    check(len(held13) >= 5 and not left13 and not errors13,
          "%d holdings turn rich, slow book reads: all sold within 6 cycles (left %d, errors %s)" % (
              len(held13), len(left13), errors13[:2]))

    trader.RESEND_WAITS, trader.UNSURE_MARGIN = saved


def suite_dips():
    """SIG-only dips: bought from the news money when SIG's own price falls while Kalshi/Polymarket stay put."""
    ex = FakeExchange(build()[2])
    ctx, mids, prev, tmp = live_news_ctx(ex)
    T0 = time.monotonic() + 20000
    def sig_read(t):  # what the main cycle does every ~20 s: a fresh SIG price snapshot; then the news check
        ctx.prices = ex.prices(ctx.xids)
        trader.news_tick(ctx, now=T0 + t)
    for t in range(0, 320, 20):
        sig_read(t)
    by = {(m.race_name, m.party): m for m in ctx.markets}
    ga_r, tx_r, id_r = by[("Georgia Governor", "R")], by[("Texas Senate", "R")], by[("Idaho Senate", "R")]
    check(not ctx.news.open and ga_r.xid not in ex.hold, "no dips while SIG and the outside are flat")
    # Georgia R: SIG falls 10c (0.55 -> 0.45) to sit ~9c under fair; the outside doesn't move
    ex.p[ga_r.xid].update(bid=0.445, ask=0.45)
    # Texas R: SIG falls 12c too, but the outside also went 2c against it -> not a SIG-only dip
    move_race(ctx, mids, "Texas Senate", "R", -0.02)
    ex.p[tx_r.xid].update(bid=0.265, ask=0.27)
    # Idaho R: SIG 3.5c lower but only ~4c under fair -> not a dip
    ex.p[id_r.xid].update(bid=0.9, ask=0.905)
    sig_read(320)
    one_read = [e for e in ctx.news.open if e.get("kind") == "dip"]
    sig_read(340)
    dips = [e for e in ctx.news.open if e.get("kind") == "dip"]
    cap_base = ex.cash + sum(ex.cost.values())
    check(not one_read and [(e["xid"], e["side"]) for e in dips] == [(ga_r.xid, "yes")],
          "dip bought on the second SIG read, not the first; outside-moved and too-small dips skipped: %s"
          % [(e["title"][-28:], e["side"], round(e["cost"])) for e in dips])
    check(dips and 250 <= sum(e["cost"] for e in dips) <= 0.10 * cap_base + 1,
          "dip buy sized from the pot (%.0f of %.0f)" % (sum(e["cost"] for e in dips), 0.10 * cap_base))
    events = [e for e in ctx.news_events if e.get("kind") == "dip"]
    check(events and events[-1]["result"].startswith("SIG dip") and not ctx.news_cool.get(ga_r.xid),
          "the dip shows in the news list and doesn't put the market on the news cooldown")
    # no second buy of the same market while it is on cooldown
    n = len(ctx.news.open)
    for t in range(360, 460, 20):
        sig_read(t)
    check(len(ctx.news.open) == n, "no repeat dip buy within the cooldown")
    # SIG comes back to within 1c of fair: the dip position is sold like a news position
    ex.p[ga_r.xid].update(bid=0.54, ask=0.545)
    for i in range(4):
        prev = trader.run_cycle(ctx, prev)
    sold = [c for c in ctx.news.closed if c["xid"] == ga_r.xid and c.get("reason") == "sold after SIG caught up"]
    check(not [e for e in ctx.news.open if e["xid"] == ga_r.xid] and sold and all(c["pnl"] > 0 for c in sold),
          "SIG back near fair: dip position sold at a profit %s" % [round(c["pnl"]) for c in sold])
    check(not trader.STOP_FILE.exists(), "no stop in the dip run")
    # --dip-share 0 switches dips off
    ex2 = FakeExchange(build()[2])
    ctx2, mids2, _, _ = live_news_ctx(ex2)
    ctx2.args.no_dips = True
    for t in range(0, 320, 20):
        ctx2.prices = ex2.prices(ctx2.xids); trader.news_tick(ctx2, now=T0 + t)
    ga2 = next(m for m in ctx2.markets if m.race_name == "Georgia Governor" and m.party == "R")
    ex2.p[ga2.xid].update(bid=0.445, ask=0.45)
    for t in (320, 340, 360):
        ctx2.prices = ex2.prices(ctx2.xids); trader.news_tick(ctx2, now=T0 + t)
    check(not ctx2.news.open, "--no-dips: no dip buying")

    # dips never cost news its capacity: with several dips going (and with the dip money used up) a real outside move
    # is still bought ~10 s after it happens
    for no_dips in (False, True):
        ex3 = FakeExchange(build()[2])
        ctx3, mids3, _, _ = live_news_ctx(ex3)
        ctx3.args.no_dips = no_dips
        def read3(t, sig=False):
            if sig:
                ctx3.prices = ex3.prices(ctx3.xids)
            trader.news_tick(ctx3, now=T0 + t)
        for t in range(0, 320):
            read3(t, sig=t % 20 == 0)
        dipped = [m for m in ctx3.markets if (m.race_name, m.party) in
                  (("Maine Senate", "R"), ("Kansas Senate", "R"), ("Texas Senate", "R"), ("Florida Senate", "R"))]
        for m in dipped:
            pr = ex3.p[m.xid]
            ex3.p[m.xid].update(bid=round(pr["bid"] - 0.06, 3), ask=round(pr["ask"] - 0.06, 3))
        for t in range(320, 361):
            read3(t, sig=t % 20 == 0)
        n_dip_events = len([e for e in ctx3.news_events if e.get("kind") == "dip"])
        n_open = len(ctx3.news.open)
        move_race(ctx3, mids3, "Georgia Governor", "D", 0.06)
        traded3 = None
        for t in range(361, 400):
            read3(t, sig=t % 20 == 0)
            if traded3 is None and any(e["xid"] in {m.xid for m in ctx3.markets if m.race_name == "Georgia Governor"}
                                       for e in ctx3.news.open[n_open:]):
                traded3 = t - 361
        check(traded3 is not None and traded3 <= 12 and (not no_dips or n_dip_events == 0) and (no_dips or n_dip_events),
              "dips %s: %d dip events, news still bought %s s after its move" % ("off" if no_dips else "on",
                                                                                  n_dip_events, traded3))


def suite_pot():
    """News and dip buys: half Kelly on the opportunity pot's own wealth."""
    ex = FakeExchange(build()[2])
    ctx, fv, prices, tmp = make_ctx(ex)
    m = next(mm for mm in ctx.markets if mm.race_name == "Georgia Governor" and mm.party == "D")
    p_fair, c = fv[m.xid]["fv"], 0.40
    def stake(kelly, positions=None, free=10000.0):
        ctx.args.pot_kelly = kelly
        b = Bet(m, True, p_fair, c, c, p_fair - c, c)
        trader.size_pot(ctx, fv, {"cap_base": 100000.0, "p_yes": {}}, {}, {}, b, free, positions or {})
        return b.stake
    full, half = stake(1.0), stake(0.5)
    kelly = (p_fair - c) / (1 - c) * 10000
    check(abs(full - kelly) < 0.10 * kelly and 0.35 * full <= half <= 0.65 * full,
          "pot sizing: full Kelly %.0f (formula %.0f), half Kelly %.0f on a 10k pot" % (full, kelly, half))
    held = stake(0.5, positions={(m.xid, "yes"): (5000.0, 2000.0)}, free=8000.0)
    other = next(mm for mm in ctx.markets if mm.race_name == "Georgia Governor" and mm.party == "R")
    twin = stake(0.5, positions={(other.xid, "no"): (5000.0, 2000.0)}, free=8000.0)
    check(held < half and twin < half and stake(0.5, free=0.0) == 0.0,
          "the pot already holding this race shrinks the stake (%.0f, %.0f vs %.0f); no free pot cash, no stake"
          % (held, twin, half))
    ctx.args.pot_kelly = 0.5


class LS(LA):
    reserve = 0.20; news_reserve = 0.0; swap_every = 0.0


def swap_world(margin=0.05, day_max=40000.0, ex_cls=None):
    """A fully invested live account: Delaware Senate YES-D, a pot position SIG now bids near its fair value (selling
    gives up ~1.5%), and Florida Senate YES-R, a core position SIG bids far under fair (~13%); the usual bets on offer
    elsewhere (Rhode Island Senate YES-D returns ~14%, New York Governor YES-D ~8%, ...)."""
    ex = (ex_cls or FakeExchange)(build()[2])
    ctx, fv, prices, tmp = make_ctx(ex)
    ctx.args = LS()
    ctx.args.swap_margin, ctx.args.swap_day_max = margin, day_max
    by = {(m.race_name, m.party): m for m in ctx.markets}
    de, fl = by[("Delaware Senate", "D")], by[("Florida Senate", "R")]
    ex.p[de.xid].update(bid=0.965, ask=0.97)
    ex.cash = 100.0
    ex.hold[de.xid], ex.cost[de.xid] = 10000.0, 9000.0
    ex.hold[fl.xid], ex.cost[fl.xid] = 44875.0, 35900.0  # paid-in capital 45,000: the pot's 20% = its 9,000 position
    ctx.news.add(de.xid, "yes", 10000.0, 9000.0, fv[de.xid]["fv"], 0.05, de.title, kind="dip")
    return ctx, ex, fv, de, fl


def suite_swaps():
    """Swaps: with no money left, sell a holding that costs little to sell for bets that return clearly more."""
    # 1. core money: cash the pot isn't owed. Pot fully invested -> the core may spend all the cash; pot with nothing
    #    in it -> the core keeps the pot's 20% (as before)
    ctx, ex, fv, de, fl = swap_world()
    prev = {x: r["fv"] for x, r in fv.items()}
    ex.cash = 5000.0
    cash, hold, cost, _ = ex.state()
    info = trader.make_plan(ctx, fv, prev, ex.p, cash, hold, cost, ctx.news)[3]
    cap = 0.2 * min(info["equity"], cash + sum(cost.values()))
    check(abs(info["budget"] - (cash - max(0.0, cap - 9000.0))) < 1 and info["budget"] > 4000,
          "core money = cash the pot isn't owed: %.0f of %.0f cash (pot capital %.0f, all in its position)" % (
              info["budget"], cash, cap))
    ctx.news.open = []
    info = trader.make_plan(ctx, fv, prev, ex.p, cash, hold, cost, ctx.news)[3]
    check(abs(info["budget"] - max(0.0, cash - cap)) < 1, "empty pot: the core keeps its 20%% (%.0f)" % info["budget"])

    # 2. the live loop: Delaware sold at SIG's bid (two cycles of qualifying first), the money reinvested in better
    #    bets, the pot's money staying in the pot, Florida (13% to sell) kept, no buy-back of Delaware
    ctx, ex, fv, de, fl = swap_world()
    prev = {x: r["fv"] for x, r in fv.items()}
    tied0 = sum(c for _, c in ctx.news.positions().values())
    n_posts = []
    for i in range(16):
        prev = trader.run_cycle(ctx, prev)
        n_posts.append(len(ex.posts))
    sells = [o for _, b in ex.posts if "orders" in b for o in b["orders"] if o["action"] == "sell"]
    de_sells = [o for o in sells if o["exchangeId"] == de.xid]
    first = next((i for i, n in enumerate(n_posts) if n), None)
    check(first is not None and first >= 1 and de_sells and all(o["price"] == 0.965 for o in de_sells),
          "Delaware swapped from cycle %s (not the first), always at SIG's bid 0.965 (%d sell orders)" % (
              first, len(de_sells)))
    check(ex.hold[de.xid] <= 5000 and not [o for o in sells if o["exchangeId"] == fl.xid],
          "Delaware mostly sold (%.0f of 10,000 left); Florida, 13%% to sell, kept" % ex.hold[de.xid])
    buys = [o for _, b in ex.posts if "orders" in b for o in b["orders"] if o["action"] == "buy"]
    check(buys and not [o for o in buys if o["exchangeId"] == de.xid] and ex.cash < 1500,
          "the money went into %d buys of other bets (cash left %.0f); Delaware never bought back" % (len(buys), ex.cash))
    closed = [c for c in ctx.news.closed if c.get("reason") == "swapped for a better bet"]
    swap_open = [e for e in ctx.news.open if e.get("kind") == "swap"]
    tied1 = sum(c for _, c in ctx.news.positions().values())
    check(closed and swap_open and abs(tied1 - tied0) <= 0.05 * tied0,
          "pot ledger: %d swap sales closed, %d swap buys added, pot invested %.0f -> %.0f" % (
              len(closed), len(swap_open), tied0, tied1))
    check(not trader.STOP_FILE.exists(), "no stop in the swap run")

    # 2b. the core's own money: a portfolio built by the bot with everything invested (no pot, no election reserve).
    #     On unchanged prices nothing is churned (the risk model sees no gain); once SIG bids nearly fair value for one
    #     big holding, it is swapped into the bets the budget had left out, and nothing else is sold
    ex = FakeExchange(build()[2])
    ctx, fv, prices, tmp = make_ctx(ex)
    ctx.args = LS()
    ctx.args.reserve = 0.0
    prev = {x: r["fv"] for x, r in fv.items()}
    for i in range(10):
        prev = trader.run_cycle(ctx, prev)
    ctx.news.bought_at = {}  # as if the build was more than --swap-cooldown ago
    n_built = len(ex.posts)
    cash0, hold0, cost0, _ = ex.state()
    for i in range(4):
        prev = trader.run_cycle(ctx, prev)
    check(len(ex.posts) == n_built, "built portfolio (%.0f invested, cash %.0f): no swaps on unchanged prices" % (
        sum(cost0.values()), cash0))
    # what selling each holding gives up, and the best bet on offer, before the price change
    info0 = trader.make_plan(ctx, fv, prev, ex.p, *ex.state()[:3], ctx.news)[3]
    give0 = {r["xid"]: r["give"] for r in trader.swap_candidates(ctx, fv, prev, ex.p, ex.state()[1], info0["cands"],
                                                                  [], ctx.news)[0]}
    r_best0 = info0["swap_view"]["r_best"]
    big = max((x for x in hold0 if 0.5 < (fv[x]["fv"] if hold0[x] > 0 else 1 - fv[x]["fv"]) < 0.985),
              key=lambda x: cost0[x])
    f = fv[big]["fv"]
    if hold0[big] > 0:
        ex.p[big].update(bid=trader.floor_tick(f - 0.004), ask=trader.floor_tick(f - 0.004) + 0.005)
    else:
        ex.p[big].update(ask=trader.ceil_tick(f + 0.004), bid=trader.ceil_tick(f + 0.004) - 0.005)
    for i in range(10):
        prev = trader.run_cycle(ctx, prev)
    new = [o for _, b in ex.posts[n_built:] if "orders" in b for o in b["orders"]]
    sold = [o for o in new if o["action"] == "sell"]
    others = {o["exchangeId"] for o in sold} - {big}
    bought_back = [o for o in new if o["action"] == "buy" and o["exchangeId"] in {o2["exchangeId"] for o2 in sold}]
    check(sold and sold[0]["exchangeId"] == big and [o for o in new if o["action"] == "buy"]
          and abs(ex.hold[big]) < 0.7 * abs(hold0[big]) and not bought_back,
          "%s, SIG bidding ~fair: swapped first (%.0f -> %.0f shares) into %d buys; nothing sold was bought back" % (
              ctx.by_xid[big].race_name, abs(hold0[big]), abs(ex.hold[big]),
              len([o for o in new if o["action"] == "buy"])))
    check(all(give0.get(x, 9) <= r_best0 - 0.05 + 1e-9 for x in others),
          "other holdings sold only if they gave up 5+ points less than the best bet (%.1f%%): %s" % (
              100 * r_best0, ["%s %.1f%%" % (ctx.by_xid[x].race_name, 100 * give0.get(x, 9)) for x in others]))
    for i in range(10):  # let it finish (SIG's top bid level takes 3,000 shares a cycle here)
        prev = trader.run_cycle(ctx, prev)
    n2 = len(ex.posts)
    for i in range(4):
        prev = trader.run_cycle(ctx, prev)
    check(not [o for _, b in ex.posts[n2:] if "orders" in b for o in b["orders"] if o["action"] == "sell"],
          "settles: no more swaps on unchanged prices afterwards (%s left %.0f)" % (
              ctx.by_xid[big].race_name, abs(ex.hold[big])))

    # 2c. leftovers too small to sell (below --min-order) at the top of the list don't block the holdings behind them
    ctx, ex, fv, de, fl = swap_world()
    by = {(m.race_name, m.party): m for m in ctx.markets}
    for race, party in (("Idaho Senate", "R"), ("Montana Senate", "R"), ("Tennessee Senate", "R")):
        m = by[(race, party)]
        ex.hold[m.xid], ex.cost[m.xid] = 50.0, 45.0
        bid = trader.floor_tick(fv[m.xid]["fv"] - 0.001)
        ex.p[m.xid].update(bid=bid, ask=round(bid + 0.005, 3))  # selling gives up well under Delaware's 1.5%
    prev = {x: r["fv"] for x, r in fv.items()}
    for i in range(3):
        prev = trader.run_cycle(ctx, prev)
    de_sold = [o for _, b in ex.posts if "orders" in b for o in b["orders"]
               if o["action"] == "sell" and o["exchangeId"] == de.xid]
    check(de_sold, "three tiny cheaper leftovers ahead of Delaware: Delaware still swapped (%d sell orders)" % len(de_sold))

    # 3. a margin nothing clears, or swaps off: nothing sold
    for name, kw, off in (("margin 50 points", {"margin": 0.50}, False), ("--no-swaps", {}, True)):
        ctx, ex, fv, de, fl = swap_world(**kw)
        ctx.args.no_swaps = off
        prev = {x: r["fv"] for x, r in fv.items()}
        for i in range(4):
            prev = trader.run_cycle(ctx, prev)
        check(not [o for _, b in ex.posts if "orders" in b for o in b["orders"] if o["action"] == "sell"],
              "%s: nothing sold" % name)

    # 4. the daily cap
    ctx, ex, fv, de, fl = swap_world(day_max=2500.0)
    prev = {x: r["fv"] for x, r in fv.items()}
    for i in range(12):
        prev = trader.run_cycle(ctx, prev)
    sold = sum(v for _, v in ctx.news.swap_log)
    check(0 < sold <= 2500 + 1, "daily cap 2,500: swaps sold %.0f" % sold)

    # 5. fresh outside prices: a swap sale is dropped if fair value jumped (selling would give up more than planned)
    ctx, ex, fv, de, fl = swap_world()
    b = Bet(de, True, fv[de.xid]["fv"], 0.965, 0.965, 0.965 - fv[de.xid]["fv"], 0.965, qty=100, sell=True)
    b.extra.update(swap=True, pot_qty=100, give=fv[de.xid]["fv"] / 0.965 - 1)

    class Feeds:
        def snapshot(self, now=None): return {}, {}, {}

    class Fair:
        degraded = ""
        def __init__(self, f): self.f = f
        def compute(self, kb, pb): return self.f
    ctx.feeds = Feeds()
    same = {k: dict(v) for k, v in fv.items()}
    up = {k: dict(v) for k, v in fv.items()}
    up[de.xid]["fv"] = min(0.999, fv[de.xid]["fv"] + 0.02)
    ctx.fair = Fair(same)
    kept = trader.recheck(ctx, [b])
    ctx.fair = Fair(up)
    dropped = trader.recheck(ctx, [b])
    check(kept == [b] and dropped == [], "recheck: swap sale kept on unchanged fair values, dropped after a 2c jump")
    ctx.feeds = None

    # 6. pot money from a swap not reinvested within --swap-wait goes back to news and dips
    ctx, ex, fv, de, fl = swap_world()
    ctx.news.swap_cash, ctx.news.swap_since = 500.0, time.time() - 3 * 3600
    cash, hold, cost, _ = ex.state()
    info = trader.make_plan(ctx, fv, {x: r["fv"] for x, r in fv.items()}, ex.p, cash, hold, cost, ctx.news)[3]
    check(ctx.news.swap_cash == 0 and info["pot_swap"] == 0, "swap money older than --swap-wait released")

    # 6b. swap money above what the pot is owed (the core's share of a sale's profit) is handed over at once, quietly
    ctx, ex, fv, de, fl = swap_world()
    ctx.news.swap_cash, ctx.news.swap_since = 5000.0, time.time()
    cash, hold, cost, _ = ex.state()
    info = trader.make_plan(ctx, fv, {x: r["fv"] for x, r in fv.items()}, ex.p, cash, hold, cost, ctx.news)[3]
    check(ctx.news.swap_cash <= 100 + 1 and info["pot_swap"] <= 100 + 1,
          "swap money capped at what the pot is owed (%.0f left)" % ctx.news.swap_cash)

    # 6c. a small sum Kelly would spread below --min-order per bet still gets invested, in the biggest stakes
    ctx, ex, fv, de, fl = swap_world()
    ex.cash = 700.0
    cash, hold, cost, _ = ex.state()
    exits, picks, target, info = trader.make_plan(ctx, fv, {x: r["fv"] for x, r in fv.items()}, ex.p, cash, hold, cost,
                                                  ctx.news)
    check(target and all(c.stake >= 250 - 1e-6 for c in target) and sum(c.stake for c in target) <= 700 + 1
          and picks, "700 of idle cash is invested: %s" % [(c.m.race_name, round(c.stake)) for c in target])
    saved_sb = trader.size_bets

    def spread(ctx_, fv_, prices_, cash_, holdings_, cost_, val_, cands_, budget_, wins_of=None):
        for i, c in enumerate(cands_):  # Kelly spreading 750 as 150 over the first five bets
            c.stake = 150.0 if i < 5 else 0.0
    try:
        trader.size_bets = spread
        exits, picks, target, info = trader.make_plan(ctx, fv, {x: r["fv"] for x, r in fv.items()}, ex.p, cash, hold,
                                                      cost, ctx.news)
    finally:
        trader.size_bets = saved_sb
    tot = min(info["spend"], 750.0)
    n = int(tot / 250 + 1e-9)
    check(n >= 1 and len(target) == n and all(abs(c.stake - tot / n) < 1e-6 for c in target) and len(picks) == n,
          "Kelly spreading 750 as 5 x 150 with %.0f to spend: invested as %s" % (
              info["spend"], [round(c.stake) for c in target]))

    # 7. ledger round trip keeps the swap state
    ctx.news.swapped_out[de.xid] = time.time()
    ctx.news.swap_log.append([time.time(), 123.0])
    ctx.news.save()
    nb = trader.NewsBook(ctx.news.path)
    check(de.xid in nb.swapped_out and nb.swap_log and nb.swap_log[-1][1] == 123.0, "swap state survives a restart")

    # 8. a bug in the swap code never stops the main cycle
    ctx, ex, fv, de, fl = swap_world()
    prev = {x: r["fv"] for x, r in fv.items()}
    saved = trader.plan_swaps, trader.swap_candidates

    def boom(*args, **kw):
        raise ValueError("swap bug")
    ok = True
    try:
        trader.plan_swaps = boom
        for i in range(3):
            prev = trader.run_cycle(ctx, prev)
        trader.plan_swaps, trader.swap_candidates = saved[0], boom
        for i in range(2):
            prev = trader.run_cycle(ctx, prev)
    except Exception as e:  # noqa: BLE001
        ok = False
        print("    raised: %s" % e)
    finally:
        trader.plan_swaps, trader.swap_candidates = saved
    check(ok and not trader.STOP_FILE.exists() and ctx.cycles == 5, "a failing swap check never stops the main cycle")

    # 9. a swap sale in a batch SIG never answered that did go through still lands in the pot's ledger as a swap sale
    ctx, ex, fv, de, fl = swap_world(ex_cls=FlakyExchange)
    prev = {x: r["fv"] for x, r in fv.items()}
    prev = trader.run_cycle(ctx, prev)  # qualifies once
    ex.forever = True
    prev = trader.run_cycle(ctx, prev)  # the swap sale goes out and is carried out, but the reply is lost
    sent = [o for _, b in ex.posts if "orders" in b for o in b["orders"] if o["action"] == "sell"]
    held_after = ex.hold[de.xid]
    lost = (ctx.unsure_until > time.monotonic() and ctx.swap_unsure
            and not [c for c in ctx.news.closed if c.get("reason") == "swapped for a better bet"])
    ex.forever = False
    ctx.unsure_until = time.monotonic() - 1  # the hold is over
    prev = trader.run_cycle(ctx, prev)  # a fresh account read shows the sale
    closed = [c for c in ctx.news.closed if c.get("reason") == "swapped for a better bet"]
    check(sent and lost and held_after < 10000 and closed and abs(closed[0]["qty"] - (10000 - held_after)) < 1
          and ctx.news.swap_cash > 0 and de.xid in ctx.news.swapped_out and not ctx.swap_unsure,
          "unanswered swap sale that went through: recorded after the hold (%.0f sold, %.0f to reinvest)" % (
              10000 - held_after, ctx.news.swap_cash))


# ----------------------------------------------------------------------------------------------- lending

class LendExchange(FakeExchange):
    """FakeExchange plus SIG's lending: linked groups (a race's parties), each group's guaranteed payout floor (the
    least our positions in it pay whoever wins), an advance on it while lending is on (a buy draws its own group's
    advance first, then cash, then other groups'), all-or-none multi-leg orders (idempotent by key), and the reads
    (relationships, account, collateral). reply: None, "miss" (all-or-none not filled), "short" / "price" (a reply
    that doesn't match the order), "lost" (executed, answer lost), "busy" (429)."""

    def __init__(self, prices, groups=None, lending=True):
        super().__init__(prices)
        self.groups, self.lending, self.linked = groups or {}, lending, True
        self.owed = defaultdict(float)
        self.reply, self.keys, self.reads = None, {}, defaultdict(int)
        self.rel_type, self.labels, self.no_rows = "mutually_exclusive", False, False
        self.book_reads = 0

    def book(self, xid):
        self.book_reads += 1
        return super().book(xid)

    def gid_of(self, xid):
        return next((gid for gid, g in self.groups.items() if xid in g["xids"]), None)

    def floor(self, gid):
        """The least the group's positions pay, whoever wins (or nobody listed, unless the group is exhaustive)."""
        g = self.groups[gid]
        pays = []
        for w in list(g["xids"]) + ([] if g["exhaustive"] else [None]):
            pays.append(sum((q if w == x else 0.0) if q > 0 else (-q if w != x else 0.0)
                            for x in g["xids"] for q in [self.hold.get(x, 0.0)]))
        return min(pays)

    def avail(self, gid):
        return max(0.0, self.floor(gid) - self.owed[gid]) if self.lending and self.linked else 0.0

    @property
    def available_advance(self):
        return sum(self.avail(g) for g in self.groups)

    def relationships(self):
        self.reads["relationships"] += 1
        if not self.linked:
            return []
        return [{"id": gid, "type": self.rel_type, "status": "active", "isExhaustive": g["exhaustive"],
                 "nodes": [{"exchangeId": x, "outcome": ("Party %s" % x) if self.labels else "YES", "role": "member"}
                           for x in g["xids"]]}
                for gid, g in self.groups.items()]

    def account(self):
        self.reads["account"] += 1
        return {"balance": self.cash, "availableAdvance": self.available_advance}

    def collateral(self):
        self.reads["collateral"] += 1
        if self.no_rows:  # SIG reporting nothing about our groups (the floor "null when unavailable")
            return {"data": [], "availableAdvance": self.available_advance}
        rows = [{"componentId": gid, "coveredExchangeIds": [int(x) for x in g["xids"]],
                 "guaranteedPayoutFloor": self.floor(gid), "outstandingAdvance": self.owed[gid], "relationshipIds": [gid]}
                for gid, g in self.groups.items() if self.linked and any(self.hold.get(x) for x in g["xids"])]
        return {"data": rows, "availableAdvance": self.available_advance}

    def draw(self, need, first=None):
        got = 0.0
        for gid in ([first] if first else []) + [g for g in self.groups if g != first]:
            take = min(need - got, self.avail(gid))
            if take > 1e-12:
                self.owed[gid] += take
                got += take
        return got

    def post(self, path, body, retry, timeout=None):
        if path.endswith("multi-leg"):
            return self.multi_leg(body)
        status, out = super().post(path, body, retry, timeout)  # a batch: cash moves; a shortfall draws the advance
        if self.cash < 0:
            self.cash += self.draw(-self.cash)
        for gid in self.groups:  # a sale that lowered a floor below what was drawn repays the difference out of cash
            over = self.owed[gid] - self.floor(gid)
            if over > 1e-9:
                self.owed[gid] -= over
                self.cash -= over
        return status, out

    def multi_leg(self, body):
        self.posts.append(("/orders/multi-leg", copy.deepcopy(body)))
        key = body["idempotencyKey"]
        if key in self.keys:  # the same key again: SIG replays its answer, nothing executes twice
            return (0, {"error": {"code": "NETWORK"}}) if self.reply == "lost" else self.keys[key]
        if self.reply == "busy":
            return 429, {"error": {"code": "RATE_LIMITED"}}
        if self.reply == "refuse":
            return 400, {"error": {"code": "INSUFFICIENT_BUYING_POWER", "message": "not enough buying power"}}
        if self.reply == "nomode":
            return 400, {"error": {"code": "VALIDATION_ERROR", "details": {"executionMode": "allOrNone"}}}
        if self.reply == "empty200":
            return 200, {}
        legs, fills = body["legs"], []
        for i, o in enumerate(legs):
            bids, asks = self.book(o["exchangeId"])
            levels = asks if o["side"] == "yes" else [(round(1 - p, 4), q) for p, q in bids]
            got, cash = trader.walk(levels, lambda p, lim=o["price"]: p <= lim + 1e-9, max_qty=o["quantity"])
            if got < o["quantity"] or self.reply == "miss":
                return 400, {"error": {"code": "VALIDATION_ERROR", "message": "all or none",
                                       "details": {"rejectionReasonCode": "AllOrNoneNotFilled", "leg": i}}}
            fills.append((got, cash))
        power0 = max(self.cash, 0.0) + self.available_advance
        if sum(c for _, c in fills) > power0 + 1e-6:
            return 400, {"error": {"code": "INSUFFICIENT_BUYING_POWER", "message": "not enough buying power"}}
        res = []
        for i, (o, (got, cash)) in enumerate(zip(legs, fills)):
            x = o["exchangeId"]
            self.hold[x] += (1 if o["side"] == "yes" else -1) * got
            self.cost[x] += cash
            gid = self.gid_of(x) if self.linked else None
            own = min(cash, self.avail(gid)) if gid else 0.0
            if gid:
                self.owed[gid] += own
            rest = cash - own
            from_cash = min(rest, max(0.0, self.cash))
            self.cash -= from_cash
            other = self.draw(rest - from_cash) if rest - from_cash > 1e-9 else 0.0
            self.cash -= rest - from_cash - other
            d = {"orderId": 9000 + len(self.posts) * 10 + i, "exchangeId": x, "open": False, "remainingQuantity": 0,
                 "action": "buy", "side": o["side"], "price": o["price"], "quantity": o["quantity"],
                 "terminalReasonCode": None, "quantityTraded": got, "totalCost": round(cash, 6),
                 "fillPrice": round(cash / got, 4),
                 "all": None if not gid else {
                     "fullNotionalCost": cash, "effectiveEntryCost": cash - own - other, "collateralSavings": own + other,
                     "relationshipIds": [gid], "componentId": gid, "guaranteedPayoutFloorAfter": self.floor(gid),
                     "outstandingAdvanceAfter": self.owed[gid], "collateralRepayment": 0.0, "redemptionCredit": 0.0,
                     "netBuyingPowerImpact": 0.0}}
            if self.reply == "short" and i == len(legs) - 1:
                d["quantityTraded"] = got - 1
            if self.reply == "price" and i == 0:
                d["fillPrice"] = round(o["price"] + 0.01, 4)
            res.append({"index": i, "data": d})
        power1 = max(self.cash, 0.0) + self.available_advance
        for r in res:
            if r["data"]["all"]:
                r["data"]["all"]["netBuyingPowerImpact"] = (power0 - power1) / len(res)
        self.keys[key] = (200, {"results": res})
        if self.reply == "lost":
            return 0, {"error": {"code": "NETWORK", "message": "timed out"}}
        return 200, {"results": res}


class LL(LS):
    lending = "on"; lending_every = 600.0; lending_min_margin = 0.01; lending_max_order = 20000.0
    lending_max_orders = 4; lending_trial = 200.0; lending_capital_value = 0.05; lending_max_owed = 1.0
    interval = 20.0


def lend_world(mode="on", lending=True, linked=True, exhaustive=(), cash=3000.0):
    """A fully invested live account (Florida YES-R and Delaware YES-D, the pot's, as in swap_world; Georgia Governor
    NO-R, which a linked pair can complete) with a little cash, every race's parties linked by SIG (or not)."""
    ex = LendExchange(build()[2], lending=lending)
    ctx, fv, prices, tmp = make_ctx(ex)
    ctx.args = LL()
    ctx.args.lending = mode
    ex.groups = {"g-" + ms[0].race_name: {"xids": [m.xid for m in ms], "exhaustive": ms[0].race_name in exhaustive}
                 for ms in ctx.members.values()}
    ex.linked = linked
    by = {(m.race_name, m.party): m for m in ctx.markets}
    de, fl, ga = by[("Delaware Senate", "D")], by[("Florida Senate", "R")], by[("Georgia Governor", "R")]
    ex.cash = cash
    ex.hold[de.xid], ex.cost[de.xid] = 10000.0, 9000.0
    ex.hold[fl.xid], ex.cost[fl.xid] = 44875.0, 35900.0
    ex.hold[ga.xid], ex.cost[ga.xid] = -4000.0, 1820.0
    ctx.news.add(de.xid, "yes", 10000.0, 9000.0, fv[de.xid]["fv"], 0.05, de.title, kind="dip")
    ctx.lend = trader.Lending(mode) if mode != "off" else None
    return ctx, ex, fv, by


def multi(ex, since=0):
    return [b for p, b in ex.posts[since:] if p.endswith("multi-leg")]


def true_equity(ex, fv):
    """What the fake account is worth at fair value: cash - advance drawn + every position."""
    v = ex.cash - sum(ex.owed.values())
    for x, q in ex.hold.items():
        if q:
            v += abs(q) * (fv[x]["fv"] if q > 0 else 1 - fv[x]["fv"])
    return v


def suite_lending():
    """Lending: watch reports and trades nothing; on buys baskets SIG lends on and completes holdings into baskets."""
    # 1. pieces: walking several books at once, the basket scan (NO baskets anywhere, YES only when SIG calls the group
    #    exhaustive and it holds every party)
    qty, cash, worst = trader.walk_basket([[(0.5, 100.0), (0.51, 1000.0)], [(0.47, 50.0), (0.475, 1000.0)]], 0.99, 1e9)
    check((qty, worst) == (1050, [0.51, 0.475]) and abs(cash - (50 * 0.97 + 50 * 0.975 + 950 * 0.985)) < 1e-6,
          "walk_basket: equal quantities on both legs while a pair costs <= 0.99 (%s at %s, %.1f)" % (qty, worst, cash))
    qty2, cash2, _ = trader.walk_basket([[(0.5, 100.0), (0.51, 1000.0)], [(0.47, 50.0), (0.475, 1000.0)]], 0.975, 1e9)
    qty3, cash3, _ = trader.walk_basket([[(0.5, 100.0)], [(0.47, 1000.0)]], 0.99, 48.5)
    check(qty2 == 100 and qty3 == 50 and cash3 <= 48.5 + 1e-9,
          "walk_basket stops at the price cap (%s) and the cash (%s)" % (qty2, qty3))
    ctx, ex, fv, by = lend_world(exhaustive=("New York Governor",))
    ny = [m.xid for m in ctx.members[by[("New York Governor", "R")].race]]
    mt = [m.xid for m in ctx.members[by[("Montana Senate", "R")].race]]
    ctx.lend.groups = [{"id": "ny", "exhaustive": True, "xids": ny},
                       {"id": "mt2", "exhaustive": True, "xids": [by[("Montana Senate", "R")].xid,
                                                                  by[("Montana Senate", "D")].xid]},
                       {"id": "mt", "exhaustive": False, "xids": mt}]
    found, linked = trader.scan_baskets(ctx, ex.p, 0.01)
    kinds = {(g["id"], k) for _, k, g in found}
    check(linked and ("ny", "yes") in kinds and ("mt", "no") in kinds and ("mt2", "yes") not in kinds,
          "scan: YES basket on exhaustive New York (asks add to 0.975), NO basket on Montana (bids 1.045), no YES "
          "basket on 2 of Montana's 3 parties: %s" % sorted(kinds))

    # 2. watch, SIG linking nothing: reports the baskets races would make, trades nothing, the core unchanged
    runs = {}
    for mode in ("off", "watch"):
        ctx, ex, fv, by = lend_world(mode=mode, linked=False)
        prev = {x: r["fv"] for x, r in fv.items()}
        for i in range(4):
            prev = trader.run_cycle(ctx, prev)
        runs[mode] = (ctx, ex, [[{k: v for k, v in o.items() if k != "expirationDate"} for o in b["orders"]]
                                for p, b in ex.posts if "orders" in b])
    ctx, ex, orders = runs["watch"]
    status = trader.STATUS_FILE.read_text()
    check(orders == runs["off"][2] and not multi(ex), "watch: the core's orders are exactly as with lending off (%d "
                                                      "batches); no basket orders" % len(orders))
    check(ctx.lend.state == "unlinked" and ex.reads["relationships"] == 1 and "races' baskets below" in status
          and "lending (watch only" in status, "watch: linked groups read once in 4 cycles; status: %s" % (
              [l for l in status.splitlines() if l.startswith("lending")][0][:170]))
    check(runs["off"][1].reads["relationships"] == 0, "lending off: SIG's relationships never read")

    # 3. watch, SIG linking every race and lending: noticed and logged, still nothing traded
    ctx, ex, fv, by = lend_world(mode="watch")
    prev = {x: r["fv"] for x, r in fv.items()}
    for i in range(3):
        prev = trader.run_cycle(ctx, prev)
    check(ctx.lend.state == "linked" and len(ctx.lend.groups) == len(ctx.members) and not multi(ex),
          "watch: SIG's %d linked groups noticed (%s), no basket bought" % (len(ctx.lend.groups), ctx.lend.note[:60]))

    # 4. on, SIG lending: a small first basket, then full size once SIG is seen lending; the core keeps its cash;
    #    the Georgia holding completed into baskets; the bot's equity = the account's true worth
    ctx, ex, fv, by = lend_world(mode="on")
    prev = {x: r["fv"] for x, r in fv.items()}
    eq0 = true_equity(ex, fv)
    prev = trader.run_cycle(ctx, prev)
    first = multi(ex)
    cost1 = sum(l["quantity"] * l["price"] for l in first[0]["legs"]) if first else 0
    check(len(first) == 1 and first[0]["executionMode"] == "allOrNone" and cost1 <= 200 + 1
          and {l["side"] for l in first[0]["legs"]} == {"no"} and len(first[0]["legs"]) == 3,
          "cycle 1: one small all-or-none basket first, NO on all 3 Rhode Island Governor parties (%.0f)" % cost1)
    reply = list(ex.keys.values())[0][1]["results"] if ex.keys else []
    freed = -sum(r["data"]["all"]["netBuyingPowerImpact"] for r in reply)
    check(ctx.lend.validated and sum(ex.owed.values()) > 0 and freed > 0,
          "SIG lent on it (%.0f drawn) and it freed buying power (%+.0f): it pays back more than it cost" % (
              sum(ex.owed.values()), freed))
    for i in range(6):
        prev = trader.run_cycle(ctx, prev)
    later = multi(ex)[1:]
    big = max((sum(l["quantity"] * l["price"] for l in b["legs"]) for b in later), default=0)
    ga, gad = by[("Georgia Governor", "R")], by[("Georgia Governor", "D")]
    check(ctx.lend.live and later and big > 1000, "SIG seen lending (%s); then full-size orders (%d, biggest "
                                                  "%.0f)" % (ctx.lend.note[:50], len(later), big))
    check(ex.hold[gad.xid] <= -3999 and ex.floor("g-Georgia Governor") >= 3999,
          "Georgia Governor NO-R 4,000 completed with NO-D %.0f: pays at least %.0f whoever wins" % (
              ex.hold[gad.xid], ex.floor("g-Georgia Governor")))
    core_buys = [o for _, b in ex.posts if "orders" in b for o in b["orders"] if o["action"] == "buy"]
    trader.lending_check(ctx)  # (each cycle reads SIG's lending picture before it plans)
    info = trader.make_plan(ctx, fv, prev, ex.p, *ex.state()[:3], ctx.news)[3]
    check(abs(info["equity"] - true_equity(ex, fv)) < 1 and info["equity"] >= eq0 - 1,
          "the bot's equity is the account's true worth net of the advance drawn (%.0f vs %.0f; %.0f before)" % (
              info["equity"], true_equity(ex, fv), eq0))
    cap, _, pos = trader.pot_money(ctx, info, ex.cash)
    unspent = max(0.0, cap - sum(c for _, c in pos.values()))
    check(abs(info["budget"] - max(0.0, ex.cash + ex.available_advance - unspent)) < 1 and ex.available_advance > 0
          and core_buys, "the core may spend what SIG would still lend: budget %.0f = cash %.0f + advance %.0f - what the "
                         "pot is owed %.0f; it kept buying (%d buys)" % (info["budget"], ex.cash, ex.available_advance,
                                                                       unspent, len(core_buys)))
    bad = [l for b in multi(ex) for l in b["legs"] if not trader.on_tick(l["price"]) or l["quantity"] < 1]
    check(not bad and not trader.STOP_FILE.exists(), "every leg on tick with a whole quantity; no stop")

    # 4b. a core order planned on a basket's markets before the basket filled (a swap sale of the leg being completed)
    #     is not sent: those markets wait for a fresh account read
    ctx2, ex2, fv2, by2 = lend_world(mode="on")
    ga2, gad2 = by2[("Georgia Governor", "R")], by2[("Georgia Governor", "D")]
    prev2 = {x: r["fv"] for x, r in fv2.items()}
    prev2 = trader.run_cycle(ctx2, prev2)  # the small first basket
    saved = trader.plan_swaps

    def sell_ga(*args, **kw):
        p = 1 - fv2[ga2.xid]["fv"]
        bet = Bet(ga2, False, p, 0.45, 0.45, 0.45 - p, 0.45, qty=1000, sell=True)
        bet.extra.update(swap=True, pot_qty=0, give=p / 0.45 - 1)
        return [bet]
    n2 = len(ex2.posts)
    try:
        trader.plan_swaps = sell_ga
        prev2 = trader.run_cycle(ctx2, prev2)
    finally:
        trader.plan_swaps = saved
    ga_sells = [o for _, b in ex2.posts[n2:] if "orders" in b for o in b["orders"]
                if o["exchangeId"] == ga2.xid and o["action"] == "sell"]
    completed = [b for b in multi(ex2, n2) if any(l["exchangeId"] == gad2.xid for l in b["legs"])]
    check(completed and not ga_sells and ex2.hold[ga2.xid] == -4000,
          "a swap sale of Georgia NO-R planned in the cycle its basket was completed: not sent (%d completions)" %
          len(completed))

    # 5. a basket's leg is never sold on its own: SIG bids well over fair for Georgia NO-R
    f = fv[ga.xid]["fv"]
    ex.p[ga.xid].update(bid=round(f - 0.03, 3), ask=round(f - 0.025, 3))  # NO-R sells at 1 - ask, ~2.5c over fair
    n = len(ex.posts)
    for i in range(3):
        prev = trader.run_cycle(ctx, prev)
    sold = [o for _, b in ex.posts[n:] if "orders" in b for o in b["orders"]
            if o["action"] == "sell" and o["exchangeId"] in (ga.xid, gad.xid)]
    swap_xids = {r["xid"] for r in trader.swap_candidates(ctx, fv, prev, ex.p, ex.state()[1], info["cands"], [],
                                                          ctx.news)[0]}
    check(not sold and ga.xid not in swap_xids and gad.xid not in swap_xids,
          "Georgia's legs kept although SIG pays over fair for one (no exit, no swap)")

    # 6. SIG links the markets but doesn't lend: one small basket shows it, then nothing more; the core unchanged
    ctx, ex, fv, by = lend_world(mode="on", lending=False)
    prev = {x: r["fv"] for x, r in fv.items()}
    for i in range(5):
        prev = trader.run_cycle(ctx, prev)
    check(len(multi(ex)) == 1 and ctx.lend.no_lending and ctx.lend.state == "off" and not ctx.lend.live,
          "no lending: %d basket order (the small first one), then none: %s" % (len(multi(ex)), ctx.lend.note[:70]))
    info = trader.make_plan(ctx, fv, prev, ex.p, *ex.state()[:3], ctx.news)[3]
    check(abs(info["equity"] - true_equity(ex, fv)) < 1, "no lending: equity as before (%.0f)" % info["equity"])

    # 7. SIG's book moved (all-or-none not filled): nothing bought, no pause, tried again next cycle
    ctx, ex, fv, by = lend_world(mode="on")
    prev = {x: r["fv"] for x, r in fv.items()}
    ex.reply = "miss"
    prev = trader.run_cycle(ctx, prev)
    missed = len(multi(ex))
    ex.reply = None
    prev = trader.run_cycle(ctx, prev)
    check(missed == 1 and not ctx.lend.paused and len(multi(ex)) == 2 and ctx.lend.validated,
          "all-or-none not filled: nothing bought, retried and filled next cycle")

    # 8. a reply that doesn't match the order: lending paused, the rest of the bot goes on
    for mode in ("short", "price"):
        ctx, ex, fv, by = lend_world(mode="on")
        prev = {x: r["fv"] for x, r in fv.items()}
        ex.reply = mode
        for i in range(3):
            prev = trader.run_cycle(ctx, prev)
        check(ctx.lend.paused and len(multi(ex)) == 1 and not trader.STOP_FILE.exists() and ctx.cycles == 3,
              "%s reply: lending paused (%s), no stop, cycles go on" % (mode, ctx.lend.paused[:60]))

    # 9. a basket order SIG never answered: resent with the same key (no second execution), everyone holds, then a
    #    fresh read shows the basket
    ctx, ex, fv, by = lend_world(mode="on")
    prev = {x: r["fv"] for x, r in fv.items()}
    ex.reply = "lost"
    prev = trader.run_cycle(ctx, prev)
    keys = {b["idempotencyKey"] for b in multi(ex)}
    held = ctx.unsure_until > time.monotonic()
    n_batch = sum(1 for p, _ in ex.posts if p.endswith("batch"))
    prev = trader.run_cycle(ctx, prev)
    check(len(multi(ex)) >= 2 and len(keys) == 1 and held and sum(1 for p, _ in ex.posts if p.endswith("batch")) == n_batch
          and len(ex.keys) == 1, "unanswered basket: resent %d times with one key, executed once, all trading held" % (
              len(multi(ex)) - 1))
    ex.reply = None
    ctx.unsure_until = time.monotonic() - 1
    prev = trader.run_cycle(ctx, prev)
    check(ctx.lend.floor_xids and not ctx.lend.paused, "after the hold the basket shows in SIG's collateral")

    # 10. a dry run plans baskets and sends none; SIG busy (429) just waits a cycle
    ctx, ex, fv, by = lend_world(mode="on")
    ctx.args.dry_run = True
    prev = {x: r["fv"] for x, r in fv.items()}
    for i in range(2):
        prev = trader.run_cycle(ctx, prev)
    check(not multi(ex), "dry run: no basket order sent")
    ctx, ex, fv, by = lend_world(mode="on")
    prev = {x: r["fv"] for x, r in fv.items()}
    ex.reply = "busy"
    prev = trader.run_cycle(ctx, prev)
    ex.reply = None
    prev = trader.run_cycle(ctx, prev)
    check(len(multi(ex)) == 2 and ctx.lend.validated and not ctx.lend.paused, "429 on a basket: tried again next cycle")

    # 11. SIG's lending reads failing never stop a cycle
    ctx, ex, fv, by = lend_world(mode="on")

    def down():
        raise sig_discover.ApiError(503, "UNAVAILABLE", "graph unavailable", path="/relationships")
    ex.relationships = down
    prev = {x: r["fv"] for x, r in fv.items()}
    for i in range(2):
        prev = trader.run_cycle(ctx, prev)
    check(ctx.cycles == 2 and ctx.lend.state is None and not multi(ex), "relationships unavailable: cycles go on, "
                                                                        "nothing traded")

    # --- from the review
    # 12. watch never changes what the core does, even with a basket held and SIG lending on it: no locks, no spending
    #     the advance - the same orders as with lending off (Georgia NO-R sold when SIG pays over fair)
    runs = {}
    for mode in ("off", "watch"):
        ctx, ex, fv, by = lend_world(mode=mode)
        ga, gad = by[("Georgia Governor", "R")], by[("Georgia Governor", "D")]
        ex.hold[gad.xid], ex.cost[gad.xid] = -2000.0, 1110.0  # NO on both parties: a basket with a payout floor
        f = fv[ga.xid]["fv"]
        ex.p[ga.xid].update(bid=round(f - 0.03, 3), ask=round(f - 0.025, 3))  # SIG pays ~2.5c over fair for NO-R
        adv0 = ex.available_advance  # what SIG would lend on the pair before the run
        prev = {x: r["fv"] for x, r in fv.items()}
        for i in range(4):
            prev = trader.run_cycle(ctx, prev)
        runs[mode] = ([[{k: v for k, v in o.items() if k != "expirationDate"} for o in b["orders"]]
                       for p, b in ex.posts if "orders" in b], adv0, ctx)
    ga_sold = [o for b in runs["watch"][0] for o in b if o["exchangeId"] == ga.xid and o["action"] == "sell"]
    check(runs["watch"][0] == runs["off"][0] and ga_sold and runs["watch"][1] > 0 and not multi(ex),
          "watch with a basket held and SIG lending %.0f on it: the same %d batches as lending off (Georgia NO-R sold)"
          % (runs["watch"][1], len(runs["watch"][0])))

    # 13. what SIG lent on a link the bot doesn't use still comes off the equity; outcomes given as option labels
    ctx, ex, fv, by = lend_world(mode="watch")
    ex.rel_type = "boolean_expression"
    ga, gad = by[("Georgia Governor", "R")], by[("Georgia Governor", "D")]
    ex.hold[gad.xid], ex.cost[gad.xid] = -4000.0, 2220.0
    ex.owed["g-Georgia Governor"] = 1500.0  # SIG lent on the pair by itself when a buy needed it
    prev = {x: r["fv"] for x, r in fv.items()}
    trader.lending_check(ctx)
    info = trader.make_plan(ctx, fv, prev, ex.p, *ex.state()[:3], ctx.news)[3]
    check(not ctx.lend.groups and ctx.lend.outstanding == 1500 and abs(info["equity"] - true_equity(ex, fv)) < 1,
          "SIG lent %.0f on a link the bot doesn't use: equity %.0f = the true worth %.0f" % (
              ctx.lend.outstanding, info["equity"], true_equity(ex, fv)))
    ctx, ex, fv, by = lend_world(mode="watch")
    ex.labels = True
    trader.lending_check(ctx)
    check(len(ctx.lend.groups) == len(ctx.members), "node outcomes given as option labels: %d groups still recognised"
          % len(ctx.lend.groups))

    # 14. SIG stops lending new money (what it lent stays owed): the next filled basket shows it, then no more baskets
    ctx, ex, fv, by = lend_world(mode="on")
    prev = {x: r["fv"] for x, r in fv.items()}
    for i in range(3):
        prev = trader.run_cycle(ctx, prev)
    full = ctx.lend.confirmed and ctx.lend.validated
    ex.lending = False
    n = len(ex.posts)
    for i in range(5):
        prev = trader.run_cycle(ctx, prev)
    check(full and len(multi(ex, n)) <= 1 and ctx.lend.no_lending and not ctx.lend.confirmed,
          "lending stopped: %d basket after it (which showed it), then none: %s" % (len(multi(ex, n)),
                                                                                     lending_note(ctx)))

    # 15. SIG reporting no collateral rows and lending nothing: the first small basket's reply shows it (no repeated
    #     trials); answers lost every time: at most LEND_MAX_TRIALS small baskets in all, each held 90+ s
    ctx, ex, fv, by = lend_world(mode="on", lending=False)
    ex.no_rows = True
    prev = {x: r["fv"] for x, r in fv.items()}
    for i in range(6):
        prev = trader.run_cycle(ctx, prev)
    check(len(multi(ex)) == 1 and ctx.lend.no_lending, "no collateral rows, no lending: 1 small basket, then none")
    ctx, ex, fv, by = lend_world(mode="on")
    ex.reply = "lost"
    prev = {x: r["fv"] for x, r in fv.items()}
    holds = []
    for i in range(6):
        prev = trader.run_cycle(ctx, prev)
        holds.append(ctx.unsure_until - time.monotonic())
        ctx.unsure_until = time.monotonic() - 1
    keys = {b["idempotencyKey"] for b in multi(ex)}
    check(len(keys) == trader.LEND_MAX_TRIALS == ctx.lend.trials and min(h for h in holds if h > 0) >= 90,
          "answers lost: %d small baskets in all (cap %d), each holding all trading %.0f+ s" % (
              len(keys), trader.LEND_MAX_TRIALS, min(h for h in holds if h > 0)))

    # 16. with --lending on, what SIG would lend counts as cash for the pot too (news and dips keep their share)
    ctx, ex, fv, by = lend_world(mode="on")
    prev = {x: r["fv"] for x, r in fv.items()}
    for i in range(3):
        prev = trader.run_cycle(ctx, prev)
    ex.cash = 0.0
    trader.lending_check(ctx)
    info = trader.make_plan(ctx, fv, prev, ex.p, *ex.state()[:3], ctx.news)[3]
    cap, free, pos = trader.pot_money(ctx, info, ex.cash + ex.available_advance)
    check(abs(info["news_budget"] - ex.available_advance) < 1 and free > 0,
          "cash 0, SIG would lend %.0f: news budget %.0f, pot free %.0f" % (ex.available_advance, info["news_budget"],
                                                                           free))

    # 17. a basket that executed with a mismatched reply still keeps the core off its markets that cycle
    ctx2, ex2, fv2, by2 = lend_world(mode="on")
    ga2, gad2 = by2[("Georgia Governor", "R")], by2[("Georgia Governor", "D")]
    prev2 = {x: r["fv"] for x, r in fv2.items()}
    prev2 = trader.run_cycle(ctx2, prev2)
    ex2.reply = "price"
    saved = trader.plan_swaps
    n2 = len(ex2.posts)
    try:
        trader.plan_swaps = sell_ga  # (it reads this test's fv2 and ga2)
        prev2 = trader.run_cycle(ctx2, prev2)
    finally:
        trader.plan_swaps = saved
    ga_sells = [o for _, b in ex2.posts[n2:] if "orders" in b for o in b["orders"]
                if o["exchangeId"] == ga2.xid and o["action"] == "sell"]
    check(ctx2.lend.paused and not ga_sells and ex2.hold[ga2.xid] == -4000,
          "completion executed with a mismatched reply: lending paused, Georgia NO-R not sold that cycle")

    # 18. SIG turning a basket down outright: that group rests and the next one is tried; allOrNone not available:
    #     lending paused; a 200 without results: held like an unanswered order
    ctx, ex, fv, by = lend_world(mode="on")
    prev = {x: r["fv"] for x, r in fv.items()}
    ex.reply = "refuse"
    prev = trader.run_cycle(ctx, prev)
    ex.reply = None
    prev = trader.run_cycle(ctx, prev)
    first, second = ({ctx.by_xid[l["exchangeId"]].race_name for l in b["legs"]} for b in multi(ex)[:2])
    check(first == {"Rhode Island Governor"} and second == {"Montana Senate"} and not ctx.lend.paused,
          "refused basket: Rhode Island Governor rests, Montana Senate tried next")
    ctx, ex, fv, by = lend_world(mode="on")
    ex.reply = "nomode"
    prev = trader.run_cycle(ctx, {x: r["fv"] for x, r in fv.items()})
    check(ctx.lend.paused and "executionMode" in ctx.lend.paused, "all-or-none not available: lending paused")
    ctx, ex, fv, by = lend_world(mode="on")
    ex.reply = "empty200"
    prev = trader.run_cycle(ctx, {x: r["fv"] for x, r in fv.items()})
    check(ctx.unsure_until - time.monotonic() >= 90, "a 200 without results: all trading held like an unanswered order")

    # 19. only the part of a holding that is in a basket SIG lent on is kept; watch or practice keep nothing
    ctx, ex, fv, by = lend_world(mode="on")
    ga, gad = by[("Georgia Governor", "R")], by[("Georgia Governor", "D")]
    hold = {ga.xid: -10000.0, gad.xid: -500.0}
    ctx.lend.components = [{"xids": {ga.xid, gad.xid}, "floor": 500.0, "owed": 100.0}]
    lk = (trader.locked_qty(ctx, ga.xid, hold), trader.locked_qty(ctx, gad.xid, hold))
    ctx.lend.components[0]["owed"] = 0.0
    free_when_nothing_owed = trader.locked_qty(ctx, ga.xid, hold)
    ctx.lend.components[0]["owed"] = 100.0
    ctx.lend.mode = "watch"
    in_watch = trader.locked_qty(ctx, ga.xid, hold)
    ctx.lend.mode = "on"
    ctx.args.live = False
    in_practice = (trader.locked_qty(ctx, ga.xid, hold), trader.lend_owed(ctx), trader.lend_spendable(ctx))
    ctx.args.live = True
    check(lk == (500, 500) and free_when_nothing_owed == 0 and in_watch == 0 and in_practice == (0, 0, 0),
          "locks: 500 of NO-R 10,000 / NO-D 500 kept; none with nothing lent, in watch or in practice")
    ex.hold[ga.xid], ex.hold[gad.xid] = -10000.0, -500.0
    f = fv[ga.xid]["fv"]
    ex.p[ga.xid].update(bid=round(f - 0.03, 3), ask=round(f - 0.025, 3))
    prevf = {x: r["fv"] for x, r in fv.items()}
    exits = trader.make_plan(ctx, fv, prevf, ex.p, *ex.state()[:3], ctx.news)[0]
    ga_exit = [b for b in exits if b.m.xid == ga.xid]
    check(ga_exit and ga_exit[0].qty == 9500, "SIG over fair for Georgia NO-R: the 9,500 outside the basket sold (%s)"
          % [b.qty for b in ga_exit])

    # 20. at most LEND_BOOK_READS order-book reads a cycle for baskets
    ctx, ex, fv, by = lend_world(mode="on")
    prev = {x: r["fv"] for x, r in fv.items()}
    for i in range(2):
        prev = trader.run_cycle(ctx, prev)
    trader.lending_check(ctx)
    info = trader.make_plan(ctx, fv, prev, ex.p, *ex.state()[:3], ctx.news)[3]
    ctx.lend.scan = trader.scan_baskets(ctx, ex.p, 0.0)
    n0 = ex.book_reads
    trader.plan_lending(ctx, fv, ex.p, ex.state()[1], info)
    check(ctx.lend.confirmed and 0 < ex.book_reads - n0 <= trader.LEND_BOOK_READS,
          "%d book reads for baskets in a cycle (cap %d)" % (ex.book_reads - n0, trader.LEND_BOOK_READS))


    # 21. (re-check) NO-R held in every two-party race: completions and baskets share the cycle (completions at most
    #     half the orders and reads); completions that can't happen at their price use no book read at all
    ctx, ex, fv, by = lend_world(mode="on")
    prev = {x: r["fv"] for x, r in fv.items()}
    for i in range(2):
        prev = trader.run_cycle(ctx, prev)
    pairs = [ms for ms in ctx.members.values() if len(ms) == 2 and ms[0].race_name != "Georgia Governor"]
    for ms in pairs:
        r = next(m for m in ms if m.party == "R")
        ex.hold[r.xid], ex.cost[r.xid] = -1000.0, 500.0
    trader.lending_check(ctx)
    info = trader.make_plan(ctx, fv, prev, ex.p, *ex.state()[:3], ctx.news)[3]
    ctx.lend.scan = trader.scan_baskets(ctx, ex.p, 0.01)
    n0 = ex.book_reads
    plan = trader.plan_lending(ctx, fv, ex.p, ex.state()[1], info)
    kinds = [b.kind for b in plan]
    check(ctx.lend.confirmed and 0 < kinds.count("complete") <= 2 and len(kinds) > kinds.count("complete")
          and ex.book_reads - n0 <= trader.LEND_BOOK_READS,
          "%d one-sided pairs: %s planned with %d book reads" % (len(pairs), ", ".join(kinds), ex.book_reads - n0))
    saved_p = {x: dict(v) for x, v in ex.p.items()}
    for ms in pairs:  # SIG now wants ~10c over fair for the completing leg (NO on D) wherever the price grid allows
        d = next(m for m in ms if m.party == "D")
        bid = max(0.005, trader.floor_tick(fv[d.xid]["fv"] - 0.10))
        ex.p[d.xid].update(bid=bid, ask=round(bid + 0.005, 3))
    hold = ex.state()[1]
    viable = 0  # completions worth it at SIG's best price, by the bot's own rule
    for g in ctx.lend.groups:
        nos = [-hold.get(x, 0.0) for x in g["xids"]]
        if len(g["xids"]) != 2 or min(nos) < 0 or abs(nos[0] - nos[1]) < 1:
            continue
        x = g["xids"][0 if nos[0] < nos[1] else 1]
        viable += trader.completion_value(ctx, 1 - fv[x]["fv"], 1 - ex.p[x]["bid"]) >= -1e-9
    n0 = ex.book_reads
    trader.plan_completions(ctx, fv, ex.p, hold, 1e9, 99, lambda x: ex.book(x), {"left": 99}, time.time(), 99)
    ex.p = saved_p
    check(ex.book_reads - n0 == viable < len(pairs), "completions that can't happen at SIG's best price use no book "
                                                      "read: %d reads for %d of %d pairs worth completing" % (
                                                          ex.book_reads - n0, viable, len(pairs)))

    # 22. (re-check) the cap on what SIG has lent holds within a cycle too
    ctx, ex, fv, by = lend_world(mode="on")
    prev = {x: r["fv"] for x, r in fv.items()}
    for i in range(2):
        prev = trader.run_cycle(ctx, prev)
    trader.lending_check(ctx)
    info = trader.make_plan(ctx, fv, prev, ex.p, *ex.state()[:3], ctx.news)[3]
    ctx.args.lending_max_owed = (ctx.lend.outstanding + 1500.0) / info["equity"]  # 1,500 of room left
    plan = trader.plan_lending(ctx, fv, ex.p, ex.state()[1], info)
    ctx.args.lending_max_owed = 1.0
    check(plan and sum(b.cash for b in plan) <= 1500 + 1, "1,500 of room under the lending cap: %d orders for %.0f" % (
        len(plan), sum(b.cash for b in plan)))

    # 23. (re-check) before SIG is seen lending, a completion as the first small order must be worth its price on its
    #     own (the money it would free isn't sure yet): Georgia NO-D at 1.2c over fair is not bought as a trial
    ctx, ex, fv, by = lend_world(mode="on")
    ctx.lend.scan = ([], True)  # no basket on offer
    trader.lending_check(ctx)
    info = trader.make_plan(ctx, fv, {x: r["fv"] for x, r in fv.items()}, ex.p, *ex.state()[:3], ctx.news)[3]
    plan = trader.plan_completions(ctx, fv, ex.p, ex.state()[1], 200.0, 1, lambda x: ex.book(x), {"left": 12},
                                   time.time(), 12)
    ctx.lend.confirmed = ctx.lend.validated = True
    plan_full = trader.plan_completions(ctx, fv, ex.p, ex.state()[1], 5000.0, 1, lambda x: ex.book(x), {"left": 12},
                                        time.time(), 12)
    check(not plan and plan_full and plan_full[0].legs[0][0].race_name == "Georgia Governor",
          "Georgia completion (1.2c over fair, frees money): not a trial; bought once SIG is seen lending")


def lending_note(ctx):
    return ctx.lend.note[:80]


if __name__ == "__main__":
    trader.RESEND_WAITS = (0.01, 0.02, 0.04)  # resends of unanswered batches without the real 1-2-4 s waits
    suite_planning()
    suite_safeguards()
    suite_live_loop()
    suite_news()
    suite_positions()
    suite_threads()
    suite_dips()
    suite_pot()
    suite_swaps()
    suite_lending()
    print("\n%d checks, %d failed" % (len(RESULTS), RESULTS.count(False)))
    sys.exit(0 if all(RESULTS) else 1)
