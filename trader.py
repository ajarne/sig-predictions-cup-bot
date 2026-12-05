#!/usr/bin/env python3
"""
trader.py - keeps a fractional-Kelly portfolio of SIG Predictions Cup bets priced off Kalshi and Polymarket, and
reacts within seconds when those outside prices move and SIG hasn't followed.

PRACTICE MODE IS THE DEFAULT. It reads everything live but sends no orders: each intended order is "filled" against
SIG's current order book and kept in a paper portfolio (data/trader/paper.json). --live sends real orders (the first
one enrols the account in the tournament); --dry-run reads the real account and plans but sends nothing.

Prices: a WebSocket streams every Polymarket book and Kalshi's books are fetched every 3 s (feeds.py). If the feeds
are down, the main cycle falls back to fetching both by REST. A fair value is the depth-weighted mid of the two
venues, rescaled so a race's parties add to 1 when every party is priced and they nearly do; it is "trusted" when
the venues agree (--max-disagree), the race adds up, and both venues answered for most markets.

Money is split three ways (fractions of what has been paid in, ~100k):
  core     everything above --reserve (20%): the main portfolio, built and kept by the 20 s cycle. It may spend any
           cash the pot isn't owed (the pot's capital minus what its open positions cost), so money from the core's
           own sales is reused at once
  pot      the next --reserve minus --news-reserve (10%): the opportunity pot for news gaps and SIG-only dips,
           each buy sized at --pot-kelly (half) Kelly on the pot's own wealth, reused when SIG catches up
  election --news-reserve (10%): never spent by the bot

Every --interval seconds (the main cycle):
  1. Fair values, SIG best bid/ask for every exchange (3 reads), plus cash, holdings and open orders (live). Leftover
     open orders are cancelled and that cycle doesn't trade.
  2. Exits: sell a holding when SIG bids more for it than its trusted fair value plus --exit-edge (now and one cycle
     ago); sell a news position once SIG pays within --news-take of fair value (and at least --news-min-gain over
     what it cost), which frees the news money for the next event.
  3. Entries: every YES or NO bet priced at least --min-edge below its trusted fair value, now and one cycle ago.
     Stakes maximise expected CRRA utility with risk aversion 1/--kelly over --scenarios simulated elections
     (sizing.py), counting what is already held, using only core money. --race-cap (30%) is only a safety net
     against bad data; at 10% Kelly no race comes near it at today's prices.
  4. Orders: limit prices that keep at least --min-edge on every fill and are at most two ticks worse than the best
     price; only what the book can fill at once, within the stake; they expire after --expire seconds anyway. At most
     --max-spend of new buys per cycle and 50 orders per batch.
  5. Swaps, when there is no money left to spend: what selling each holding gives up (fair value over SIG's bid) is
     compared with what the best bets on offer return (fair value over SIG's price). A holding that gives up at least
     --swap-margin (3 points) less, two cycles in a row, is sold at SIG's bid if the Kelly sizing and risk model agree:
     selling it and putting the money into the best bets (sized as the core would) must gain at least --swap-margin
     of the money moved in expectation, and something after risk. The buys follow next cycle; pot money stays in the
     pot (those buys join its ledger). Capped per cycle and per day; a market sold isn't bought back for a while.
  6. Lending (--lending, default watch). SIG can link markets at most one of which wins (a race's parties) and lend
     back at once the guaranteed payout of a basket of them: NO on every party pays at least n - 1 whoever wins.
     watch: reads every --lending-every seconds whether SIG links any and lends, reports the baskets on offer, trades
     nothing and changes nothing the core does (only what SIG may have lent on its own comes off the equity). on: as
     soon as SIG links markets, a few small baskets (--lending-trial) show whether it lends on them; if it does, it
     completes holdings into baskets (freeing their money) and buys baskets that cost at least --lending-min-margin
     less than they surely pay (one all-or-none multi-leg order each), until what it has lent reaches
     --lending-max-owed of the equity. What SIG would still lend counts as cash for the core and the pot; what it has
     lent is owed out of the payouts. A basket's legs are never sold on their own. If SIG lends nothing on a filled
     basket, baskets stop; an unexpected reply pauses lending; neither stops the rest of the bot.
Every --tick seconds, on a thread of its own so a slow main cycle never delays it (news):
  A market's fair value has moved at least --news-move against its median over the past hour (every venue that
  prices it moved the same way) and this has lasted --news-confirm seconds. Then:
   - if SIG still leaves at least --min-edge on the side the news favours: read SIG's book, size the bet with the
     Kelly maths on the pot's own wealth (--pot-kelly, counting what the pot holds), send it, record it in the
     news ledger (data/trader/news*.json);
   - if the news went against a position we hold and SIG still pays more for it than its new fair value plus
     --exit-edge: sell the whole position at once.
  SIG-only dips, checked on every new SIG price read: a side's SIG price fell at least --dip-move below its median of
  the past hour and sits at least --dip-edge under fair value while Kalshi/Polymarket stayed put, on two reads in a
  row -> bought the same way from the same pot, recycled like news.
  If SIG is busy (its reads take longer than --sig-patience), it tries again after --news-retry seconds, backing off.
  The two threads never trade at the same time (one lock, never held while the main cycle waits on SIG), and the main
  cycle doesn't trade on an account read that a news trade has overtaken. SIG being busy or unreachable skips a cycle
  but never ends the bot. A batch SIG doesn't answer is sent again unchanged with the same idempotency key (the API's
  rule); if it still has no answer, nobody trades until those orders have expired and the account shows the result.
Live safety: the first order of each kind (buy/sell x YES/NO) goes alone and small (--trial-stake), and every reply
is checked against what was sent (side, action, price, quantity, fill price, cost); any mismatch cancels everything
and stops the bot.

Logs: data/trader/YYYYMMDD.jsonl, data/trader/status.txt (latest picture), stdout (one line per cycle).
Stop: Ctrl+C or create data/trader/STOP (live: cancels open orders first).  --cancel-all cancels every open order.

Run:  python3 trader.py                     practice
      python3 trader.py --dry-run --once     one cycle on the real account, nothing sent
      python3 trader.py --live               real orders
"""

import argparse
import contextlib
import datetime as dt
import http.client
import json
import math
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace

import numpy as np

from fair_value import combine, venue_quote
from matching import parse_party, parse_race, race_label
from sig_discover import CONFIG_FILE, DATA_DIR, DEFAULT_BASE, ApiError, connect, num, utc_now, write_json
from sizing import BETA_CONTROL, BETA_RACE, Scenarios, optimise
from venues import KALSHI_BASES, Http, Polymarket, VenueError, parse_kalshi_book

TICK = 0.005
MAX_BATCH = 50
# An order batch answered with one of these may or may not have been placed (503 = incomplete, 502 =
# ORDER_STATUS_UNKNOWN, 409 REQUEST_IN_FLIGHT, 0/500/504 = no answer). The API's rule: send the identical payload again
# with the same idempotency key; SIG then finishes it or returns its result. (429: nothing was placed.)
UNSURE_STATUSES = (0, 409, 500, 502, 503, 504)  # 409: only REQUEST_IN_FLIGHT; 429 means nothing was placed
RESEND_WAITS = (1.0, 2.0, 4.0)  # seconds before each resend of an unanswered batch (same key)
UNSURE_MARGIN = 20.0            # still unanswered: no trading for --expire + this many seconds (the orders expire)
TRADER_DIR = DATA_DIR / "trader"
STOP_FILE = TRADER_DIR / "STOP"
PAPER_FILE = TRADER_DIR / "paper.json"
STATUS_FILE = TRADER_DIR / "status.txt"


def log(msg=""):
    sys.stdout.write(str(msg) + "\n")  # one write per line, so lines from the two threads never interleave
    sys.stdout.flush()


def transient(e):
    """SIG busy, rate limited, slow or unreachable: worth trying again with fresh data, not a reason to stop."""
    if isinstance(e, ApiError):
        return e.status in (429, 500, 502, 503, 504) or e.code in ("NETWORK", "GAVE_UP", "DEADLINE")
    if isinstance(e, urllib.error.HTTPError):  # a URLError too, but only these statuses mean "busy"
        return e.code in (429, 500, 502, 503, 504)
    return isinstance(e, (ConnectionError, TimeoutError, urllib.error.URLError, http.client.HTTPException))


def sig_patience(ctx, seconds):
    """Reads from this thread give up after `seconds` when SIG is busy (a no-op for test doubles)."""
    c = getattr(ctx.sig, "c", None)
    return c.deadline(seconds) if hasattr(c, "deadline") else contextlib.nullcontext()


def floor_tick(p):
    return round(math.floor(p / TICK + 1e-9) * TICK, 3)


def ceil_tick(p):
    return round(math.ceil(p / TICK - 1e-9) * TICK, 3)


def on_tick(p):
    return p is not None and 0.005 - 1e-9 <= p <= 0.995 + 1e-9 and abs(p / TICK - round(p / TICK)) < 1e-6


def money(x):
    return "{:,.0f}".format(x)


# --------------------------------------------------------------------------- universe

@dataclass
class Market:
    xid: str
    mid: str
    title: str
    race: tuple
    race_name: str
    party: str
    control: bool
    kalshi: str = None
    poly: str = None


def load_universe():
    path = DATA_DIR / "mapping.json"
    if not path.exists():
        raise SystemExit("data/mapping.json is missing: run fair_value.py first.")
    mapping = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for r in mapping.get("markets") or []:
        title = r.get("title") or ""
        race = parse_race(title)
        party = r.get("party") or parse_party(title)
        if not race or not party or not r.get("sigExchangeId"):
            continue
        key = (race["office"], race["state"], race["district"], bool(race.get("special")))
        name = race_label(race["office"], race["state"], race["district"]) + (" (special)" if race.get("special") else "")
        out.append(Market(xid=str(r["sigExchangeId"]), mid=str(r.get("sigMarketId")), title=title, race=key,
                          race_name=name, party=party, control=race["office"].endswith("_control"),
                          kalshi=(r.get("kalshi") or {}).get("id"), poly=(r.get("polymarket") or {}).get("id")))
    return out, mapping.get("generatedAt")


# --------------------------------------------------------------------------- fair values

class FairValues:
    def __init__(self, markets, band, max_spread, max_disagree):
        self.markets = markets
        self.band, self.max_spread, self.max_disagree = band, max_spread, max_disagree
        self.kalshi = Http("Kalshi", per_second=5)
        self.kbase = KALSHI_BASES[0]
        self.poly = Polymarket(per_second=5, log=lambda m: None)
        self.errors, self.degraded, self.coverage = [], "", {}
        self.k_want = sorted({m.kalshi for m in markets if m.kalshi})
        self.p_want = sorted({m.poly for m in markets if m.poly})

    def kalshi_books(self, tickers):
        books = {}
        for i in range(0, len(tickers), 100):
            q = urllib.parse.urlencode([("tickers", t) for t in tickers[i:i + 100]])
            r = None
            for base in [self.kbase] + [b for b in KALSHI_BASES if b != self.kbase]:
                try:
                    r = self.kalshi.request("GET", base + "/markets/orderbooks?" + q)
                    self.kbase = base
                    break
                except VenueError as e:
                    self.errors.append(str(e)[:200])
            for ob in (r or {}).get("orderbooks") or []:
                if ob.get("ticker"):
                    books[ob["ticker"]] = parse_kalshi_book({"orderbook_fp": ob.get("orderbook_fp") or {}})
        return books

    def refresh(self):
        """Fetch both venues by REST, then compute."""
        self.errors = []
        try:
            kb = self.kalshi_books(self.k_want)
        except (VenueError, OSError, http.client.HTTPException, ValueError) as e:
            kb = {}
            self.errors.append("Kalshi: %s" % str(e)[:200])
        try:
            pb = self.poly.books(self.p_want)
        except (VenueError, OSError, http.client.HTTPException, ValueError) as e:
            pb = {}
            self.errors.append("Polymarket: %s" % str(e)[:200])
        return self.compute(kb, pb, keep_errors=True)

    def compute(self, kb, pb, keep_errors=False):
        """Fair values from Kalshi books kb {ticker: book} and Polymarket books pb {token: book}."""
        if not keep_errors:
            self.errors = []
        self.coverage = {"kalshi": (sum(1 for t in self.k_want if kb.get(t) is not None), len(self.k_want)),
                         "polymarket": (sum(1 for t in self.p_want if pb.get(t) is not None), len(self.p_want))}
        self.degraded = "; ".join("%s answered for %d of %d markets" % (v, got, want)
                                  for v, (got, want) in self.coverage.items() if want and got < 0.5 * want)
        out = {}
        for m in self.markets:
            kq = venue_quote(kb.get(m.kalshi), self.band, self.max_spread) if m.kalshi else None
            pq = venue_quote(pb.get(m.poly), self.band, self.max_spread) if m.poly else None
            fv, shares = combine({"kalshi": (kq, None), "polymarket": (pq, None)}, "depth")
            k_ok, p_ok = bool(kq and kq.get("ok")), bool(pq and pq.get("ok"))
            rec = {"raw": fv, "fv": fv, "k": kq["mid"] if k_ok else None, "p": pq["mid"] if p_ok else None,
                   "wk": shares.get("kalshi"), "ok": fv is not None, "why": "" if fv is not None else "no usable book"}
            if k_ok and p_ok and abs(kq["mid"] - pq["mid"]) > self.max_disagree:
                rec.update(ok=False, why="Kalshi %.3f vs Polymarket %.3f" % (kq["mid"], pq["mid"]))
            if self.degraded and rec["ok"]:
                rec.update(ok=False, why=self.degraded)
            out[m.xid] = rec
        # a race's parties should add to about 1: rescale when every party is priced and they nearly do,
        # block trading when they clearly don't
        races = defaultdict(list)
        for m in self.markets:
            races[m.race].append(m)
        for race, ms in races.items():
            have = [m for m in ms if out[m.xid]["raw"] is not None]
            if not have:
                continue
            tot = sum(out[m.xid]["raw"] for m in have)
            complete = len(have) == len(ms) and len(ms) >= 2
            scale = 1.0 / tot if complete and tot >= 0.97 else (1.0 / tot if tot > 1.0 else 1.0)
            bad = tot > 1.05 or (complete and tot < 0.90)
            for m in have:
                rec = out[m.xid]
                rec["fv"] = min(1.0, rec["raw"] * scale)
                rec["race_sum"] = round(tot, 4)
                if bad and rec["ok"]:
                    rec.update(ok=False, why="race fair values add to %.2f" % tot)
        return out


def current_fair_values(ctx):
    """From the live feeds when they're healthy, otherwise by REST."""
    if ctx.feeds is not None:
        kb, pb, health = ctx.feeds.snapshot()
        ctx.feed_health = health
        fv = ctx.fair.compute(kb, pb)
        if not ctx.fair.degraded:
            return fv, "live"
    return ctx.fair.refresh(), "REST"


# --------------------------------------------------------------------------- SIG

class Sig:
    def __init__(self, client, tinfo, write_gap=2.5):
        self.c = client
        self.tinfo = tinfo
        self.slug, self.tid = tinfo["slug"], tinfo["id"]
        self.write_gap = write_gap
        self.last_write = 0.0
        self._write_pace = threading.Lock()
        self._mine = threading.local()

    @property
    def lot_sides(self):
        """{xid: lot sides} from this thread's latest state() read, so they always match the holdings it returned."""
        return getattr(self._mine, "lot_sides", {})

    def prices(self, xids):
        out = {}
        for i in range(0, len(xids), 100):
            r = self.c.get("/exchanges/prices", {"ids": ",".join(xids[i:i + 100]), "tournamentId": self.tid}) or {}
            for q in r.get("data") or []:
                out[str(q.get("exchangeId"))] = {"bid": num(q.get("bestBid")), "ask": num(q.get("bestAsk")),
                                                 "last": num(q.get("latestPrice"))}
        return out

    def book(self, xid):
        r = self.c.get("/exchanges/%s/orderbook" % xid, {"tournamentId": self.tid}) or {}

        def lv(levels):
            out = []
            for l in levels or []:
                p, q = (num(l.get("price")), num(l.get("quantity"))) if isinstance(l, dict) else (num(l[0]), num(l[1]))
                if p is not None and q:
                    out.append((p, q))
            return out
        return sorted(lv(r.get("bids")), reverse=True), sorted(lv(r.get("asks")))

    @property
    def available_advance(self):
        """The available ALL advance from this thread's latest state() read (0 while SIG lends nothing)."""
        return getattr(self._mine, "advance", 0.0)

    def account(self):
        return self.c.get("/account", {"tournamentId": self.tid}) or {}

    def relationships(self):
        """SIG's relationships linking markets in this tournament (every page)."""
        return self.c.paged("/relationships", {"tournamentId": self.tid, "limit": 100})

    def collateral(self):
        """Our linked groups' guaranteed payout floors and advances drawn, and the total advance available."""
        return self.c.get("/portfolio/collateral", {"tournamentId": self.tid}) or {}

    def state(self):
        """cash, {xid: signed quantity (+YES / -NO)}, {xid: cost basis}, open orders"""
        cash = None
        self._mine.advance = 0.0
        try:
            acct = self.account()
            cash = num(acct.get("balance"))
            self._mine.advance = num(acct.get("availableAdvance")) or 0.0
        except ApiError as e:
            if e.status != 403:
                raise
        if cash is None:  # not a member yet: the tournament read reports the seed balance
            tour = self.c.get("/tournaments/%s" % urllib.parse.quote(self.slug, safe="")) or {}
            cash = num(tour.get("myBalance"))
        if cash is None:
            raise ApiError(0, "NO_BALANCE", "could not read the cash balance", path="/account")
        seed = num(self.tinfo.get("initialBalance")) or 100000.0
        fresh = abs(cash - seed) < 0.01  # untouched seed balance: probably not enrolled yet
        try:
            pos = self.c.get("/tournaments/%s/portfolio/positions" % urllib.parse.quote(self.slug, safe="")) or {}
        except ApiError as e:
            if e.status not in (403, 404) or not fresh:
                raise  # an enrolled account must be able to read its positions: don't trade blind
            pos = {}
        holdings, cost, lot_sides = {}, {}, {}
        for p in pos.get("positions") or []:
            q = num(p.get("quantity")) or 0.0
            if p.get("settled") or abs(q) < 1e-9:
                continue
            xid = str(p.get("exchangeId"))
            holdings[xid] = q
            cost[xid] = abs(num(p.get("costBasis")) or 0.0)
            sides = {str(l.get("side") or "").lower() for l in p.get("lots") or [] if isinstance(l, dict)}
            lot_sides[xid] = sides - {""}
        self._mine.lot_sides = lot_sides
        try:
            orders = self.c.paged("/orders", {"status": "open", "tournamentId": self.tid, "limit": 200})
        except ApiError as e:
            if e.status not in (403, 404) or not fresh or holdings:
                raise
            orders = []
        return cash, holdings, cost, orders

    def post(self, path, body, retry, timeout=60):
        """POST. retry=True (cancel-all) retries 429/502/503 and network errors with the same body;
        retry=False (orders) returns at once (execute_live decides about resending).
        Returns (HTTP status or 0, parsed body)."""
        url = self.c.base + path
        data = json.dumps(body).encode("utf-8")
        attempts = 8 if retry else 1
        for attempt in range(1, attempts + 1):
            with self._write_pace:  # writes from both threads keep the gap
                now = time.monotonic()
                slot = max(now, self.last_write + self.write_gap)
                self.last_write = slot
            if slot > now:
                time.sleep(slot - now)
            req = urllib.request.Request(url, data=data, method="POST", headers={
                "Authorization": "Bearer " + self.c.key, "Content-Type": "application/json",
                "Accept": "application/json", "User-Agent": "sig-bot-trader/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=timeout, context=self.c.ctx) as resp:
                    raw = resp.read()
                    try:
                        return resp.status, (json.loads(raw.decode("utf-8")) if raw else None)
                    except ValueError:
                        return resp.status, {"raw": raw[:300].decode("utf-8", "replace")}
            except urllib.error.HTTPError as e:
                raw = e.read() or b""
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                except ValueError:
                    parsed = {"raw": raw[:300].decode("utf-8", "replace")}
                if retry and e.code in (429, 502, 503) and attempt < attempts:
                    wait = 60.0 if e.code == 429 else min(30.0, 2.0 ** attempt)
                    log("    %s on %s, retrying in %.0f s" % (e.code, path, wait))
                    time.sleep(wait)
                    continue
                return e.code, parsed
            except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
                if retry and attempt < attempts:
                    time.sleep(min(30.0, 2.0 ** attempt))
                    continue
                return 0, {"error": {"code": "NETWORK", "message": str(e)[:200]}}
        return 0, {"error": {"code": "GAVE_UP", "message": "too many retries"}}

    def cancel_all(self):
        for _ in range(10):
            status, body = self.post("/orders/cancel-all", {"tournamentId": self.tid}, retry=True)
            if status == 200:
                return (body or {}).get("cancelled", 0)
            if status != 503:
                raise RuntimeError("cancel-all failed: HTTP %s %s" % (status, json.dumps(body)[:300]))
        raise RuntimeError("cancel-all did not finish after 10 tries")


# --------------------------------------------------------------------------- paper portfolio

class Paper:
    def __init__(self, cash, holdings=None, cost=None, fills=None, started=None):
        self.cash, self.holdings, self.cost = cash, holdings or {}, cost or {}
        self.fills, self.started = fills or [], started or utc_now().isoformat()

    @classmethod
    def load(cls, start_cash):
        if PAPER_FILE.exists():
            d = json.loads(PAPER_FILE.read_text(encoding="utf-8"))
            return cls(d["cash"], d.get("holdings"), d.get("cost"), d.get("fills"), d.get("started"))
        return cls(float(start_cash))

    def save(self):
        write_json(PAPER_FILE, {"cash": self.cash, "holdings": self.holdings, "cost": self.cost,
                                "started": self.started, "fills": self.fills[-2000:]})

    def apply(self, xid, yes, buy, qty, price, note):
        h, cb = self.holdings.get(xid, 0.0), self.cost.get(xid, 0.0)
        sgn = 1 if yes else -1
        if buy:
            self.cash -= qty * price
            if h * sgn < 0:  # buying against a holding nets it and pays 1 per pair
                n = min(qty, abs(h))
                self.cash += n
                cb *= (abs(h) - n) / abs(h)
                h += sgn * n
                rest = qty - n
                if rest:
                    h, cb = sgn * rest, rest * price
            else:
                h += sgn * qty
                cb += qty * price
        else:
            self.cash += qty * price
            cb *= (max(0.0, abs(h) - qty) / abs(h)) if h else 0.0
            h -= sgn * qty
        if abs(h) < 1e-9:
            self.holdings.pop(xid, None)
            self.cost.pop(xid, None)
        else:
            self.holdings[xid], self.cost[xid] = h, cb
        self.fills.append(dict(note, at=utc_now().isoformat(), xid=xid, side="yes" if yes else "no",
                               action="buy" if buy else "sell", qty=qty, price=round(price, 4)))


# --------------------------------------------------------------------------- news ledger

class NewsBook:
    """Positions bought with news money, so they can be sold (and the money reused) once SIG catches up. Also the swap
    state: pot money from a swap sale waiting to be reinvested (swap_cash, since swap_since), markets sold for a swap
    (not bought back for --swap-cooldown), when each market was last bought (not swapped out for --swap-cooldown) and
    what swaps sold when (for --swap-day-max)."""

    def __init__(self, path):
        self.path = path
        self.open, self.closed = [], []
        self.swap_cash, self.swap_since, self.swapped_out, self.swap_log = 0.0, 0.0, {}, []
        self.bought_at = {}
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            self.open, self.closed = d.get("open") or [], d.get("closed") or []
            self.swap_cash = float(d.get("swap_cash") or 0.0)
            self.swap_since = float(d.get("swap_since") or 0.0)
            self.swapped_out = {str(k): float(v) for k, v in (d.get("swapped_out") or {}).items()}
            self.swap_log = [list(x) for x in d.get("swap_log") or []]
            self.bought_at = {str(k): float(v) for k, v in (d.get("bought_at") or {}).items()}

    def save(self):
        now = time.time()
        self.swapped_out = {k: v for k, v in self.swapped_out.items() if now - v < 7 * 86400}
        self.swap_log = [x for x in self.swap_log if now - x[0] < 2 * 86400]
        self.bought_at = {k: v for k, v in self.bought_at.items() if now - v < 7 * 86400}
        write_json(self.path, {"open": self.open, "closed": self.closed[-500:], "swap_cash": round(self.swap_cash, 4),
                               "swap_since": self.swap_since, "swapped_out": self.swapped_out,
                               "swap_log": self.swap_log, "bought_at": self.bought_at})

    def add(self, xid, side, qty, cost, fair, edge, title, kind="news"):
        if qty <= 0:
            return
        self.open.append({"xid": xid, "side": side, "qty": qty, "cost": round(cost, 4), "entry": cost / qty,
                          "fair": round(fair, 4), "edge": round(edge, 4), "title": title, "at": utc_now().isoformat(),
                          "kind": kind})
        self.save()

    def cost_of(self, kind):
        """What the open positions of one kind ("news" or "dip") cost."""
        return sum(e["cost"] for e in self.open if e.get("kind", "news") == kind)

    def positions(self):
        """{(xid, side): (qty, cost)} summed over entries."""
        out = defaultdict(lambda: [0.0, 0.0])
        for e in self.open:
            out[(e["xid"], e["side"])][0] += e["qty"]
            out[(e["xid"], e["side"])][1] += e["cost"]
        return {k: tuple(v) for k, v in out.items()}

    def _take(self, xid, side, qty, proceeds, reason):
        """Remove qty (oldest first); proceeds (if known) are split pro rata for the realised P&L."""
        left = qty
        for e in sorted([e for e in self.open if e["xid"] == xid and e["side"] == side], key=lambda e: e["at"]):
            if left <= 1e-9:
                break
            take = min(e["qty"], left)
            part_cost = e["cost"] * take / e["qty"]
            rec = {"xid": xid, "side": side, "title": e["title"], "qty": take, "cost": round(part_cost, 4),
                   "opened": e["at"], "closed": utc_now().isoformat(), "reason": reason}
            if proceeds is not None and qty > 0:
                rec["proceeds"] = round(proceeds * take / qty, 4)
                rec["pnl"] = round(rec["proceeds"] - part_cost, 4)
            self.closed.append(rec)
            e["qty"] -= take
            e["cost"] -= part_cost
            left -= take
        self.open = [e for e in self.open if e["qty"] > 1e-9]

    def sold(self, xid, side, qty, proceeds, reason="sold after SIG caught up"):
        if qty > 0:
            self._take(xid, side, qty, proceeds, reason)
            self.save()

    def reconcile(self, holdings):
        """Never claim more news shares than the account holds (a full exit or a settlement may have sold them)."""
        changed = False
        for (xid, side), (qty, _) in self.positions().items():
            h = holdings.get(xid, 0.0)
            have = max(0.0, h if side == "yes" else -h)
            if qty > have + 1e-9:
                self._take(xid, side, qty - have, None, "no longer held")
                changed = True
        if changed:
            self.save()


# --------------------------------------------------------------------------- planning

@dataclass
class Bet:
    m: Market
    yes: bool
    p: float       # fair chance this side wins
    best: float    # best SIG price for this side
    limit: float   # our limit (side terms)
    edge: float    # buys: p - best; exits: best - p
    cost: float    # price assumed for sizing (best + 1 tick, capped at the limit)
    stake: float = 0.0
    qty: int = 0
    fill_cash: float = 0.0
    sell: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def side(self):
        return "yes" if self.yes else "no"

    @property
    def action(self):
        return "sell" if self.sell else "buy"

    def label(self):
        return "%s %s on %s" % ("Sell" if self.sell else "Buy", "YES" if self.yes else "NO", self.m.party)


def side_quote(pr, yes, buy):
    """Best SIG price for buying/selling one side, in that side's terms."""
    bid, ask = pr.get("bid"), pr.get("ask")
    if buy:
        return ask if yes else (None if bid is None else round(1 - bid, 4))
    return bid if yes else (None if ask is None else round(1 - ask, 4))


def sig_mid(pr):
    if pr and pr.get("bid") is not None and pr.get("ask") is not None:
        return (pr["bid"] + pr["ask"]) / 2
    return (pr or {}).get("last")


def big_edge_ok(f, edge, max_edge):
    """An edge above max_edge is believed only when both venues price the market and agree within 3c."""
    return edge <= max_edge or (f.get("k") is not None and f.get("p") is not None and abs(f["k"] - f["p"]) <= 0.03)


def valuation(cash, holdings, cost, fv, prices):
    """Holdings at fair value (SIG mid if there is none), equity, the base for caps (what was paid), SIG marks."""
    value, p_yes = {}, {}
    for xid, q in holdings.items():
        f = (fv.get(xid) or {}).get("fv")
        if f is None:
            f = sig_mid(prices.get(xid))
        if f is None:
            f = (cost.get(xid, 0.0) / abs(q)) if q > 0 else 1 - cost.get(xid, 0.0) / abs(q)
        p_yes[xid] = f
        value[xid] = abs(q) * (f if q > 0 else 1 - f)
    equity = cash + sum(value.values())
    cap_base = min(equity, cash + sum((cost.get(x) or value[x]) for x in holdings))
    mark = cash
    for xid, q in holdings.items():
        mm = sig_mid(prices.get(xid))
        mark += abs(q) * ((mm if q > 0 else 1 - mm) if mm is not None else (value[xid] / abs(q)))
    return {"equity": equity, "cap_base": cap_base, "mark": mark, "value": value, "p_yes": p_yes,
            "held_value": sum(value.values())}


def race_winners(ctx, fv, p_yes, races):
    """The simulated elections for these races. Returns wins_of(market, yes): a bool per simulated election (does
    that side win), or None when the simulation can't place the market."""
    winners = {}
    for race in races:
        names, probs = [], []
        for mm in ctx.members[race]:
            p = (fv.get(mm.xid) or {}).get("fv")
            if p is None:
                p = p_yes.get(mm.xid)
            if p is None or mm.party in names:
                continue
            names.append(mm.party)
            probs.append(p)
        if names:
            beta = BETA_CONTROL if ctx.members[race][0].control else BETA_RACE
            winners[race] = (names, ctx.scen.winners(race, names, probs, beta))

    def wins_of(m, yes):
        names, w = winners.get(m.race, (None, None))
        if names is None or m.party not in names:
            return None
        hit = w == names.index(m.party)
        return hit if yes else ~hit
    return wins_of


def wealth_base(ctx, wins_of, cash, holdings, val):
    """Wealth in each simulated election, as a fraction of equity, from cash and holdings (a holding the simulation
    can't place counts at its fair value)."""
    equity = val["equity"]
    base = np.full(ctx.scen.n, cash / equity)
    for xid, q in holdings.items():
        m = ctx.by_xid.get(xid)
        w = wins_of(m, q > 0) if m is not None else None
        if w is not None:
            base += abs(q) * w / equity
        else:
            f = val["p_yes"].get(xid)
            base += (abs(q) * (f if q > 0 else 1 - f) if f is not None else val["value"].get(xid, 0.0)) / equity
    return base


def size_bets(ctx, fv, prices, cash, holdings, cost, val, cands, budget_cash, wins_of=None):
    """Kelly stakes (SUSQies, set on each bet) for cands, given what is held. Returns the solver result. wins_of: the
    simulated elections (race_winners) when the caller has them already for these races."""
    a = ctx.args
    by_xid = ctx.by_xid
    equity, cap_base, value = val["equity"], val["cap_base"], val["value"]
    if wins_of is None:
        need = {c.m.race for c in cands} | {by_xid[x].race for x in holdings if x in by_xid}
        wins_of = race_winners(ctx, fv, val["p_yes"], need)
    base = wealth_base(ctx, wins_of, cash, holdings, val)
    held_race = defaultdict(float)
    for xid in holdings:
        m = by_xid.get(xid)
        if m is not None:
            held_race[m.race] += cost.get(xid) or value[xid]
    usable = [c for c in cands if wins_of(c.m, c.yes) is not None]
    for c in cands:
        c.stake = 0.0
    wins = np.zeros((ctx.scen.n, len(usable)), dtype=bool)
    for j, c in enumerate(usable):
        wins[:, j] = wins_of(c.m, c.yes)
    race_idx = defaultdict(list)
    for j, c in enumerate(usable):
        race_idx[c.m.race].append(j)
    groups = [np.array(v) for v in race_idx.values()]
    group_caps = [max(0.0, (a.race_cap * cap_base - held_race[r]) / equity) for r in race_idx]
    x, res = optimise(base, wins, np.array([c.cost for c in usable]), groups, group_caps,
                      np.full(len(usable), a.race_cap * cap_base / equity), max(0.0, budget_cash) / equity,
                      1.0 / a.kelly)
    for c, s in zip(usable, x):
        c.stake = float(s * equity)
    return res


def pot_money(ctx, val, cash):
    """The opportunity pot shared by news trades and SIG dips: (reserve - news_reserve) of the paid-in capital, ~10k.
    Returns (pot capital, free pot cash, the pot's open positions {(xid, side): (qty, cost)}). Free cash is the capital
    not tied up in open pot positions, and never more than the account's cash above the election reserve."""
    a = ctx.args
    capital = (a.reserve - a.news_reserve) * val["cap_base"]
    positions = ctx.news.positions() if ctx.news is not None else {}
    tied = sum(c for _, c in positions.values())
    free = max(0.0, min(capital - tied, cash - a.news_reserve * val["cap_base"]))
    return capital, free, positions


def size_pot(ctx, fv, val, holdings, cost, bet, free, positions):
    """Stake for one news or dip buy: --pot-kelly (half) Kelly on the pot's own wealth, i.e. maximise expected CRRA
    utility (gamma = 1 / pot_kelly) of free pot cash + the pot's open positions across the simulated elections,
    counting what the pot already holds in correlated races. The race cap (on everything held) stays as a safety
    net. Sets bet.stake (SUSQies); returns the solver result."""
    a = ctx.args
    by_xid, members = ctx.by_xid, ctx.members
    bet.stake = 0.0
    need = {bet.m.race} | {by_xid[x].race for (x, _) in positions if x in by_xid}
    winners = {}
    for race in need:
        names, probs = [], []
        for mm in members[race]:
            p = (fv.get(mm.xid) or {}).get("fv")
            if p is None:
                p = val["p_yes"].get(mm.xid)
            if p is None or mm.party in names:
                continue
            names.append(mm.party)
            probs.append(p)
        if names:
            beta = BETA_CONTROL if members[race][0].control else BETA_RACE
            winners[race] = (names, ctx.scen.winners(race, names, probs, beta))

    def wins_of(m, yes):
        names, w = winners.get(m.race, (None, None))
        if names is None or m.party not in names:
            return None
        hit = w == names.index(m.party)
        return hit if yes else ~hit

    w_bet = wins_of(bet.m, bet.yes)
    if w_bet is None or free <= 0:
        return None
    wealth, pay = free, np.full(ctx.scen.n, free)
    for (x, side), (q, c) in positions.items():
        m, yes = by_xid.get(x), side == "yes"
        f = (fv.get(x) or {}).get("fv")
        p = (f if yes else 1 - f) if f is not None else (c / q if q else 0.0)
        wealth += q * p
        w = wins_of(m, yes) if m is not None else None
        pay = pay + (q * w if w is not None else q * p)
    held = sum(cost.get(x) or 0.0 for x in holdings if x in by_xid and by_xid[x].race == bet.m.race)
    cap = max(0.0, a.race_cap * val["cap_base"] - held) / wealth
    x, res = optimise(pay / wealth, w_bet[:, None], np.array([bet.cost]), [np.array([0])], [cap], np.array([cap]),
                      free / wealth, 1.0 / a.pot_kelly)
    bet.stake = float(x[0] * wealth)
    return res


def make_plan(ctx, fv, prev_fv, prices, cash, holdings, cost, news):
    a = ctx.args
    # lending: what SIG has lent is owed out of the baskets' payouts, so it comes off the equity and off every simulated
    # election's wealth (in any mode: SIG can lend on its own when a buy needs it); with --lending on, what it would
    # still lend is spendable like cash
    owed, adv = lend_owed(ctx), lend_spendable(ctx)
    val = valuation(cash - owed, holdings, cost, fv, prices)
    skipped = []
    # exits: SIG pays more for a holding than its trusted fair value, now and one cycle ago (never the part of it in a
    # basket SIG has lent on: selling that alone would lower the payout it lent on)
    exits = []
    for xid, q in holdings.items():
        m, f = ctx.by_xid.get(xid), fv.get(xid) or {}
        pf = prev_fv.get(xid)
        free_q = abs(q) - locked_qty(ctx, xid, holdings)
        if m is None or f.get("fv") is None or free_q < 1:
            continue
        yes = q > 0
        best = side_quote(prices.get(xid) or {}, yes, buy=False)
        p = f["fv"] if yes else 1 - f["fv"]
        if best is None or best < p + a.exit_edge - 1e-9:
            continue
        why = ""
        if not f.get("ok"):
            why = f.get("why") or "fair value not trusted"
        elif pf is None or best < (pf if yes else 1 - pf) + a.exit_edge - 1e-9:
            why = "exit edge is new this cycle"
        elif not big_edge_ok(f, best - p, a.max_edge):
            why = "exit edge %.3f above --max-edge with one venue" % (best - p)
        limit = ceil_tick(p + a.exit_edge)
        if why or not on_tick(limit):
            skipped.append({"market": m.title, "side": "sell " + ("yes" if yes else "no"), "edge": round(best - p, 4),
                            "why": why or "limit off the price grid"})
            continue
        exits.append(Bet(m, yes, p, best, limit, best - p, best, qty=int(free_q), sell=True))
    # news positions: sell once SIG pays nearly fair value, so the news money can be used again
    full_exit = {b.m.xid for b in exits}
    for (xid, side), (lqty, ncost) in (news.positions().items() if news is not None else []):
        m, f = ctx.by_xid.get(xid), fv.get(xid) or {}
        if m is None or f.get("fv") is None or not f.get("ok") or xid in full_exit or lqty < 1:
            continue
        yes = side == "yes"
        entry = ncost / lqty
        h = holdings.get(xid, 0.0)
        qty = int(min(lqty, max(0.0, h if yes else -h) - locked_qty(ctx, xid, holdings)))
        best = side_quote(prices.get(xid) or {}, yes, buy=False)
        p = f["fv"] if yes else 1 - f["fv"]
        threshold = max(entry + a.news_min_gain, p - a.news_take)
        if qty < 1 or best is None or best < threshold - 1e-9:
            continue
        limit = ceil_tick(threshold)
        if on_tick(limit) and limit <= best + 1e-9:
            exits.append(Bet(m, yes, p, best, limit, best - p, best, qty=qty, sell=True, extra={"news": True}))

    # entries
    cands = []
    now_wall = time.time()
    swapped_out = news.swapped_out if news is not None else {}
    for m in ctx.markets:
        f, pr = fv.get(m.xid) or {}, prices.get(m.xid) or {}
        if f.get("fv") is None:
            continue
        if now_wall - swapped_out.get(m.xid, -1e18) < a.swap_cooldown:
            continue  # sold for a swap not long ago: not bought back yet
        pf = prev_fv.get(m.xid)
        h = holdings.get(m.xid, 0.0)
        for yes in (True, False):
            if h * (1 if yes else -1) < 0:
                continue  # never buy against a holding: that is an exit
            best = side_quote(pr, yes, buy=True)
            if best is None or not 0 < best < 1:
                continue
            p = f["fv"] if yes else 1 - f["fv"]
            limit = floor_tick(p - a.min_edge)
            if best > limit + 1e-9:
                continue
            edge = p - best
            why = ""
            if not f.get("ok"):
                why = f.get("why") or "fair value not trusted"
            elif pf is None:
                why = "no fair value one cycle ago"
            elif best > floor_tick((pf if yes else 1 - pf) - a.min_edge) + 1e-9:
                why = "edge is new this cycle"
            elif not big_edge_ok(f, edge, a.max_edge):
                why = "edge %.3f above --max-edge with one venue" % edge
            if why:
                skipped.append({"market": m.title, "side": "yes" if yes else "no", "edge": round(edge, 4), "why": why})
                continue
            limit = min(limit, floor_tick(best + 2 * TICK))
            if on_tick(limit) and limit >= best - 1e-9:
                cands.append(Bet(m, yes, p, best, limit, edge, min(best + TICK, limit)))

    # core money: the cash the opportunity pot isn't owed (the pot's capital minus what its open positions cost) and
    # that isn't kept for election night. Money from the core's own sales is reused at once. (With --lending on, what
    # SIG would still lend counts as cash here, for the pot as for the core: SIG pays a buy out of either.)
    capital, pot_free, pot_pos = pot_money(ctx, val, cash + adv)
    pot_unspent = max(0.0, capital - sum(c for _, c in pot_pos.values()))
    budget = cash + adv - pot_unspent - a.news_reserve * val["cap_base"]
    # pot money from a swap sale goes into the best bets too (those buys join the pot), within --swap-wait
    pot_swap = 0.0
    if news is not None and news.swap_cash > 0:
        if news.swap_cash > pot_free + 1:
            # a pot sale's proceeds include its profit, and most of that profit (all but the pot's 20%) is core money:
            # the pot only reinvests what it is owed
            news.swap_cash = pot_free
            news.save()
        if news.swap_cash < 1:
            news.swap_cash = 0.0
            news.save()
        elif now_wall - news.swap_since > a.swap_wait:
            log("    %s of pot money from a swap not reinvested within %.0f min: back to news and dips" % (
                money(news.swap_cash), a.swap_wait / 60))
            news.swap_cash = 0.0
            news.save()
        else:
            pot_swap = max(0.0, min(news.swap_cash, pot_free))
    spend = max(0.0, budget) + pot_swap
    # (below --min-order nothing could be bought: no sizing run, and no solver noise in the log)
    res = size_bets(ctx, fv, prices, cash - owed, holdings, cost, val, cands, spend if spend >= a.min_order else 0.0)
    target = sorted((c for c in cands if c.stake >= a.min_order), key=lambda c: -c.stake)
    if not target:
        # a small sum (e.g. after a small swap) that Kelly spreads over many bets, each below --min-order, would never
        # be bought: the same total goes into the biggest of those stakes instead, at least --min-order each
        small = sorted((c for c in cands if c.stake > 0), key=lambda c: -c.stake)
        total = min(spend, sum(c.stake for c in small))
        n = int(total / a.min_order + 1e-9)
        if n >= 1:
            for c in small[n:]:
                c.stake = 0.0
            for c in small[:n]:
                c.stake = total / n
            target = small[:n]

    # this cycle's slice of the target: best edges first, within --max-spend / --max-order / the batch size
    exits = sorted(exits, key=lambda b: -b.edge)[:MAX_BATCH]
    room = min(a.max_orders, MAX_BATCH - len(exits))
    picks, spent = [], 0.0
    for c in sorted(target, key=lambda c: -c.edge):
        if len(picks) >= room:
            break
        s = min(c.stake, a.max_order or c.stake, a.max_spend - spent)
        if s < a.min_order:
            continue
        c.extra["cycle_stake"] = s
        picks.append(c)
        spent += s
    # swaps, the cheap part (every cycle): holdings by what selling them gives up, against the best bet on offer; a
    # holding must qualify on two cycles in a row before plan_swaps looks at it
    try:
        swap_rows, swap_view = swap_candidates(ctx, fv, prev_fv, prices, holdings, cands, exits, news)
        qual = {r["xid"] for r in swap_rows if swap_view["r_best"] - r["give"] >= a.swap_margin - 1e-9}
        swap_ready = [r for r in swap_rows if r["xid"] in qual and r["xid"] in ctx.swap_seen]
        ctx.swap_seen = qual
    except Exception as e:  # noqa: BLE001 - a swap problem must never stop the main cycle
        log("    swap shortlist failed (no swaps this cycle): %s" % str(e)[:200])
        swap_view, swap_ready, ctx.swap_seen = None, [], set()
    info = dict(val, cash=cash, candidates=len(cands), target_stake=sum(c.stake for c in target),
                target_ev=sum(c.stake * (c.p / c.cost - 1) for c in target), budget=max(0.0, budget),
                news_budget=max(0.0, cash + adv - a.news_reserve * val["cap_base"]),
                solver=None if res is None else str(res.message)[:60],
                solver_ok=None if res is None else bool(res.success), skipped=skipped,
                pot_swap=pot_swap, spend=spend, buying=bool(picks), cands=cands, swap_ready=swap_ready,
                swap_view=swap_view)
    return exits, picks, target, info


def swap_candidates(ctx, fv, prev_fv, prices, holdings, cands, exits, news):
    """What selling each holding now gives up, per SUSQie the sale frees: fair value over SIG's bid, minus 1 (cheapest
    first), and the best bet on offer: fair value over the price we would pay, minus 1. Only holdings with a trusted
    fair value now and one cycle ago, that aren't being sold anyway and weren't bought within --swap-cooldown. Returns
    (rows, view); ([], None) without bets."""
    a = ctx.args
    if a.no_swaps or not cands:
        return [], None
    best = max(cands, key=lambda c: c.p / c.cost)
    exiting = {b.m.xid for b in exits}
    pot = news.positions() if news is not None else {}
    bought = news.bought_at if news is not None else {}
    now = time.time()
    rows = []
    for xid, q in holdings.items():
        m, f = ctx.by_xid.get(xid), fv.get(xid) or {}
        free_q = int(abs(q) - locked_qty(ctx, xid, holdings) + 1e-9)  # (never a lending basket's part of a holding)
        if (m is None or xid in exiting or free_q < 1 or f.get("fv") is None or not f.get("ok")
                or prev_fv.get(xid) is None or now - bought.get(xid, -1e18) < a.swap_cooldown):
            continue  # (a market bought less than --swap-cooldown ago is kept: no buying and selling back and forth)
        yes = q > 0
        bid = side_quote(prices.get(xid) or {}, yes, buy=False)
        if bid is None or not 0 < bid < 1 or not on_tick(bid):
            continue
        p = f["fv"] if yes else 1 - f["fv"]
        pq = pot.get((xid, "yes" if yes else "no"), (0.0, 0.0))[0]
        rows.append({"xid": xid, "m": m, "yes": yes, "qty": free_q, "p": p, "bid": bid, "give": p / bid - 1.0,
                     "pot_qty": min(free_q, int(pq + 1e-9))})
    rows.sort(key=lambda r: r["give"])
    return rows, {"best": best, "r_best": best.p / best.cost - 1.0, "cheapest": rows[0] if rows else None}


def swap_value(ctx, fv, prices, cash, holdings, cost, val, cands, sells, spend, wins_of):
    """The bot's own Kelly sizing and risk model on a swap: sell `sells` [(xid, qty, price)], then spend `spend`
    SUSQies on `cands` (minus the markets being sold) the way the core's sizing would with the portfolio left after the
    sale. Returns (expected gain, certainty-equivalent gain, [(bet, stake)] biggest first), in SUSQies, against keeping
    the portfolio as it is."""
    a = ctx.args
    h2, c2, cash2 = dict(holdings), dict(cost), cash
    for xid, qty, price in sells:
        q = h2[xid]
        left = max(0.0, abs(q) - qty)
        c2[xid] = (c2.get(xid) or 0.0) * left / abs(q)
        h2[xid] = left if q > 0 else -left
        if left < 1e-9:
            h2.pop(xid)
            c2.pop(xid, None)
        cash2 += qty * price
    sold = {xid for xid, _, _ in sells}
    alts = [replace(c, stake=0.0) for c in cands if c.m.xid not in sold]
    size_bets(ctx, fv, prices, cash2, h2, c2, val, alts, spend, wins_of=wins_of)
    before = wealth_base(ctx, wins_of, cash, holdings, val)
    after = wealth_base(ctx, wins_of, cash2, h2, val)
    buys = []
    for c in alts:
        w = wins_of(c.m, c.yes)
        if c.stake >= 1 and w is not None:
            after = after + (c.stake / val["equity"]) * (w / c.cost - 1.0)
            buys.append((c, c.stake))
    g = 1.0 / a.kelly

    def ce(w):
        w = np.maximum(w, 1e-9)
        if abs(g - 1.0) < 1e-9:
            return float(np.exp(np.mean(np.log(w))))
        return float(np.mean(w ** (1.0 - g)) ** (1.0 / (1.0 - g)))
    eq = val["equity"]
    return (float(after.mean() - before.mean()) * eq, (ce(after) - ce(before)) * eq,
            sorted(buys, key=lambda t: -t[1]))


SWAP_HOLDINGS = 3  # holdings looked at per swap check (each one is one to three Kelly sizing runs)


def plan_swaps(ctx, fv, prices, cash, holdings, cost, info):
    """The swap rule, run by the main cycle outside the lock, when the cycle has nothing to buy with the money it has.
    Holdings that give up at least --swap-margin less than the best bet on offer returns (two cycles in a row) are
    looked at cheapest first, each on its own: selling it and putting the money it brings in into the best bets,
    sized as the core would size them, must add at least --swap-margin of that money in expectation and improve
    the risk-adjusted (certainty-equivalent) value of the portfolio. Each holding is tried whole, then half (the first
    one also a quarter), and joins the plan only if it is clear by itself; one that isn't doesn't stop the next. The
    buys go out next cycle with the usual Kelly sizing. Returns the sell orders (limit = SIG's best bid, so nothing
    sells below it)."""
    a = ctx.args
    news = ctx.news
    # (leftovers too small to sell, below --min-order, never take the place of holdings that could be swapped)
    ready = [r for r in info.get("swap_ready") or [] if r["qty"] * r["bid"] >= a.min_order]
    now = time.time()
    if a.no_swaps or news is None or not ready or info.get("buying") or now < ctx.swap_next:
        return []
    day = sum(v for t, v in news.swap_log if now - t < 86400)
    room = min(a.swap_max, a.swap_day_max - day)
    if room < a.min_order:
        return []
    ctx.swap_next = now + a.swap_every  # a full check runs the Kelly sizing a few times: at most this often
    cands = info.get("cands") or []
    need = {c.m.race for c in cands} | {ctx.by_xid[x].race for x in holdings if x in ctx.by_xid}
    wins_of = race_winners(ctx, fv, info["p_yes"], need)
    stamp = utc_now().strftime("%H:%M:%SZ")
    unsent = " [not sent: %s]" % ("dry run" if a.dry_run else "plan only") if (a.dry_run or a.plan_only) else ""

    def what(r, q):
        return "%s %s-%s %s at %.3f (gives up %.1f%%)" % (r["m"].race_name, "YES" if r["yes"] else "NO", r["m"].party,
                                                           money(q), r["bid"], 100 * r["give"])
    plan, ev0, ce0, buys0, note = [], 0.0, 0.0, [], ""
    for r in ready[:SWAP_HOLDINGS]:  # cheapest to sell first
        left = room - sum(q * rr["bid"] for rr, q in plan)
        took = False
        for frac in ((1.0, 0.5, 0.25) if not plan else (1.0, 0.5)):
            q_sell = min(r["qty"], int(min(r["qty"] * r["bid"], left) * frac / r["bid"] + 1e-9))
            add = q_sell * r["bid"]
            if add < a.min_order:
                break
            trial = plan + [(r, q_sell)]
            moved = sum(q * rr["bid"] for rr, q in trial)
            ev, ce, buys = swap_value(ctx, fv, prices, cash, holdings, cost, info, cands,
                                      [(rr["xid"], q, rr["bid"]) for rr, q in trial], moved, wins_of)
            if ev - ev0 >= a.swap_margin * add - 1e-6 and ce > ce0:
                plan, ev0, ce0, buys0, took = trial, ev, ce, buys, True
                break
            note = note or ("%s not clear enough: selling %s and reinvesting adds +%s expected (%.1f%% of it, needs "
                            "%.0f%%), risk-adjusted %+.0f" % (stamp, what(r, q_sell), money(ev - ev0),
                                                               100 * (ev - ev0) / add, 100 * a.swap_margin, ce - ce0))
    if not plan:
        if note:
            ctx.swap_note = note
        ctx.swap_next = now + 2 * a.swap_every  # nothing clear: look again a little later
        return []
    out = []
    for r, q in plan:
        b = Bet(r["m"], r["yes"], r["p"], r["bid"], r["bid"], r["bid"] - r["p"], r["bid"], qty=q, sell=True)
        b.extra.update(swap=True, pot_qty=min(q, r["pot_qty"]), give=r["give"])
        out.append(b)
    names = ", ".join(what(r, q) for r, q in plan)
    total = sum(q * r["bid"] for r, q in plan)
    into = ", ".join("%s %s-%s %s" % (c.m.race_name, "YES" if c.yes else "NO", c.m.party, money(s)) for c, s in buys0[:5])
    log("[%s] SWAP: selling %s = %s; the core's sizing puts the money into %s: expected +%s, risk-adjusted +%s%s" % (
        stamp, names, money(total), into or "-", money(ev0), money(ce0), unsent))
    ctx.swap_note = "%s sold %s (%s) for better bets: expected +%s, risk-adjusted +%s%s" % (
        stamp, names, money(total), money(ev0), money(ce0), unsent)
    return out


def walk(levels, ok, max_qty=None, max_cash=None):
    """Take whole contracts from best-first levels while the price is acceptable, up to a quantity or a cash amount."""
    got, cash = 0, 0.0
    for p, q in levels:
        if not ok(p) or p <= 0:
            break
        take = q
        if max_qty is not None:
            take = min(take, max_qty - got)
        if max_cash is not None:
            take = min(take, (max_cash - cash) / p)
        take = int(take + 1e-9)
        if take <= 0:
            if q < 1:
                continue
            break
        got += take
        cash += take * p
    return got, cash


def size_against_book(sig, bet, book=None):
    """Quantity this order can fill right now at its limit, from SIG's order book (buys: within the stake). A book it
    reads is kept on the bet, so the trial rules can re-size it later without another read."""
    if book is None:
        book = bet.extra["book"] = sig.book(bet.m.xid)
    bids, asks = book
    if bet.sell:
        levels = bids if bet.yes else [(round(1 - p, 4), q) for p, q in asks]
        got, cash = walk(levels, lambda p: p >= bet.limit - 1e-9, max_qty=bet.qty)
    else:
        levels = asks if bet.yes else [(round(1 - p, 4), q) for p, q in bids]
        got, cash = walk(levels, lambda p: p <= bet.limit + 1e-9, max_cash=bet.extra["cycle_stake"])
    bet.qty, bet.fill_cash = got, cash
    return got


# --------------------------------------------------------------------------- execution

def api_order(bet, tid, expire_s):
    exp = (utc_now() + dt.timedelta(seconds=expire_s)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    return {"exchangeId": bet.m.xid, "side": bet.side, "action": bet.action, "quantity": int(bet.qty),
            "price": bet.limit, "expirationDate": exp, "tournamentId": tid}


def check_result(i, b, r):
    """Problems with one batch item: anything other than what we sent means our idea of the API is wrong."""
    probs = []
    d = r.get("data") or {}
    if not r.get("ok"):
        return probs
    side, action, price, qty = d.get("side"), d.get("action"), num(d.get("price")), num(d.get("quantity"))
    if side is None or action is None or price is None or qty is None:
        return ["order %d: the exchange did not echo side/action/price/quantity: %s" % (i, json.dumps(d)[:200])]
    if (side, action) != (b.side, b.action):
        probs.append("order %d came back as %s %s, sent %s %s" % (i, action, side, b.action, b.side))
    if abs(price - b.limit) > 1e-6:
        probs.append("order %d came back at price %s, sent %s" % (i, price, b.limit))
    if qty > b.qty + 1e-9:
        probs.append("order %d came back for %s, sent %s" % (i, qty, b.qty))
    traded, fill, total = num(d.get("quantityTraded")) or 0.0, num(d.get("fillPrice")), num(d.get("totalCost"))
    if traded > b.qty + 1e-9:
        probs.append("order %d traded %s, sent %s" % (i, traded, b.qty))
    if traded > 0 and fill is not None and ((not b.sell and fill > b.limit + 1e-6) or (b.sell and fill < b.limit - 1e-6)):
        probs.append("order %d filled at %s, limit %s" % (i, fill, b.limit))
    if traded > 0 and total is not None and (
            (not b.sell and total > traded * b.limit + 0.01) or (b.sell and total < traded * b.limit - 0.01)):
        probs.append("order %d cost %s for %s at limit %s" % (i, total, traded, b.limit))
    return probs


def error_code(body):
    err = body.get("error") if isinstance(body, dict) else None
    return err.get("code") if isinstance(err, dict) else None


RESEND_WITHIN = 20.0  # stop resending an unanswered batch after this many seconds


def execute_live(sig, bets, args):
    """Returns (summary dict, stop reasons, cooldown?). A batch SIG didn't answer (UNSURE_STATUSES) is sent again
    unchanged, same idempotency key, a few times; if SIG still hasn't said what happened, the summary says
    unknown=True and the caller holds all trading until those orders have expired, then re-reads the account."""
    orders = [api_order(b, sig.tid, args.expire) for b in bets]
    payload = {"idempotencyKey": "sigbot-%s" % uuid.uuid4(), "orders": orders}

    def unsure(status, body):
        # may or may not have been placed: 0/5xx, and 409 only for REQUEST_IN_FLIGHT (other 409s are deterministic)
        return status in UNSURE_STATUSES and (status != 409 or error_code(body) == "REQUEST_IN_FLIGHT")

    def has_results(body):
        return isinstance(body, dict) and isinstance(body.get("results"), list)

    t0 = time.monotonic()
    status, body = sig.post("/orders/batch", payload, retry=False, timeout=15)
    maybe_placed = unsure(status, body)  # once true, only a reply with results settles it (a later 429 doesn't)
    for wait in RESEND_WAITS:
        if has_results(body) or not maybe_placed or time.monotonic() - t0 + wait > RESEND_WITHIN:
            break
        log("    batch HTTP %s %s: sending it again unchanged (same key) in %.0f s" % (status, error_code(body) or "",
                                                                                   wait))
        time.sleep(wait)
        status, body = sig.post("/orders/batch", payload, retry=False, timeout=15)
        maybe_placed = maybe_placed or unsure(status, body)
    results = body.get("results") if isinstance(body, dict) else None
    stop, cooldown, rows, resting = [], False, [], False
    code = error_code(body)
    if status in (401, 403) or code in ("TERMS_NOT_ACKNOWLEDGED", "ACCOUNT_BANNED", "INSUFFICIENT_SCOPES"):
        stop.append("batch refused: HTTP %s %s (fix on the site, then delete the STOP file)" % (status, code or ""))
    if not isinstance(results, list):
        cooldown = True
        unknown = maybe_placed and not stop                     # SIG busy or down: hold, re-read, re-plan; no stop
        busy = status == 429 and not maybe_placed and not stop  # throttled at the first try: nothing was placed
        if not (unknown or busy or stop):
            stop.append("batch HTTP %s: %s" % (status, json.dumps(body)[:300]))
        return ({"http": status, "results": [], "unknown": unknown, "busy": busy, "body": json.dumps(body)[:500]},
                stop, cooldown)
    for r in results:
        i = r.get("index")
        b = bets[i] if isinstance(i, int) and 0 <= i < len(bets) else None
        d = r.get("data") or {}
        rows.append({"index": i, "ok": r.get("ok"), "status": r.get("status"), "orderId": d.get("orderId"),
                     "traded": d.get("quantityTraded"), "totalCost": d.get("totalCost"),
                     "fillPrice": d.get("fillPrice"), "open": d.get("open"),
                     "canonical": [d.get("action"), d.get("side"), d.get("price"), d.get("quantity")],
                     "reason": d.get("terminalReasonCode"), "error": d.get("error") or d.get("code")})
        if b is None:
            stop.append("batch result with unknown index %s" % i)
            continue
        stop += check_result(i, b, r)
        if r.get("ok") and d.get("open"):
            resting = True
        if not r.get("ok"):
            cooldown = True
            ecode = d.get("code") or ((d.get("error") or {}).get("code") if isinstance(d.get("error"), dict) else None)
            if r.get("status") in (401, 403) or ecode in ("TERMS_NOT_ACKNOWLEDGED", "ACCOUNT_BANNED"):
                stop.append("order %s refused: %s %s" % (i, r.get("status"), json.dumps(d)[:200]))
    if status not in (200, 207):
        cooldown = True
    return {"http": status, "results": rows, "resting": resting}, stop, cooldown or resting


def execute_paper(paper, bets):
    for b in bets:
        if b.qty > 0:
            paper.apply(b.m.xid, b.yes, not b.sell, b.qty, b.fill_cash / b.qty,
                        {"market": b.m.title, "fair": round(b.p, 4), "edge": round(b.edge, 4), "limit": b.limit})
    paper.save()


def apply_trial_rules(ctx, bets):
    """Live: the first order of each kind (buy/sell x YES/NO) goes alone and small, and is checked against the
    exchange's reply before that kind is traded at full size."""
    a = ctx.args
    out, trial = [], set()
    for b in bets:
        kind = (b.action, b.side)
        if kind in ctx.validated:
            out.append(b)
        elif kind not in trial:
            trial.add(kind)
            if b.sell:
                # small enough that even a sell the exchange turned into a buy of the other side costs <= trial_stake
                b.qty = max(1, min(b.qty, int(a.trial_stake / max(b.limit, 1 - b.limit, 0.01))))
                b.fill_cash = b.qty * b.best
            else:
                b.extra["cycle_stake"] = min(b.extra["cycle_stake"], a.trial_stake)
                if size_against_book(ctx.sig, b, b.extra.get("book")) <= 0:
                    continue
            b.extra["trial"] = True
            out.append(b)
    return out


def position_problem(ctx, holdings):
    """Live: the account must show positions on the side we bought (positive quantity = YES, negative = NO). A
    different convention would make a later sell go the wrong way, so any doubt stops the bot before it trades."""
    for xid, q in holdings.items():
        sides = (getattr(ctx.sig, "lot_sides", {}) or {}).get(xid) or set()
        if sides and ((q > 0 and sides <= {"no"}) or (q < 0 and sides <= {"yes"})):
            return "position %s: quantity %s but its lots say %s" % (xid, q, "/".join(sorted(sides)))
    for xid, sgn in ctx.expected_sign.items():
        q = holdings.get(xid, 0.0)
        if q and (q > 0) != (sgn > 0):
            return "position %s: we bought %s but the account shows quantity %s" % (xid, "YES" if sgn > 0 else "NO", q)
    return ""


def stop_bot(ctx, reason, stamp):
    log("!! stopping: %s" % reason)
    try:
        if ctx.args.live and not ctx.args.dry_run:
            ctx.sig.cancel_all()
    finally:
        STOP_FILE.write_text("stopped by trader.py at %s: %s\n" % (stamp, reason), encoding="utf-8")


def send(ctx, bets, stamp):
    """Execute (live or paper). Returns (result dict or None, {index: (traded, cash)} actually filled)."""
    a = ctx.args
    fills = {}
    if not bets or a.plan_only or a.dry_run:
        return None, fills
    if not a.live:
        execute_paper(ctx.paper, bets)
        ctx.trade_gen += 1
        return None, {i: (b.qty, b.fill_cash) for i, b in enumerate(bets)}
    if time.monotonic() < ctx.unsure_until or STOP_FILE.exists():
        # last line of defence (callers check first): never send while an unanswered batch may still fill, or after
        # a stop
        log("    WARNING: %d orders not sent (%s)" % (len(bets), "stopped" if STOP_FILE.exists() else UNSURE_NOTE))
        return {"http": None, "results": [], "held": True}, fills
    try:
        result, stop, cooldown = execute_live(ctx.sig, bets, a)
    finally:
        ctx.trade_gen += 1  # after the reply: a main cycle that read the account before this must not trade on it
    ctx.sent_any = True
    if result.get("unknown"):
        # SIG never said whether these orders went in: nobody trades until they have surely expired and an account
        # read shows what happened (otherwise a re-plan could buy the same thing twice)
        ctx.unsure_until = max(ctx.unsure_until, time.monotonic() + a.expire + UNSURE_MARGIN)
        log("    WARNING: batch outcome unknown (HTTP %s): no trading for %.0f s, then a fresh account read" % (
            result.get("http"), a.expire + UNSURE_MARGIN))
    if result.get("resting"):
        ctx.pending_cancel = True
    ctx.cooldown = ctx.cooldown or cooldown
    for r in result.get("results") or []:
        i = r.get("index")
        if r.get("ok") and isinstance(i, int) and 0 <= i < len(bets):
            fills[i] = (num(r.get("traded")) or 0.0, num(r.get("totalCost")) or 0.0)
            if not stop:
                ctx.validated.add((bets[i].action, bets[i].side))
            if fills[i][0] > 0 and not bets[i].sell:
                ctx.expected_sign[bets[i].m.xid] = 1 if bets[i].yes else -1
    if stop:
        stop_bot(ctx, "; ".join(stop), stamp)
    return result, fills


# --------------------------------------------------------------------------- lending (ALL advance)

LEND_TYPES = ("mutually_exclusive", "complementary")  # SIG relationships between markets at most one of which wins
LEND_MIN_ORDER = 25.0      # smallest basket order worth a write (SUSQies)
LEND_MAX_TRIALS = 3        # small first baskets per start before SIG is seen lending; then watching only until a restart
LEND_MAX_LEGS = 10         # a multi-leg order holds at most 10 legs
LEND_BOOK_READS = 12       # order-book reads per cycle for baskets
LEND_PATIENCE = 5.0        # seconds a lending read may take when SIG is slow (it is tried again next cycle)
LEND_HOLD = 90.0 + UNSURE_MARGIN  # after an unanswered multi-leg order: SIG may still run it during its 90 s lease
LEND_COOL = 600.0          # seconds a group rests after SIG refused its basket outright (not a missed fill)


class Lending:
    """SIG's lending as this account sees it (--lending). SIG can link markets at most one of which can win (the parties
    of a race) and lend back the guaranteed payout of a basket of them at once: NO on every party pays at least n - 1
    whoever wins, so the money in it needn't sit idle until the results. A basket bought below that payout is then
    free money, and completing a basket on a holding frees the money in the holding for other bets.
      groups      SIG's linked groups whose markets we all trade: [{"id", "exhaustive", "xids"}]
      advance     what SIG would lend now (GET /account); outstanding: what it has lent, owed out of the payouts
      components  the collateral rows: [{"xids", "floor", "owed"}] for each linked group we hold something in
      live        SIG lends to this account now or has lent (advance available or drawn)
      confirmed   our latest filled basket freed buying power: SIG lends on new baskets
      no_lending  our latest filled basket got nothing lent on it: no more baskets (watching goes on)
      validated   a basket order's reply has checked out
      trials      small first baskets sent since the start, at most LEND_MAX_TRIALS
      paused      why basket trading stopped (an unexpected reply or an error), until a restart
    Only --lending on trades or changes what the core does (spending the advance, never selling a basket's legs on
    their own). In every mode, what SIG has lent is owed and comes off the equity: SIG can draw an advance on its own
    when a buy needs it."""

    def __init__(self, mode):
        self.mode = mode
        self.groups, self.unknown = [], 0
        self.checked = None          # time.time() of the last relationships read (None: never)
        self.read_ok = False         # SIG's linked markets have been read at least once
        self.col_due = False         # read the collateral at the next check
        self.advance = self.outstanding = 0.0
        self.components, self.floor_xids = [], set()
        self.live = self.confirmed = self.no_lending = self.validated = False
        self.trials = 0
        self.paused = ""
        self.cool = {}               # group key -> time.time() until which it rests
        self.rot = 0                 # where completions start among the groups (moves every cycle)
        self.plan_error_logged = 0.0
        self.state, self.note = None, "not checked yet"
        self.scan = ([], False)      # the latest basket scan (scan_baskets), for the status file
        self.error_logged = 0.0


@dataclass
class Basket:
    """One all-or-none multi-leg order: a basket bought below what it surely pays ("no": NO on every market of a linked
    group, pays at least n - 1; "yes": YES on every market of an exhaustive group, pays exactly 1), or the missing leg
    that turns something we hold into such a basket ("complete")."""
    kind: str
    group: dict
    legs: list          # [(Market, yes, qty, limit)]
    cash: float         # cost at the prices walked on SIG's books
    floor_gain: float   # guaranteed payout added
    value: float        # baskets: payout added - cost; completions: fair value - cost + the freed money's worth


def lend_owed(ctx):
    """What SIG has lent this (live) account, owed out of the baskets' payouts: off the equity in every mode."""
    lend = getattr(ctx, "lend", None)
    return lend.outstanding if lend is not None and ctx.args.live else 0.0


def lend_spendable(ctx):
    """What SIG would still lend, spendable like cash: only with --lending on (watch never changes what the core does).
    From the calling thread's own latest account read (the main cycle's or a news action's)."""
    lend = getattr(ctx, "lend", None)
    if lend is None or lend.mode != "on" or not ctx.args.live:
        return 0.0
    return getattr(ctx.sig, "available_advance", lend.advance)


def locked_qty(ctx, xid, holdings):
    """--lending on: how much of a holding is part of a basket SIG has lent on (a linked group with an advance owed),
    which is never sold on its own (that would lower the payout SIG lent on and make us repay). In a pair, the
    quantity matched on both sides; in a bigger group, the whole position."""
    lend = getattr(ctx, "lend", None)
    if lend is None or lend.mode != "on" or not ctx.args.live:
        return 0.0
    q = holdings.get(xid, 0.0)
    for comp in lend.components:
        if xid not in comp["xids"] or comp["owed"] <= 1e-9:
            continue
        others = [x for x in comp["xids"] if x != xid]
        if len(others) == 1:
            o = holdings.get(others[0], 0.0)
            return min(abs(q), abs(o)) if q * o > 0 else 0.0
        return abs(q)
    return 0.0


def lending_check(ctx):
    """SIG's lending picture, read-only: the linked groups every --lending-every seconds; what SIG would lend from the
    cycle's account read; the collateral (what it has lent, payout floors) at each relationships read whatever the
    groups (SIG can lend on links the bot doesn't use), and every cycle while anything is lent or on offer, or while
    --lending on has groups to trade. Reads give up after LEND_PATIENCE s when SIG is slow and the last picture stays
    (logged at most every 30 min); this never stops the cycle. A change of picture is logged."""
    lend, a = ctx.lend, ctx.args
    now = time.time()
    try:
        with sig_patience(ctx, LEND_PATIENCE):
            if lend.checked is None or now - lend.checked >= a.lending_every - 1:
                lend.checked = now - max(0.0, a.lending_every - 60)  # (a failed read is tried again in a minute)
                groups, seen, unknown = [], {}, 0
                for r in ctx.sig.relationships() or []:
                    if r.get("status") != "active":
                        continue
                    nodes = r.get("nodes") or []
                    xids = sorted({str(n.get("exchangeId")) for n in nodes if n.get("exchangeId") is not None})
                    # a node names an exchange and the outcome meant: "YES" or the option's own label (that option
                    # wins); a link about an exchange's NO side is another kind of relationship
                    no_side = any(str(n.get("outcome") or "").strip().upper() == "NO" for n in nodes)
                    if (r.get("type") not in LEND_TYPES or len(xids) < 2 or len(xids) > LEND_MAX_LEGS or no_side
                            or any(x not in ctx.by_xid for x in xids)):
                        unknown += 1
                        continue
                    exhaustive = bool(r.get("isExhaustive")) or r.get("type") == "complementary"
                    if tuple(xids) in seen:  # the same markets listed twice: one group
                        seen[tuple(xids)]["exhaustive"] |= exhaustive
                        continue
                    seen[tuple(xids)] = {"id": r.get("id"), "exhaustive": exhaustive, "xids": xids}
                    groups.append(seen[tuple(xids)])
                lend.groups, lend.unknown, lend.checked, lend.col_due, lend.read_ok = groups, unknown, now, True, True
            if not lend.read_ok:
                return  # SIG's linked markets not read yet: no picture
            # what SIG would lend now, from this cycle's account read (a practice portfolio borrows nothing)
            lend.advance = getattr(ctx.sig, "available_advance", 0.0) if a.live else 0.0
            if a.live and (lend.col_due or lend.advance > 1e-6 or lend.outstanding > 1e-6
                           or (lend.mode == "on" and lend.groups and not lend.no_lending)):
                lend.col_due = False
                col = ctx.sig.collateral() or {}
                comps = [{"xids": {str(x) for x in r.get("coveredExchangeIds") or []},
                          "floor": num(r.get("guaranteedPayoutFloor")) or 0.0,
                          "owed": num(r.get("outstandingAdvance")) or 0.0} for r in col.get("data") or []]
                lend.components = comps
                lend.outstanding = sum(c["owed"] for c in comps)
                lend.floor_xids = {x for c in comps if c["floor"] > 1e-9 for x in c["xids"]}
    except Exception as e:  # noqa: BLE001 - lending must never stop the main cycle
        if now - lend.error_logged > 1800:
            lend.error_logged = now
            log("[%s] lending check: %s (keeping the last picture)" % (utc_now().strftime("%H:%M:%SZ"), str(e)[:200]))
        return
    lend.live = lend.advance > 1e-6 or lend.outstanding > 1e-6
    if lend.no_lending and lend.advance > 1e-6 and lend.trials < LEND_MAX_TRIALS:
        lend.no_lending = False  # SIG lends on something now: another small basket shows whether on ours too
    if lend.live:
        state = "live"
        note = "SIG LENDS to this account: %s more available, %s lent, %d markets in linked groups we hold" % (
            money(lend.advance), money(lend.outstanding), len(lend.floor_xids))
    elif lend.no_lending:
        state = "off"
        note = "SIG links %d groups of markets but lent nothing on our basket: its lending is off" % len(lend.groups)
    elif lend.groups:
        state = "linked"
        note = "SIG links %d groups of markets; whether it lends shows with a first small basket" % len(lend.groups)
    else:
        state, note = "unlinked", "SIG links no markets in this tournament, so it lends nothing"
    if lend.unknown:
        note += " (%d other relationships left aside: other kinds of link, or markets the bot doesn't trade)" % (
            lend.unknown)
    lend.note = note
    if state != lend.state:
        lend.state = state
        log("[%s] LENDING: %s; lending mode %s%s" % (
            utc_now().strftime("%H:%M:%SZ"), note, lend.mode,
            " (watch: nothing is traded; --lending on trades baskets as soon as SIG lends)" if lend.mode == "watch"
            else ""))


def all_parties(ctx, g):
    """The group holds every party market we know in its race (a YES basket is safe only then)."""
    races = {ctx.by_xid[x].race for x in g["xids"]}
    return len(races) == 1 and {m.xid for m in ctx.members[next(iter(races))]} <= set(g["xids"])


def scan_baskets(ctx, prices, min_margin):
    """Baskets that cost less than they surely pay, at SIG's best prices (no SIG reads): NO on every market of a group
    costs n - sum(YES bids) and pays at least n - 1 whoever wins; YES on every market costs sum(YES asks) and pays
    exactly 1 when SIG calls the group exhaustive (and it holds every party we know). Groups: SIG's linked ones, or
    while it links none, every race's parties, to show what lending would be worth. Returns ([(margin per basket,
    "no"/"yes", group)] best first, linked?)."""
    lend = ctx.lend
    if lend is not None and lend.groups:
        groups, linked = lend.groups, True
    else:
        groups = [{"id": None, "exhaustive": False, "xids": [m.xid for m in ms]} for ms in ctx.members.values()
                  if 2 <= len(ms) <= LEND_MAX_LEGS]
        linked = False
    out = []
    for g in groups:
        pr = [prices.get(x) or {} for x in g["xids"]]
        bids, asks = [p.get("bid") for p in pr], [p.get("ask") for p in pr]
        if all(b is not None and 0 < b < 1 for b in bids) and sum(bids) - 1.0 >= min_margin - 1e-9:
            out.append((round(sum(bids) - 1.0, 4), "no", g))
        if (g["exhaustive"] and all(x is not None and 0 < x < 1 for x in asks) and 1.0 - sum(asks) >= min_margin - 1e-9
                and all_parties(ctx, g)):
            out.append((round(1.0 - sum(asks), 4), "yes", g))
    return sorted(out, key=lambda t: -t[0]), linked


def walk_basket(level_lists, max_unit, max_cash):
    """Buy the same quantity of every leg, each leg's best levels first, while one more of each (the sum of the legs'
    current prices) costs at most max_unit, within max_cash. level_lists: [[(price, qty), ...] per leg, best first].
    Returns (qty, cash, the worst price taken per leg)."""
    n = len(level_lists)
    idx = [0] * n
    left = [lv[0][1] if lv else 0.0 for lv in level_lists]
    qty, cash, worst = 0, 0.0, [None] * n
    for _ in range(10000):
        for k in range(n):  # skip levels with less than a whole contract left
            while idx[k] < len(level_lists[k]) and left[k] < 1:
                idx[k] += 1
                left[k] = level_lists[k][idx[k]][1] if idx[k] < len(level_lists[k]) else 0.0
        if any(idx[k] >= len(level_lists[k]) for k in range(n)):
            break
        prices = [level_lists[k][idx[k]][0] for k in range(n)]
        unit = sum(prices)
        if unit > max_unit + 1e-9 or any(not 0 < p < 1 for p in prices):
            break
        step = int(min(min(left), (max_cash - cash) / unit) + 1e-9)
        if step <= 0:
            break
        qty += step
        cash += step * unit
        for k in range(n):
            worst[k] = prices[k]
            left[k] -= step
    return qty, cash, worst


def group_key(g):
    return tuple(g["xids"])


def plan_lending(ctx, fv, prices, holdings, info):
    """--lending on (live), SIG links markets, and baskets aren't stopped: this cycle's basket orders (reads SIG's
    books, at most LEND_BOOK_READS; run outside the lock), best first. Money: what the core may spend (cash + what SIG
    would lend, less what the pot is owed and the election reserve). Until a filled basket has shown that SIG lends on
    it, one order a cycle of at most --lending-trial, and at most LEND_MAX_TRIALS such orders in all. Once it has:
    holdings completed into baskets first (each frees money), then baskets below what they surely pay, up to
    --lending-max-orders a cycle, --lending-max-order each, and no more once what SIG has lent reaches
    --lending-max-owed of the equity."""
    a, lend = ctx.args, ctx.lend
    if lend.mode != "on" or not a.live or not lend.groups or lend.paused or lend.no_lending:
        return []
    full = lend.confirmed and lend.validated
    if not full and lend.trials >= LEND_MAX_TRIALS:
        return []
    owed_room = a.lending_max_owed * max(0.0, info["equity"]) - lend.outstanding
    if owed_room < LEND_MIN_ORDER:
        return []
    # (each basket is paid out of what SIG lends on it, so what SIG has lent grows by about its cost: the cap holds
    # within the cycle too)
    power = min(info["budget"], owed_room)
    room = a.lending_max_orders if full else 1
    if not full:
        power = min(power, a.lending_trial)
    now = time.time()
    reads = {"left": LEND_BOOK_READS}

    def book(x):
        reads["left"] -= 1
        return ctx.sig.book(x)

    found, linked = lend.scan if lend.scan[1] else scan_baskets(ctx, prices, a.lending_min_margin)
    lend.rot += 1  # completions start from a different group each cycle, so none is crowded out for good
    out = []
    if full:  # completions first (each frees money for the next orders and the core); with baskets on offer, within
        # half the orders and half the reads, so baskets go out every cycle too
        out += plan_completions(ctx, fv, prices, holdings, power, max(1, room // 2) if found else room, book, reads,
                                now, LEND_BOOK_READS // 2 if found else LEND_BOOK_READS)
        power -= sum(b.cash for b in out)
    for margin, kind, g in found:
        if len(out) >= room or power < LEND_MIN_ORDER or reads["left"] < len(g["xids"]):
            break
        yes = kind == "yes"
        if lend.cool.get(group_key(g), 0.0) > now or any(b.group is g for b in out):
            continue
        if any(holdings.get(x, 0.0) * (1 if yes else -1) < 0 for x in g["xids"]):
            continue  # we hold the other side of one of these markets: a buy would net against it, not add a basket
        floor = 1 if yes else len(g["xids"]) - 1
        lvls = []
        for x in g["xids"]:
            bids, asks = book(x)
            lvls.append(list(asks) if yes else [(round(1 - p, 4), q) for p, q in bids])
        qty, spent, worst = walk_basket(lvls, floor - a.lending_min_margin, min(power, a.lending_max_order))
        if qty < 1 or spent < LEND_MIN_ORDER or not all(on_tick(w) for w in worst):
            continue
        out.append(Basket(kind, g, [(ctx.by_xid[x], yes, qty, w) for x, w in zip(g["xids"], worst)], spent,
                          float(qty * floor), qty * floor - spent))
        power -= spent
    if not out and not full:  # no basket on offer for a first small order: a completion shows it as well
        out += plan_completions(ctx, fv, prices, holdings, power, room, book, reads, now, LEND_BOOK_READS)
    return out


def completion_value(ctx, p_fair, price):
    """What one completing contract is worth: its fair value - its price, plus --lending-capital-value x the money it
    frees (1 - its price) once SIG is seen lending on our baskets (before that, a completion frees nothing for sure)."""
    lend = ctx.lend
    lam = ctx.args.lending_capital_value if lend.confirmed and lend.validated else 0.0
    return (p_fair - price) + lam * (1 - price)


def plan_completions(ctx, fv, prices, holdings, power, room, book, reads, now, read_limit):
    """Complete what we hold into baskets SIG lends on. In a linked pair (two markets, at most one wins) where we hold
    NO on one, buy NO on the other up to the same quantity (or YES on the other for a YES holding, when SIG calls the
    pair exhaustive): each pair then pays at least 1 whoever wins, SIG lends that, and the money in the holding is free
    for other bets. A contract is bought only while completion_value() >= 0: what the leg is worth, plus what the money
    it frees is worth to the core. SIG's best price (from the cycle's price read) is checked first, so a book is read
    only for a completion that can happen; at most read_limit reads; the groups are taken from a rotating start."""
    a, lend = ctx.args, ctx.lend
    out, used = [], 0
    gs = lend.groups
    k0 = lend.rot % len(gs) if gs else 0
    for g in gs[k0:] + gs[:k0]:
        if len(out) >= room or power < LEND_MIN_ORDER or reads["left"] < 1 or used >= read_limit:
            break
        if len(g["xids"]) != 2 or lend.cool.get(group_key(g), 0.0) > now:
            continue
        for yes in (False, True):
            if yes and not (g["exhaustive"] and all_parties(ctx, g)):
                continue
            s = 1 if yes else -1
            q = [s * holdings.get(x, 0.0) for x in g["xids"]]
            if min(q) < 0 or abs(q[0] - q[1]) < 1:
                continue  # a side we don't hold on both (or nothing to complete)
            k = 0 if q[0] < q[1] else 1
            x, need = g["xids"][k], abs(q[0] - q[1])
            f = fv.get(x) or {}
            if f.get("fv") is None or not f.get("ok") or reads["left"] < 1 or used >= read_limit:
                continue
            p_fair = f["fv"] if yes else 1 - f["fv"]
            top = side_quote(prices.get(x) or {}, yes, buy=True)
            if top is None or not 0 < top < 1 or completion_value(ctx, p_fair, top) < -1e-9:
                continue  # not worth it even at SIG's best price: no book read
            used += 1
            bids, asks = book(x)
            levels = list(asks) if yes else [(round(1 - p, 4), qq) for p, qq in bids]
            got, spent, worst = 0, 0.0, None
            for p, qq in levels:
                if not 0 < p < 1 or completion_value(ctx, p_fair, p) < -1e-9:
                    break
                take = int(min(qq, need - got, (min(power, a.lending_max_order) - spent) / p) + 1e-9)
                if take <= 0:
                    if qq < 1:
                        continue
                    break
                got, spent, worst = got + take, spent + take * p, p
                if got >= need:
                    break
            if got < 1 or spent < LEND_MIN_ORDER or not on_tick(worst):
                continue
            lam = a.lending_capital_value if lend.confirmed and lend.validated else 0.0  # (as in completion_value)
            out.append(Basket("complete", g, [(ctx.by_xid[x], yes, got, worst)], spent, float(got),
                              got * (p_fair + lam) - spent * (1 + lam)))
            power -= spent
            if len(out) >= room or power < LEND_MIN_ORDER:
                break
    return out


def recheck_completion(ctx, b):
    """Just before sending, a completing leg must still be worth buying at its limit on fresh outside prices (live
    feeds, no request). Without healthy feeds the plan stands, as for the core's orders."""
    if ctx.feeds is None:
        return True
    kb, pb, _ = ctx.feeds.snapshot()
    fv = ctx.fair.compute(kb, pb)
    if ctx.fair.degraded:
        return True
    m, yes, q, lim = b.legs[0]
    f = fv.get(m.xid) or {}
    if f.get("fv") is None or not f.get("ok"):
        return False
    p = f["fv"] if yes else 1 - f["fv"]
    return completion_value(ctx, p, lim) >= -1e-9


def describe_basket(b):
    m0 = b.legs[0][0]
    side = "YES" if b.legs[0][1] else "NO"
    if b.kind == "complete":
        m, yes, q, lim = b.legs[0]
        return "completing %s %s baskets: buy %s on %s, %s at up to %.3f, for %s (guaranteed payout +%s, worth %+.0f)" % (
            money(q), m.race_name, side, m.party, money(q), lim, money(b.cash), money(b.floor_gain), b.value)
    return "basket: %s on %s (%s), %s each at up to %s, for %s; pays at least %s whoever wins: %+.0f" % (
        side, " + ".join(m.party for m, _, _, _ in b.legs), m0.race_name, money(b.legs[0][2]),
        "/".join("%.3f" % lim for _, _, _, lim in b.legs), money(b.cash), money(b.floor_gain), b.value)


def execute_basket(ctx, b):
    """One all-or-none multi-leg order: every leg fills in full now, or nothing executes. An unanswered request is sent
    again unchanged (same key), like a batch; if SIG never says what happened, all trading holds for LEND_HOLD s.
    Returns {"http", "executed" (results came back), "filled", "missed", "refused" (SIG turned it down outright),
    "unknown", "busy", "problems", "cost", "savings", "floor", "owed", "impact"}."""
    a, sig = ctx.args, ctx.sig
    legs = [{"exchangeId": m.xid, "side": "yes" if yes else "no", "action": "buy", "quantity": int(q), "price": lim,
             "tournamentId": sig.tid} for m, yes, q, lim in b.legs]
    payload = {"idempotencyKey": "sigbot-lend-%s" % uuid.uuid4(), "executionMode": "allOrNone", "legs": legs}

    def unsure(status, body):
        return status in UNSURE_STATUSES and (status != 409 or error_code(body) == "REQUEST_IN_FLIGHT")

    def has_results(body):
        return isinstance(body, dict) and isinstance(body.get("results"), list)

    t0 = time.monotonic()
    try:
        status, body = sig.post("/orders/multi-leg", payload, retry=False, timeout=15)
        maybe = unsure(status, body)
        for wait in RESEND_WAITS:
            if has_results(body) or not maybe or time.monotonic() - t0 + wait > RESEND_WITHIN:
                break
            log("    multi-leg HTTP %s %s: sending it again unchanged (same key) in %.0f s" % (
                status, error_code(body) or "", wait))
            time.sleep(wait)
            status, body = sig.post("/orders/multi-leg", payload, retry=False, timeout=15)
            maybe = maybe or unsure(status, body)
    finally:
        ctx.trade_gen += 1  # after the reply: a main cycle that read the account before this must not trade on it
        ctx.sent_any = True
    out = {"http": status, "executed": False, "filled": False, "missed": "", "refused": False, "unknown": False,
           "busy": False, "problems": [], "cost": 0.0, "savings": 0.0, "floor": 0.0, "owed": 0.0, "impact": 0.0}
    results = body.get("results") if isinstance(body, dict) else None
    if not isinstance(results, list):
        err = body.get("error") if isinstance(body, dict) else None
        details = (err.get("details") if isinstance(err, dict) else None) or {}
        code = error_code(body)
        if details.get("rejectionReasonCode") == "AllOrNoneNotFilled":
            out["missed"] = "not every leg could fill in full at its limit (leg %s): nothing bought" % details.get("leg")
        elif maybe or 200 <= (status or 0) < 300:  # no answer, or an answer without results: may have executed
            out["unknown"] = True
            ctx.unsure_until = max(ctx.unsure_until, time.monotonic() + LEND_HOLD)
        elif status == 429:
            out["busy"] = True
        elif (status in (401, 403) or code in ("TERMS_NOT_ACKNOWLEDGED", "ACCOUNT_BANNED", "INSUFFICIENT_SCOPES")
              or "executionMode" in details):
            out["problems"].append("multi-leg refused: HTTP %s %s %s" % (status, code or "", json.dumps(details)[:150]))
        else:  # turned down before anything executed (all legs or none), e.g. not enough buying power
            out["missed"], out["refused"] = "HTTP %s %s: %s" % (status, code or "", json.dumps(body)[:200]), True
        return out
    out["executed"] = True
    probs = out["problems"]
    if len(results) != len(legs):
        probs.append("%d results for %d legs" % (len(results), len(legs)))
    for r in results:
        if not isinstance(r, dict):
            probs.append("a result that isn't an object")
            continue
        i, d = r.get("index"), r.get("data") or {}
        if not isinstance(i, int) or not 0 <= i < len(legs) or not isinstance(d, dict):
            probs.append("result with unknown index %s" % i)
            continue
        lg = legs[i]
        traded, fill, total = num(d.get("quantityTraded")) or 0.0, num(d.get("fillPrice")), num(d.get("totalCost"))
        if abs(traded - lg["quantity"]) > 1e-9:
            probs.append("leg %d traded %s of %s (all-or-none)" % (i, traded, lg["quantity"]))
        if (d.get("side"), d.get("action")) not in ((lg["side"], "buy"), (None, None)):
            probs.append("leg %d came back as %s %s" % (i, d.get("action"), d.get("side")))
        if num(d.get("price")) is not None and abs(num(d.get("price")) - lg["price"]) > 1e-6:
            probs.append("leg %d came back at price %s, sent %s" % (i, d.get("price"), lg["price"]))
        if (fill is not None and fill > lg["price"] + 1e-6) or (total is not None and total > traded * lg["price"] + 0.01):
            probs.append("leg %d filled at %s (cost %s for %s), limit %s" % (i, fill, total, traded, lg["price"]))
        if d.get("open"):
            probs.append("leg %d is resting on the book" % i)
            ctx.pending_cancel = True
        al = d.get("all") if isinstance(d.get("all"), dict) else {}
        if (num(al.get("redemptionCredit")) or 0.0) > 1e-9:
            probs.append("leg %d netted against a position we hold" % i)
        out["cost"] += total or 0.0
        out["savings"] += num(al.get("collateralSavings")) or 0.0
        out["floor"] = max(out["floor"], num(al.get("guaranteedPayoutFloorAfter")) or 0.0)
        out["owed"] = max(out["owed"], num(al.get("outstandingAdvanceAfter")) or 0.0)
        out["impact"] += num(al.get("netBuyingPowerImpact")) or 0.0
    out["filled"] = not probs
    return out


def send_lending(ctx, baskets, stamp):
    """Send the basket orders (under ctx.lock), one all-or-none order each. Returns the markets of the groups where a
    basket may have executed: the core's orders planned on them before wait for a fresh account read. A filled basket
    that SIG lent nothing on stops baskets (watching goes on); an unexpected reply or an error pauses lending until a
    restart (the rest of the bot goes on); an unanswered one holds all trading; SIG busy ends this cycle's baskets."""
    a, lend = ctx.args, ctx.lend
    touched = set()
    for b in baskets:
        if ctx.stopping or STOP_FILE.exists() or time.monotonic() < ctx.unsure_until or lend.paused:
            break
        what = describe_basket(b)
        if b.kind == "complete" and not recheck_completion(ctx, b):
            log("    LENDING %s -> dropped: no longer worth it on fresh outside prices" % what)
            continue
        if a.dry_run or not a.live:
            log("[%s] LENDING %s [not sent: %s]" % (stamp[11:], what, "dry run" if a.dry_run else "practice"))
            continue
        trial = not (lend.confirmed and lend.validated)
        try:
            r = execute_basket(ctx, b)
        except Exception as e:  # noqa: BLE001 - whatever went wrong, it may have executed: hold, and stop lending
            touched |= set(b.group["xids"])
            ctx.unsure_until = max(ctx.unsure_until, time.monotonic() + LEND_HOLD)
            lend.paused = "error while sending a basket: %s" % str(e)[:200]
            log("!! [%s] LENDING %s -> %s. Lending paused until a restart; all trading holds %.0f s." % (
                stamp[11:], what, lend.paused, LEND_HOLD))
            break
        append_log({"at": stamp, "lending": what, "kind": b.kind,
                    "legs": [[m.xid, "yes" if y else "no", q, lim] for m, y, q, lim in b.legs], "result": r})
        if r["executed"] or r["unknown"]:
            touched |= set(b.group["xids"])
            lend.floor_xids |= set(b.group["xids"])
            lend.checked = None  # a fresh look at the groups and the collateral next cycle
        if trial and (r["filled"] or r["unknown"]):
            lend.trials += 1
        if r["filled"]:
            lend.validated = True
            for m, yes, q, lim in b.legs:
                ctx.expected_sign[m.xid] = 1 if yes else -1
            lent = r["savings"] > 1e-6 or r["impact"] < -1e-6
            lend.confirmed, lend.no_lending = lent, not lent
            log("[%s] LENDING %s -> filled for %s; SIG lent %s on it, guaranteed payout in the group now %s, advance "
                "drawn %s, buying power %+.0f%s" % (
                    stamp[11:], what, money(r["cost"]), money(r["savings"]), money(r["floor"]), money(r["owed"]),
                    -r["impact"], "" if lent else ". SIG lent nothing on it: no more baskets (still watching)"))
            if not lent:
                break
        elif r["problems"]:
            lend.paused = "; ".join(r["problems"])[:300]
            log("!! [%s] LENDING %s -> unexpected reply (HTTP %s): %s. Lending paused until a restart; the rest of "
                "the bot goes on." % (stamp[11:], what, r["http"], lend.paused))
            break
        elif r["unknown"]:
            log("    WARNING: LENDING %s -> SIG never said what happened (HTTP %s): no trading for %.0f s, then a "
                "fresh account read" % (what, r["http"], LEND_HOLD))
            break
        elif r["busy"]:
            log("    LENDING %s -> SIG rate limited it (HTTP 429, nothing placed): next cycle" % what)
            break
        else:
            if r["refused"]:
                lend.cool[group_key(b.group)] = time.time() + LEND_COOL
            log("    LENDING %s -> %s%s" % (what, r["missed"], "; that group rests %.0f min" % (LEND_COOL / 60)
                                           if r["refused"] else ""))
    return touched


def lending_line(ctx):
    """The status file's lending line."""
    lend = ctx.lend
    found, linked = lend.scan
    if found:
        margin, kind, g = found[0]
        ms = [ctx.by_xid[x] for x in g["xids"]]
        best = "%s %s on all %d (+%.1fc a basket)" % (ms[0].race_name, kind.upper(), len(ms), 100 * margin)
        scan = "%d %s below what they surely pay at SIG's best prices, best %s" % (
            len(found), "baskets" if linked else "races' baskets", best)
    else:
        scan = "no basket below what it surely pays at SIG's best prices"
    mode = {"watch": "watch only, nothing traded", "on": "on: trades baskets while SIG lends"}.get(lend.mode, lend.mode)
    extra = ""
    if lend.mode == "on" and lend.groups:
        extra = "; baskets: %s" % ("PAUSED: " + lend.paused if lend.paused else
                                   "stopped (SIG lent nothing on ours)" if lend.no_lending else
                                   "full size (SIG lends on them)" if lend.confirmed and lend.validated else
                                   "small first ones (%d of %d sent)" % (lend.trials, LEND_MAX_TRIALS))
    return "lending (%s): %s. %s%s" % (mode, lend.note, scan, extra)


# --------------------------------------------------------------------------- news

class FvHistory:
    """Fair values (and each venue's mid) per market, sampled every `every` s and kept `keep` s, with reference
    levels (medians of what was seen between `lo` and `hi` seconds ago) recomputed at each sample."""

    def __init__(self, every=10.0, keep=3900.0, lo=120.0, hi=3600.0):
        self.every, self.keep, self.lo, self.hi = every, keep, lo, hi
        self.data = defaultdict(deque)
        self.last = None
        self.refs = {}

    def add(self, fv, now):
        if self.last is not None and now - self.last < self.every:
            return
        self.last = now
        for x, r in fv.items():
            if r.get("fv") is None or not r.get("ok"):
                continue
            d = self.data[x]
            d.append((now, r["fv"], r.get("k"), r.get("p")))
            while d and now - d[0][0] > self.keep:
                d.popleft()
        self.refs = {}
        for x, d in self.data.items():
            old = [s for s in d if self.lo <= now - s[0] <= self.hi]
            if len(old) < 3:
                continue
            ks = [s[2] for s in old if s[2] is not None]
            ps = [s[3] for s in old if s[3] is not None]
            self.refs[x] = (float(np.median([s[1] for s in old])),
                            float(np.median(ks)) if len(ks) >= 3 else None,
                            float(np.median(ps)) if len(ps) >= 3 else None)


class SigHistory:
    """SIG's price to buy each side (YES = ask, NO = 1 - bid) per market: one sample per main-cycle price read (about
    every 20 s), kept `keep` s; refs[xid] = (YES, NO) medians of what was seen between `lo` and `hi` seconds ago."""

    def __init__(self, keep=3900.0, lo=120.0, hi=3600.0):
        self.keep, self.lo, self.hi = keep, lo, hi
        self.data = defaultdict(deque)
        self.refs = {}
        self.seen = None  # the ctx.prices snapshot sampled last

    def add(self, prices, now):
        for x, pr in prices.items():
            d = self.data[x]
            d.append((now, side_quote(pr or {}, True, True), side_quote(pr or {}, False, True)))
            while d and now - d[0][0] > self.keep:
                d.popleft()
        self.refs = {}
        for x, d in self.data.items():
            old = [s for s in d if self.lo <= now - s[0] <= self.hi]
            ys = [s[1] for s in old if s[1] is not None]
            ns = [s[2] for s in old if s[2] is not None]
            self.refs[x] = (float(np.median(ys)) if len(ys) >= 3 else None,
                            float(np.median(ns)) if len(ns) >= 3 else None)


def dip_scan(ctx, fv, now, news_keys):
    """SIG-only dips, checked once per new SIG price read: a side's SIG price fell at least --dip-move below its median
    of the past hour and now sits at least --dip-edge under its trusted fair value, while Kalshi/Polymarket stayed put
    (no more than 1c against it, less than --news-move for it: real news goes the news way). A dip must show on two
    SIG reads in a row before it is bought. Returns the dips to buy, or None when there is no new SIG read."""
    a = ctx.args
    prices = ctx.prices
    if not prices or prices is ctx.sig_hist.seen:
        return None  # no new SIG read since the last scan
    ctx.sig_hist.seen = prices
    ctx.sig_hist.add(prices, now)
    if a.no_dips:
        return []
    holdings = getattr(ctx, "holdings_seen", {}) or {}
    cur = {}
    for m in ctx.markets:
        f, ref_f, ref_s = fv.get(m.xid) or {}, ctx.hist.refs.get(m.xid), ctx.sig_hist.refs.get(m.xid)
        if f.get("fv") is None or not f.get("ok") or ref_f is None or ref_s is None:
            continue
        for yes in (True, False):
            if (m.xid, "buy", yes) in news_keys or holdings.get(m.xid, 0.0) * (1 if yes else -1) < 0:
                continue
            best, sig_ref = side_quote(prices.get(m.xid) or {}, yes, buy=True), ref_s[0 if yes else 1]
            if best is None or sig_ref is None or not 0 < best < 1:
                continue
            p = f["fv"] if yes else 1 - f["fv"]
            outside = p - (ref_f[0] if yes else 1 - ref_f[0])
            drop, edge = sig_ref - best, p - best
            if not (-0.01 - 1e-9 <= outside < a.news_move) or not big_edge_ok(f, edge, a.max_edge):
                continue
            if drop >= a.dip_move - 1e-9 and edge >= a.dip_edge - 1e-9 and best <= floor_tick(p - a.min_edge) + 1e-9:
                cur[(m.xid, yes)] = {"m": m, "kind": "buy", "yes": yes, "p": p, "best": best, "move": outside,
                                     "ref": ref_f[0], "fv": f["fv"], "dip": True, "sig_ref": sig_ref}
    prev, ctx.dip_prev = ctx.dip_prev, set(cur)
    return [c for k, c in cur.items() if k in prev]


def news_scan(ctx, fv, now):
    """Fresh outside moves that SIG hasn't followed: list of candidate dicts. kind "buy": the side the move favours
    is now cheap on SIG; kind "exit": the move went against a side we hold and SIG still pays the old, higher price."""
    a = ctx.args
    out = []
    holdings = getattr(ctx, "holdings_seen", {}) or {}
    for m in ctx.markets:
        f = fv.get(m.xid) or {}
        ref = ctx.hist.refs.get(m.xid)
        if f.get("fv") is None or not f.get("ok") or ref is None:
            continue
        move = f["fv"] - ref[0]
        if abs(move) < a.news_move:
            continue
        sgn = 1 if move > 0 else -1
        # every venue that prices this market must have moved the same way
        venues = [(f.get("k"), ref[1]), (f.get("p"), ref[2])]
        priced = [(now_mid, ref_mid) for now_mid, ref_mid in venues if now_mid is not None and ref_mid is not None]
        if not priced:
            continue
        need = a.news_move / 2 if len(priced) > 1 else a.news_move
        if any(sgn * (now_mid - ref_mid) < need - 1e-9 for now_mid, ref_mid in priced):
            continue
        yes = move > 0
        base = {"m": m, "move": move, "ref": ref[0], "fv": f["fv"]}
        h = holdings.get(m.xid, 0.0)
        if h * sgn < 0:
            # the move hurts what we hold: sell it if SIG still pays more than its new fair value
            held_yes = h > 0
            p = f["fv"] if held_yes else 1 - f["fv"]
            best = side_quote(ctx.prices.get(m.xid) or {}, held_yes, buy=False)
            if best is not None and best >= p + a.exit_edge - 1e-9 and big_edge_ok(f, best - p, a.max_edge):
                out.append(dict(base, kind="exit", yes=held_yes, p=p, best=best))
            continue
        p = f["fv"] if yes else 1 - f["fv"]
        best = side_quote(ctx.prices.get(m.xid) or {}, yes, buy=True)
        if best is None or not 0 < best < 1 or best > floor_tick(p - a.min_edge) + 1e-9:
            continue  # SIG has already followed (or never had the edge)
        if not big_edge_ok(f, p - best, a.max_edge):
            continue
        out.append(dict(base, kind="buy", yes=yes, p=p, best=best))
    return out


def news_event(ctx, rec):
    rec = dict(rec, at=utc_now().strftime("%Y-%m-%d %H:%M:%SZ"))
    ctx.news_events.append(rec)
    append_log(dict(rec, type="news"))


def remember_unsure(ctx, bet, kind, p, holdings, cost):
    """A news or dip buy SIG never answered: remember the account before it, so the fill (if any) can join the pot."""
    m = bet.m
    ctx.news_unsure.append({"xid": m.xid, "side": bet.side, "yes": bet.yes, "pre": holdings.get(m.xid, 0.0),
                            "pre_cost": cost.get(m.xid, 0.0), "qty": bet.qty, "limit": bet.limit, "fair": p,
                            "edge": bet.edge, "title": m.title, "kind": kind})


def settle_unsure(ctx, holdings, cost):
    """After the hold, on a fresh account read (with ctx.lock held): an unanswered news/dip buy that did go through
    shows as a bigger position; it joins the pot's ledger, so the pot's Kelly sizing counts it."""
    if not ctx.news_unsure or time.monotonic() < ctx.unsure_until:
        return
    for u in ctx.news_unsure:
        got = min(u["qty"], max(0.0, (1 if u["yes"] else -1) * (holdings.get(u["xid"], 0.0) - u["pre"])))
        if got >= 1:
            paid = max(0.0, cost.get(u["xid"], 0.0) - u["pre_cost"]) or got * u["limit"]
            ctx.news.add(u["xid"], u["side"], got, paid, u["fair"], u["edge"], u["title"], kind=u["kind"])
            log("[%s] an unanswered %s buy did go through: %s contracts (%s) added to the pot" % (
                utc_now().strftime("%H:%M:%SZ"), u["kind"], money(got), money(paid)))
    ctx.news_unsure = []


def busy_reply(ctx, result):
    """Why a live news order wasn't (knowingly) traded, if SIG is the reason: "" otherwise. The market is tried
    again soon, from a fresh account read (after the hold that send() set for an unanswered batch)."""
    r = result or {}
    if r.get("unknown"):
        return "SIG never answered the order (HTTP %s); on hold until it has expired" % r.get("http")
    if r.get("busy"):
        return "SIG rate limited the order (HTTP 429, nothing placed)"
    if r.get("held"):
        return "not sent: trading on hold"
    return ""


def news_exit(ctx, fv, c, holdings, base):
    """The news went against a position we hold and SIG still pays the old price: sell it now.
    Returns "retry: <why>" when SIG didn't take the order because it was busy."""
    a = ctx.args
    m, yes = c["m"], c["yes"]
    h = holdings.get(m.xid, 0.0)
    if abs(h) < 1 or (h > 0) != yes:
        news_event(ctx, dict(base, result="skipped: position already gone"))
        return
    free_q = int(abs(h) - locked_qty(ctx, m.xid, holdings) + 1e-9)  # (never a lending basket's part of the holding)
    if free_q < 1:
        news_event(ctx, dict(base, result="hold: part of a lending basket (pays whoever wins)"))
        return
    f = fv.get(m.xid) or {}
    p = f["fv"] if yes else 1 - f["fv"]
    bids, asks = ctx.sig.book(m.xid)
    best = bids[0][0] if yes and bids else (round(1 - asks[0][0], 4) if (not yes and asks) else None)
    limit = ceil_tick(p + a.exit_edge)
    if best is None or best < limit - 1e-9 or not on_tick(limit):
        news_event(ctx, dict(base, result="hold: SIG already pays only %s (fair %.3f)" % (best, p)))
        return
    bet = Bet(m, yes, p, best, limit, best - p, best, qty=free_q, sell=True)
    bet.extra.update(news_exit=True, book=(bids, asks))
    if size_against_book(ctx.sig, bet, (bids, asks)) <= 0:
        return
    bets = apply_trial_rules(ctx, [bet]) if a.live else [bet]
    if not bets:
        return
    bet = bets[0]
    stamp = utc_now().strftime("%Y-%m-%d %H:%M:%SZ")
    log("[%s] NEWS against a holding: %s %s on %s, outside %.3f -> %.3f, SIG still pays %.3f -> selling %s for %s "
        "(limit %.3f)%s" % (stamp, m.race_name, "YES" if yes else "NO", m.party, c["ref"] if yes else 1 - c["ref"], p,
                            best, money(bet.qty), money(bet.fill_cash), bet.limit,
                            "" if not (a.plan_only or a.dry_run) else " [not sent]"))
    result, fills = send(ctx, [bet], stamp)
    traded, got = fills.get(0, (0.0, 0.0))
    if traded > 0:
        ctx.holdings_seen = dict(holdings)
        ctx.holdings_seen[m.xid] = h - traded if yes else h + traded
    busy = busy_reply(ctx, result)
    news_event(ctx, dict(base, result=("sold %s for %s" % (money(traded), money(got))) if traded > 0 else
                         busy if busy else
                         ("not sent" if a.plan_only or a.dry_run else "no fill"), limit=bet.limit, best=best,
                         fair=round(p, 4), http=(result or {}).get("http")))
    if busy:
        return "retry: " + busy


def news_act(ctx, fv, c):
    """Confirmed fresh move: check SIG's book, size from the news money (or sell what the news hurt), send, record.
    Called with ctx.lock held. Returns "retry: <why>" when nothing was traded because SIG was busy or the account
    still had open orders (they expire within seconds): the caller tries again shortly instead of after the cooldown."""
    a = ctx.args
    m, yes, p = c["m"], c["yes"], c["p"]
    dip = bool(c.get("dip"))  # a SIG-only dip (dip_scan) rather than an outside move
    what = "%s %s on %s" % (m.race_name, "YES" if yes else "NO", m.party)
    base = {"race": m.race_name, "market": m.title, "side": ("sell " if c["kind"] == "exit" else "") + (
        "yes" if yes else "no"), "outside_before": round(c["ref"], 4), "outside_now": round(c["fv"], 4)}
    if dip:
        base.update(kind="dip", sig_before=round(c["sig_ref"], 4), sig_seen=c["best"])
    tag = "SIG dip %.3f -> %.3f: " % (c["sig_ref"], c["best"]) if dip else ""
    if a.live:
        cash, holdings, cost, orders = ctx.sig.state()
        problem = position_problem(ctx, holdings)
        if problem and not a.dry_run:
            stop_bot(ctx, problem, utc_now().strftime("%Y-%m-%d %H:%M:%SZ"))
            return
        if orders:
            return "retry: %d open orders on the account" % len(orders)
        settle_unsure(ctx, holdings, cost)
    else:
        cash, holdings, cost = ctx.paper.cash, dict(ctx.paper.holdings), dict(ctx.paper.cost)
    if c["kind"] == "exit":
        return news_exit(ctx, fv, c, holdings, base)
    if holdings.get(m.xid, 0.0) * (1 if yes else -1) < 0:
        return
    bids, asks = ctx.sig.book(m.xid)
    best = asks[0][0] if yes and asks else (round(1 - bids[0][0], 4) if (not yes and bids) else None)
    limit = floor_tick(p - a.min_edge)
    if best is None or best > limit + 1e-9:
        news_event(ctx, dict(base, result=tag + "skipped: SIG already at %s" % best))
        return
    limit = min(limit, floor_tick(best + 2 * TICK))
    bet = Bet(m, yes, p, best, limit, p - best, min(best + TICK, limit))
    bet.extra.update(news=True, book=(bids, asks))
    prices = dict(ctx.prices)
    prices[m.xid] = {"bid": bids[0][0] if bids else None, "ask": asks[0][0] if asks else None,
                     "last": (ctx.prices.get(m.xid) or {}).get("last")}
    # (lending: what SIG has lent comes off the equity; with --lending on what it would still lend counts as cash)
    val = valuation(cash - lend_owed(ctx), holdings, cost, fv, prices)
    capital, free, positions = pot_money(ctx, val, cash + lend_spendable(ctx))  # one pot for news and dips
    size_pot(ctx, fv, val, holdings, cost, bet, free, positions)
    stake = min(bet.stake, a.news_max_order or float("inf"), free)
    if stake < a.min_order:
        news_event(ctx, dict(base, result=tag + "skipped: %s Kelly stake %s (pot: %s free of %s)" % (
            "{:g}x".format(a.pot_kelly), money(bet.stake), money(free), money(capital))))
        return
    bet.extra["cycle_stake"] = stake
    if not on_tick(limit) or size_against_book(ctx.sig, bet, (bids, asks)) <= 0:
        news_event(ctx, dict(base, result=tag + "skipped: nothing on SIG's book at %s or better" % limit))
        return
    bets = apply_trial_rules(ctx, [bet]) if a.live else [bet]
    if not bets:
        return
    bet = bets[0]
    stamp = utc_now().strftime("%Y-%m-%d %H:%M:%SZ")
    unsent = "" if not (a.plan_only or a.dry_run) else " [not sent: %s]" % ("dry run" if a.dry_run else "plan only")
    if dip:
        log("[%s] SIG DIP %s: SIG %.3f -> %.3f, fair %.3f (outside unchanged) -> buying %s for %s (limit %.3f)%s" % (
            stamp, what, c["sig_ref"], best, p, money(bet.qty), money(bet.fill_cash), bet.limit, unsent))
    else:
        log("[%s] NEWS %s: outside %.3f -> %.3f, SIG %.3f -> buying %s for %s (limit %.3f)%s" % (
            stamp, what, c["ref"] if yes else 1 - c["ref"], p, best, money(bet.qty), money(bet.fill_cash), bet.limit,
            unsent))
    result, fills = send(ctx, [bet], stamp)
    traded, paid = fills.get(0, (0.0, 0.0))
    if (result or {}).get("unknown"):
        remember_unsure(ctx, bet, "dip" if dip else "news", p, holdings, cost)
    if traded > 0:
        ctx.news.bought_at[m.xid] = time.time()
        ctx.news.add(m.xid, bet.side, traded, paid, p, bet.edge, m.title, kind="dip" if dip else "news")
        ctx.holdings_seen = dict(holdings)
        ctx.holdings_seen[m.xid] = holdings.get(m.xid, 0.0) + (traded if yes else -traded)
    busy = busy_reply(ctx, result)
    news_event(ctx, dict(base, result=tag + (("bought %s for %s" % (money(traded), money(paid))) if traded > 0 else
                                             busy if busy else
                                             ("not sent" if a.plan_only or a.dry_run else "no fill")),
                         limit=bet.limit, best=best, fair=round(p, 4), stake=round(stake),
                         http=(result or {}).get("http")))
    if busy:
        return "retry: " + busy


def news_tick(ctx, now=None):
    """One news check: outside prices from the feeds, the hour's history, confirmed moves acted on (under ctx.lock,
    so never at the same time as the main cycle's orders). Runs on the news thread when the bot runs."""
    a = ctx.args
    now = time.monotonic() if now is None else now
    kb, pb, health = ctx.feeds.snapshot(now)
    ctx.feed_health = health
    fair = ctx.fair_news or ctx.fair  # the news thread has its own FairValues (compute() keeps state)
    fv = fair.compute(kb, pb)
    if fair.degraded:
        ctx.news_seen.clear()
        return
    ctx.hist.add(fv, now)
    # The main cycle's cooldown / pending cancel don't hold news back: each news action reads the account itself and
    # waits (retrying within seconds) while any order is still open.
    if not ctx.prices or ctx.stopping or STOP_FILE.exists():
        return
    found = {(c["m"].xid, c["kind"], c["yes"]): c for c in news_scan(ctx, fv, now)}
    for k in list(ctx.news_seen):
        if k not in found:
            del ctx.news_seen[k]
    for k in found:
        ctx.news_seen.setdefault(k, now)
    dips = dip_scan(ctx, fv, now, set(found))  # once per new SIG price read (the main cycle's, every ~20 s)
    if dips is not None:  # a new SIG read: its dips replace whatever was left from the previous one
        ctx.dip_queue = sorted(dips, key=lambda c: -(c["p"] - c["best"]))
    if time.monotonic() < ctx.unsure_until:
        return  # a batch SIG never answered may still fill: no trading until it has expired (moves stay confirmed)
    ready = [k for k, t0 in ctx.news_seen.items()
             if now - t0 >= a.news_confirm and ctx.news_cool.get(k[0], 0.0) <= now]
    while ctx.news_times and now - ctx.news_times[0] > 60:
        ctx.news_times.popleft()
    # protective sells first, then the biggest moves; sells are never held back by the per-minute limit
    for k in sorted(ready, key=lambda k: (found[k]["kind"] != "exit", -abs(found[k]["move"]))):
        c = found[k]
        if c["kind"] != "exit" and len(ctx.news_times) >= a.news_per_min:
            break
        if news_attempt(ctx, fv, c, k, now):
            return
    # then at most one SIG-only dip per check (biggest edge first), so dips never keep news checks waiting; dips have
    # their own cooldown and per-minute count (never news capacity) and are tried only while dip money is left
    while ctx.dip_times and now - ctx.dip_times[0] > 60:
        ctx.dip_times.popleft()
    if not ctx.dip_queue or pot_room(ctx) < a.min_order:
        return
    while ctx.dip_queue:
        c = ctx.dip_queue.pop(0)
        k = (c["m"].xid, "dip", c["yes"])
        f = fv.get(k[0]) or {}
        if ctx.dip_cool.get(k[0], 0.0) > now or f.get("fv") is None or not f.get("ok"):
            continue
        p = f["fv"] if c["yes"] else 1 - f["fv"]  # fair value as of this check, not the scan's
        if p - c["best"] < a.dip_edge - 1e-9:
            continue
        if len(ctx.dip_times) >= a.news_per_min:
            return
        news_attempt(ctx, fv, dict(c, p=p, fv=f["fv"]), k, now)
        return


def pot_room(ctx):
    """Free pot cash, estimated from the last main cycle's account read (news_act checks it exactly): the pot's capital
    minus what its open positions cost, no more than the cash above the election reserve. inf before any cycle."""
    a = ctx.args
    if ctx.money_seen is None:
        return float("inf")
    cap_base, news_left = ctx.money_seen
    tied = sum(c for _, c in ctx.news.positions().values())
    return min(news_left, (a.reserve - a.news_reserve) * cap_base - tied)


def news_attempt(ctx, fv, c, k, now):
    """One news or dip action, under the lock. Returns True when this check should stop here: stopping, a hold, or
    SIG struggling (the other candidates wait for the next check)."""
    a = ctx.args
    news = k[1] != "dip"  # a dip has no confirmation timer: it is re-checked on the next SIG price reads
    cool, times, tkey = (ctx.news_cool, ctx.news_times, k[0]) if news else (ctx.dip_cool, ctx.dip_times, (k[0], "dip"))
    times.append(now)
    cool[k[0]] = now + a.news_cooldown
    ctx.news_seen.pop(k, None)
    try:
        with ctx.lock:
            if ctx.stopping or STOP_FILE.exists():
                return True
            if time.monotonic() < ctx.unsure_until:
                outcome = "hold"  # the main cycle's batch, sent while we waited for the lock, went unanswered
            else:
                with sig_patience(ctx, a.sig_patience):
                    outcome = news_act(ctx, fv, c)
    except Exception as e:  # noqa: BLE001 - only SIG being busy or unreachable is retried; anything else is raised
        if not transient(e):
            raise
        outcome = "retry: SIG busy or unreachable (%s)" % str(e)[:150]
    if outcome == "hold":  # nothing was tried: as before, ready again as soon as the hold ends
        cool[k[0]] = 0.0
        if news:
            ctx.news_seen[k] = now - a.news_confirm
        times.pop()
        return True
    if not (isinstance(outcome, str) and outcome.startswith("retry")):
        ctx.news_tries.pop(tkey, None)
        return False
    # nothing was traded: try again soon (a news move stays confirmed), backing off; after NEWS_TRIES tries the normal
    # cooldown applies
    tries = ctx.news_tries.get(tkey, 0) + 1
    what = "%s%s %s on %s" % ("" if news else "dip ", c["m"].race_name, "YES" if c["yes"] else "NO", c["m"].party)
    if tries > NEWS_TRIES:
        ctx.news_tries.pop(tkey, None)
        log("[%s] news %s: %s; giving up on it for %.0f s" % (utc_now().strftime("%H:%M:%SZ"), what,
                                                            outcome[len("retry: "):], a.news_cooldown))
        return True
    ctx.news_tries[tkey] = tries
    delay = min(a.news_cooldown, a.news_retry * 2 ** (tries - 1))
    cool[k[0]] = now + delay
    if news:
        ctx.news_seen[k] = now - a.news_confirm
    times.pop()
    log("[%s] news %s: %s; trying again in %.0f s" % (utc_now().strftime("%H:%M:%SZ"), what,
                                                     outcome[len("retry: "):], delay))
    return True


NEWS_TRIES = 6  # retries of one market (3, 6, 12, 24, 48, 96 s apart) before the normal cooldown


def news_loop(ctx):
    """The news thread: a news check every --tick seconds, whatever the main cycle is doing. SIG being busy is logged
    and tried again; twenty other failures in a row pause news for --news-cooldown seconds (the main cycle goes on)."""
    a = ctx.args
    fails = 0
    while not ctx.stopping:
        t0 = time.monotonic()
        try:
            news_tick(ctx)
            fails = 0
        except (Exception, SystemExit) as e:  # noqa: BLE001 - one bad check must not end news trading
            if transient(e):
                log("[%s] news check: SIG busy or unreachable: %s" % (utc_now().strftime("%H:%M:%SZ"), str(e)[:200]))
            else:
                fails += 1
                log("[%s] news check failed (%d in a row): %s" % (utc_now().strftime("%H:%M:%SZ"), fails, str(e)[:300]))
                if fails == 1 or fails % 10 == 0:
                    log(traceback.format_exc(limit=4))
                if a.live and ctx.sent_any and not a.dry_run:
                    with ctx.lock:
                        ctx.pending_cancel = True  # an order may be left open: the main cycle cancels it first
                if fails >= 20:
                    log("[%s] WARNING: news checks failed 20 times in a row; no news trading for %.0f s" % (
                        utc_now().strftime("%H:%M:%SZ"), a.news_cooldown))
                    fails = 0
                    ctx.halt.wait(a.news_cooldown)
                    continue
        ctx.halt.wait(max(0.05, a.tick - (time.monotonic() - t0)))


# --------------------------------------------------------------------------- reporting

def describe(b, with_qty=True):
    txt = "%-40s %-14s best %.3f  fair %.3f  edge %+5.1fc  limit %.3f" % (
        b.m.race_name[:40], b.label(), b.best, b.p, 100 * b.edge, b.limit)
    if with_qty:
        txt += "  qty %7s  %s %8s%s" % (money(b.qty), "proceeds" if b.sell else "cost", money(b.fill_cash),
                                        "  [news]" if b.extra.get("news") else
                                        "  [swap: selling gives up %.1f%%]" % (100 * b.extra["give"])
                                        if b.extra.get("swap") else "")
    return txt


def write_status(ctx, stamp, info, holdings, cost, fv, prices, sent, target, mode_note, source):
    a = ctx.args
    pot = pot_money(ctx, info, info["cash"])
    L = ["%s  %s  (prices: %s)" % (stamp, mode_note, source),
         "equity %s at fair value (cash %s + holdings %s), %s at SIG mid prices; P&L since start: %s at fair value, "
         "%s at SIG prices" % (money(info["equity"]), money(info["cash"]), money(info["held_value"]),
                               money(info["mark"]), "{:+,.0f}".format(info["equity"] - ctx.start_equity),
                               "{:+,.0f}".format(info["mark"] - ctx.start_equity)),
         "cash: core can spend %s (cash the pot isn't owed); opportunity pot (news + SIG dips) %s free of %s, %s in %d "
         "open trades; %.0f%% kept for election night" % (
             money(info["budget"]), money(pot[1]), money(pot[0]),
             money(sum(c for _, c in pot[2].values())), len(pot[2]), 100 * a.news_reserve)]
    sv = info.get("swap_view")
    if a.no_swaps:
        L.append("swaps: off")
    else:
        ch = (sv or {}).get("cheapest")
        L.append("swaps (sell a holding when the best bets return %.0f+ points more than selling it gives up, and the "
                 "risk model agrees): %s%s%s" % (
                     100 * a.swap_margin,
                     ("cheapest to sell now %s %s-%s (gives up %.1f%%), best bet %s %s-%s (returns %.1f%%)" % (
                         ch["m"].race_name, "YES" if ch["yes"] else "NO", ch["m"].party, 100 * ch["give"],
                         sv["best"].m.race_name, "YES" if sv["best"].yes else "NO", sv["best"].m.party,
                         100 * sv["r_best"])) if ch else "nothing to compare",
                     ("; pot money from a swap waiting: %s" % money(ctx.news.swap_cash))
                     if ctx.news is not None and ctx.news.swap_cash > 0 else "",
                     ("; last check: %s" % ctx.swap_note) if ctx.swap_note else ""))
    L.append(lending_line(ctx) if ctx.lend is not None else "lending: off")
    L.append("")
    if holdings:
        L.append("HOLDINGS                                  side    qty      cost  fair  SIG bid/ask   value@fair  "
                 "fair-SIG sell price")
        rows = []
        news_pos = ctx.news.positions() if ctx.news is not None else {}
        for xid, q in holdings.items():
            m = ctx.by_xid.get(xid)
            f = (fv.get(xid) or {}).get("fv")
            pr = prices.get(xid) or {}
            yes = q > 0
            p = None if f is None else (f if yes else 1 - f)
            sell_now = side_quote(pr, yes, buy=False)
            nq = news_pos.get((xid, "yes" if yes else "no"), (0, 0))[0]
            rows.append((-(abs(q) * (p or 0)), "%-40s %-5s %8s %8s %5s  %5s/%-5s %10s  %s%s" % (
                (m.title if m else xid)[:40], "YES" if yes else "NO", money(abs(q)), money(cost.get(xid, 0)),
                "-" if p is None else "%.3f" % p, pr.get("bid"), pr.get("ask"),
                "-" if p is None else money(abs(q) * p),
                "-" if p is None or sell_now is None else "%+.1fc" % (100 * (p - sell_now)),
                ("  (news %s)" % money(nq)) if nq else "")))
        L += [r for _, r in sorted(rows)]
        L.append("")
    L.append("TARGET (still to buy with core money, before the per-cycle cap): %s staked, expected +%s%s" % (
        money(info["target_stake"]), money(info["target_ev"]),
        "" if info.get("solver_ok") in (None, True) else "  [sizing solver failed: %s]" % info["solver"]))
    for b in target[:25]:
        L.append("  %-40s %-14s best %.3f  fair %.3f  edge %+5.1fc  stake %8s" % (
            b.m.race_name[:40], b.label(), b.best, b.p, 100 * b.edge, money(b.stake)))
    L.append("")
    if sent:
        L.append("THIS CYCLE'S ORDERS")
        L += ["  " + describe(b) for b in sent]
    else:
        L.append("No orders this cycle.")
    if ctx.feeds is not None:
        h = getattr(ctx, "feed_health", {}) or {}
        L.append("")
        L.append("FEEDS: Polymarket %s (%s/%s books, %s messages, %s reconnects), Kalshi %s/%s books, %s old" % (
            "connected" if h.get("poly_connected") else "DOWN", h.get("poly_books"), h.get("poly_want"),
            h.get("poly_msgs"), h.get("poly_reconnects"), h.get("kalshi_books"), h.get("kalshi_want"),
            "-" if h.get("kalshi_age") is None else "%.1fs" % h["kalshi_age"]))
    if ctx.news_events:
        L.append("")
        L.append("NEWS (latest first)")
        for e in list(ctx.news_events)[::-1][:12]:
            L.append("  %s  %-28s %-4s outside %.3f -> %.3f  %s" % (
                e["at"][5:16], e["race"][:28], e["side"], e["outside_before"], e["outside_now"], e["result"]))
    blocked = [s for s in info["skipped"] if "new this cycle" not in s["why"] and "one cycle ago" not in s["why"]]
    if blocked:
        L.append("")
        L.append("Edges not traded (fair value not trusted):")
        for s in sorted(blocked, key=lambda s: -s["edge"])[:15]:
            L.append("  %+5.1fc %-8s %-55s %s" % (100 * s["edge"], s["side"], s["market"][:55], s["why"]))
    STATUS_FILE.write_text("\n".join(L) + "\n", encoding="utf-8")


def append_log(rec):
    path = TRADER_DIR / ("%s.jsonl" % utc_now().strftime("%Y%m%d"))
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, separators=(",", ":"), default=str) + "\n")


def bet_json(b):
    return {"race": b.m.race_name, "market": b.m.title, "xid": b.m.xid, "side": b.side, "action": b.action,
            "best": b.best, "fair": round(b.p, 4), "edge": round(b.edge, 4), "limit": b.limit,
            "stake": round(b.stake or b.extra.get("cycle_stake", 0.0)), "qty": b.qty, "cash": round(b.fill_cash, 2),
            "news": bool(b.extra.get("news"))}


# --------------------------------------------------------------------------- main loop

class Ctx:
    feeds = None
    news = None

    def __init__(self):
        # The main cycle and the news thread share one account. ctx.lock is held while a news action reads the
        # account and SIG's book and trades, and while the main cycle plans (no SIG requests) and sends; so they never
        # trade at the same time, and a slow SIG never holds the lock for the main cycle's reads. trade_gen goes up
        # after every batch sent; the main cycle reads it before the account, and doesn't trade if it has moved.
        self.lock = threading.RLock()
        self.trade_gen = 0
        self.unsure_until = 0.0        # time.monotonic() until which nobody trades (a batch SIG never answered)
        self.halt = threading.Event()  # set when stopping: the news thread ends and nothing new is traded
        self.news_thread = None
        self.news_started = 0.0
        self.fair_news = None
        self.news_tries = {}           # xid -> news retries in a row (SIG busy), for the back-off
        self.sig_hist = SigHistory()   # SIG prices per market over the past hour (news thread), for SIG-only dips
        self.dip_prev = set()          # dips seen on the previous SIG price read (a dip must show on two in a row)
        self.dip_cool, self.dip_times = {}, deque()  # dips' own cooldown and per-minute count: never news capacity
        self.dip_queue = []            # dips from the latest SIG read, tried one per news check
        self.news_unsure = []          # news/dip buys SIG never answered, settled into the ledger after the hold
        self.money_seen = None         # (cap base, news money left) from the last main cycle, to skip futile dips
        self.swap_seen = set()         # holdings that qualified for a swap last cycle (two cycles in a row needed)
        self.swap_next = 0.0           # time.time() before which no full swap check runs (--swap-every)
        self.swap_note = ""            # the latest swap decision, for the status file
        self.swap_unsure = []          # (swap sale, quantity held before) from a batch SIG never answered
        self.lend = None               # Lending (--lending watch/on), None with --lending off

    @property
    def stopping(self):
        return self.halt.is_set()


NEWS_OVERTOOK = "a news trade went through while this cycle was reading SIG; trading next cycle"
UNSURE_NOTE = "an order batch SIG never answered may still fill: no trading until it has expired"


def recheck(ctx, bets):
    """Just before sending, each main-cycle order must still have its edge on fresh outside prices (live feeds, no
    request), so a plan made before a big move, or before a slow SIG read, never goes out on old fair values. Half a
    cent of slack either way. Without healthy feeds the plan stands, as before."""
    if ctx.feeds is None or not bets:
        return bets
    kb, pb, _ = ctx.feeds.snapshot()
    fv = ctx.fair.compute(kb, pb)
    if ctx.fair.degraded:
        return bets
    a = ctx.args
    keep = []
    for b in bets:
        f = fv.get(b.m.xid) or {}
        if f.get("fv") is None or not f.get("ok"):
            continue
        p = f["fv"] if b.yes else 1 - f["fv"]
        if b.sell and b.extra.get("swap"):
            # a swap sale: on fresh prices, selling may give up at most 1 point more than when it was planned
            ok = p <= b.limit * (1 + b.extra["give"] + 0.01) + 1e-9
        elif b.sell:  # exits sell at fair + exit edge or better; a news position may go at up to news_take under fair
            ok = b.limit >= p + (-a.news_take if b.extra.get("news") else a.exit_edge) - TICK - 1e-9
        else:
            ok = b.limit <= p - a.min_edge + TICK + 1e-9
        if ok:
            keep.append(b)
    return keep


def cancel_leftovers(ctx):
    """The main cycle's cancel of leftover open orders: one try, outside the lock (a busy SIG must not hold up news).
    Returns how many were cancelled, or None if SIG didn't confirm (the next cycle sees the orders and tries again)."""
    status, body = ctx.sig.post("/orders/cancel-all", {"tournamentId": ctx.sig.tid}, retry=False, timeout=15)
    if status == 200:
        return (body or {}).get("cancelled", 0)
    log("    cancel-all: HTTP %s %s" % (status, json.dumps(body)[:200]))
    return None


def swap_sold(ctx, b, traded, cash):
    """A swap sale filled: the pot's share of it (its shares go first) leaves the pot's ledger and its money waits to
    be reinvested (swap_cash); the market isn't bought back for --swap-cooldown; the value counts for --swap-day-max."""
    news, now = ctx.news, time.time()
    pot_q = min(traded, b.extra.get("pot_qty", 0))
    if pot_q > 0:
        part = cash * pot_q / traded
        news.sold(b.m.xid, b.side, pot_q, part, reason="swapped for a better bet")
        if news.swap_cash <= 0:
            news.swap_since = now
        news.swap_cash += part
    news.swapped_out[b.m.xid] = now
    news.swap_log.append([now, round(cash, 2)])
    news.save()


def settle_swap_unsure(ctx, holdings):
    """After the hold, on a fresh account read (ctx.lock held): a swap sale in a batch SIG never answered that did go
    through shows as a smaller position. It is recorded like any swap sale (pot ledger, money to reinvest, no buy-back,
    daily cap), its proceeds counted at the limit price, the least it could have fetched."""
    if not ctx.swap_unsure or time.monotonic() < ctx.unsure_until:
        return
    for b, pre in ctx.swap_unsure:
        now_q = holdings.get(b.m.xid, 0.0)
        sold = int(min(b.qty, max(0.0, (pre - now_q) if b.yes else (now_q - pre))) + 1e-9)
        if sold >= 1:
            swap_sold(ctx, b, sold, sold * b.limit)
            log("[%s] an unanswered swap sale did go through: %s %s on %s sold, about %s" % (
                utc_now().strftime("%H:%M:%SZ"), money(sold), "YES" if b.yes else "NO", b.m.race_name,
                money(sold * b.limit)))
    ctx.swap_unsure = []


def record_fills(ctx, out, fills, info):
    """After a main-cycle batch: the pot's ledger follows its exits and swap sales, and buys made with pot money from a
    swap (info["pot_swap"], spent first) join the pot as kind "swap"."""
    pot_left = info.get("pot_swap", 0.0)
    for i in sorted(fills):
        traded, cash = fills[i]
        b = out[i]
        if traded <= 0:
            continue
        if b.sell and b.extra.get("swap"):
            swap_sold(ctx, b, traded, cash)
        elif b.sell and b.extra.get("news"):
            ctx.news.sold(b.m.xid, b.side, traded, cash)
        if not b.sell:
            ctx.news.bought_at[b.m.xid] = time.time()
        if not b.sell and pot_left >= 1 and cash > 0:
            qty = int(traded * min(1.0, pot_left / cash) + 1e-9)
            if qty >= 1:
                paid = cash * qty / traded
                ctx.news.add(b.m.xid, b.side, qty, paid, b.p, b.edge, b.m.title, kind="swap")
                pot_left -= paid
                ctx.news.swap_cash = max(0.0, ctx.news.swap_cash - paid)
    if any(not out[i].sell and fills[i][0] > 0 for i in fills):
        ctx.news.save()


def run_cycle(ctx, prev_fv):
    a = ctx.args
    t0 = time.monotonic()
    stamp = utc_now().strftime("%Y-%m-%d %H:%M:%SZ")
    fv, source = current_fair_values(ctx)
    if ctx.news_thread is None:  # with a news thread, only that thread samples the history
        ctx.hist.add(fv, time.monotonic())
    # SIG requests run outside ctx.lock, so however slow SIG is, news trades never wait for them. The lock is held
    # only to check and plan (no SIG requests) and to send. trade_gen is read before the account: if a news trade goes
    # through after that, this cycle doesn't trade on what it read.
    gen, t_read = ctx.trade_gen, time.monotonic()  # t_read: a hold that ends after this covers this cycle's reads
    prices = ctx.sig.prices(ctx.xids)
    ctx.prices = prices
    account = ctx.sig.state() if a.live else None
    if ctx.lend is not None:  # SIG's lending picture (read-only, never raises) and the baskets on offer (no reads)
        lending_check(ctx)
        try:
            ctx.lend.scan = scan_baskets(ctx, prices, a.lending_min_margin)
        except Exception as e:  # noqa: BLE001 - a lending problem must never stop the main cycle
            ctx.lend.scan = ([], False)
            log("    basket scan failed: %s" % str(e)[:300])
    trade, note, cancel = True, "", False
    with ctx.lock:
        if ctx.stopping or STOP_FILE.exists():
            return prev_fv
        stale = a.live and ctx.trade_gen != gen
        if a.live:
            cash, holdings, cost, orders = account
            if stale:
                trade, note = False, NEWS_OVERTOOK
            else:
                problem = position_problem(ctx, holdings)
                if problem and not a.dry_run:
                    stop_bot(ctx, problem, stamp)
                    return prev_fv
                if a.dry_run:
                    if orders or problem:
                        note = "; ".join(x for x in ("%d open orders on the account (dry run: left alone)" % len(orders)
                                                     if orders else "", problem) if x)
                elif orders or ctx.pending_cancel:
                    trade, cancel = False, True
        else:
            cash, holdings, cost = ctx.paper.cash, dict(ctx.paper.holdings), dict(ctx.paper.cost)
        if t_read < ctx.unsure_until:  # read while an unanswered batch could still fill: may not show it
            trade, note = False, note or UNSURE_NOTE
        if ctx.cooldown:
            trade, note = False, note or "cooling down after an incomplete batch"
            ctx.cooldown = False
        if not stale and t_read >= ctx.unsure_until:  # a read that predates a news trade or a hold's end may not
            if a.live:                                  # show it: don't settle or trim the pot's ledger from it
                settle_unsure(ctx, holdings, cost)
                settle_swap_unsure(ctx, holdings)  # (before reconcile: a swap sale, not "no longer held")
            ctx.news.reconcile(holdings)
            ctx.holdings_seen = dict(holdings)
        exits, picks, target, info = make_plan(ctx, fv, prev_fv, prices, cash, holdings, cost, ctx.news)
        if not stale:
            ctx.money_seen = (info["cap_base"], info["news_budget"])
        if not hasattr(ctx, "start_equity"):
            ctx.start_equity = ctx.paper_start if not a.live else info["equity"]

    # this plan's SIG requests, outside the lock again: cancel leftover orders (one try), or size orders on the books
    out, cancelled, baskets = [], None, []
    if cancel:
        cancelled = cancel_leftovers(ctx)
        note = ("cancelled %s leftover open orders; not trading this cycle" % cancelled if cancelled is not None
                else "leftover open orders: SIG didn't confirm the cancel; trying again next cycle")
    elif trade:
        # the swap rule's expensive part (Kelly sizing runs) also stays outside the lock, so news is never kept waiting
        try:
            swaps = plan_swaps(ctx, fv, prices, cash - lend_owed(ctx), holdings, cost, info)  # (net of what SIG lent)
        except Exception as e:  # noqa: BLE001 - a swap problem must never stop the main cycle
            log("    swap check failed (no swaps for %.0f min): %s" % (10, str(e)[:300]))
            ctx.swap_next, swaps = time.time() + 600, []
        swaps = swaps[:max(0, MAX_BATCH - len(exits) - len(picks))]
        out = [b for b in exits + swaps + picks if size_against_book(ctx.sig, b) > 0]
        if ctx.lend is not None:  # baskets SIG lends on (reads the legs' books, giving up when SIG is slow): --lending on
            try:
                with sig_patience(ctx, 2 * LEND_PATIENCE):
                    baskets = plan_lending(ctx, fv, prices, holdings, info)
            except Exception as e:  # noqa: BLE001 - a lending problem must never stop the main cycle
                if time.time() - ctx.lend.plan_error_logged > 600:  # (SIG slow: this may repeat; logged every 10 min)
                    ctx.lend.plan_error_logged = time.time()
                    log("    lending plan failed (no baskets this cycle): %s" % str(e)[:300])
                baskets = []

    with ctx.lock:
        if cancelled is not None and ctx.trade_gen == gen:
            ctx.pending_cancel = False
        if out or baskets:
            why = (NEWS_OVERTOOK if ctx.trade_gen != gen else "stopping" if ctx.stopping or STOP_FILE.exists()
                   else UNSURE_NOTE if t_read < ctx.unsure_until else "")
            if why:
                out, baskets, note = [], [], note or why
        if baskets:
            # baskets first (free money). A filled basket pays back more than it costs (SIG lends its payout), so the
            # core's orders, planned on the buying power before it, stay affordable and go out as planned - unless
            # SIG never answered a basket order (then nobody trades until it has surely settled)
            try:
                touched = send_lending(ctx, baskets, stamp)
            except Exception as e:  # noqa: BLE001 - never stop the cycle; a basket may have gone out: hold
                touched = {x for b in baskets for x in b.group["xids"]}
                ctx.unsure_until = max(ctx.unsure_until, time.monotonic() + LEND_HOLD)
                ctx.lend.paused = "error while sending baskets: %s" % str(e)[:200]
                log("!! lending: %s. Lending paused until a restart; all trading holds %.0f s." % (ctx.lend.paused,
                                                                                                  LEND_HOLD))
            if out and time.monotonic() < ctx.unsure_until:
                out, note = [], note or UNSURE_NOTE
            elif touched:  # the core planned these markets before the baskets: they wait for a fresh account read
                out = [b for b in out if b.m.xid not in touched]
        if out:
            kept = recheck(ctx, out)
            if len(kept) < len(out):
                note = note or ("%d of %d orders dropped: their edge is gone on fresh outside prices" % (
                    len(out) - len(kept), len(out)))
            out = kept
        if out and a.live and not a.dry_run:  # (a dry run shows the full plan: nothing is sent anyway)
            out = apply_trial_rules(ctx, out)  # re-sizes from the books read above: no SIG request under the lock
        result, fills = send(ctx, out, stamp)
        record_fills(ctx, out, fills, info)
        if (result or {}).get("unknown"):  # remember swap sales SIG never answered: settled after the hold
            ctx.swap_unsure += [(b, holdings.get(b.m.xid, 0.0)) for b in out if b.sell and b.extra.get("swap")]
        if not a.live:
            ctx.holdings_seen = dict(ctx.paper.holdings)
        n_fv = sum(1 for r in fv.values() if r["fv"] is not None)
        n_ok = sum(1 for r in fv.values() if r["ok"])
        mode = ("LIVE DRY RUN" if a.dry_run else "LIVE") if a.live else ("plan only" if a.plan_only else "practice")
        log("[%s] %s | %s prices: fair values %d/%d (trusted %d) | SIG quotes %d | equity %s (SIG marks %s) cash %s | "
            "%d bets with %.0fc+ edge | target %s staked (+%s exp.) | orders: %d exits, %d buys, %s | %.1fs%s" % (
                stamp, mode, source, n_fv, len(fv), n_ok, len(prices), money(info["equity"]), money(info["mark"]),
                money(info["cash"]), info["candidates"], 100 * a.min_edge, money(info["target_stake"]),
                money(info["target_ev"]), sum(1 for b in out if b.sell), sum(1 for b in out if not b.sell),
                money(sum(b.fill_cash for b in out)), time.monotonic() - t0, (" | " + note) if note else ""))
        for b in out:
            log("    " + describe(b))
        if result:
            log("    result: HTTP %s, %s" % (result.get("http"), json.dumps(result.get("results"))[:600]))
        if info.get("solver_ok") is False:
            log("    sizing solver failed (%s): no new buys this cycle" % info["solver"])
        if ctx.fair.errors or ctx.fair.degraded:
            log("    venue problems: %s" % "; ".join(([ctx.fair.degraded] if ctx.fair.degraded else []) + ctx.fair.errors[:3]))
        if a.live:
            holdings_now, cost_now = holdings, cost
        else:
            holdings_now, cost_now = ctx.paper.holdings, ctx.paper.cost
        write_status(ctx, stamp, info, holdings_now, cost_now, fv, prices, out, target,
                     mode + ((" - " + note) if note else ""), source)
        ctx.cycles += 1
        if out or ctx.cycles % 15 == 1 or result or note:
            append_log({"at": stamp, "mode": mode, "note": note, "source": source, "equity": round(info["equity"], 2),
                        "mark": round(info["mark"], 2), "cash": round(info["cash"], 2), "fv_ok": n_ok,
                        "coverage": ctx.fair.coverage, "feeds": getattr(ctx, "feed_health", None),
                        "candidates": info["candidates"], "target_stake": round(info["target_stake"]),
                        "target_ev": round(info["target_ev"]), "target": [bet_json(b) for b in target[:40]],
                        "orders": [bet_json(b) for b in out], "result": result, "solver": info["solver"],
                        "venue_errors": ctx.fair.errors[:5],
                        "fair": {x: [None if r["fv"] is None else round(r["fv"], 4), r["k"], r["p"], r["ok"]]
                                 for x, r in fv.items()} if ctx.cycles % 15 == 1 else None})
    return {x: r["fv"] for x, r in fv.items() if r["fv"] is not None and r["ok"]}


def main():
    ap = argparse.ArgumentParser(description="Fractional-Kelly trader for the SIG Predictions Cup (practice by default).")
    ap.add_argument("--live", action="store_true", help="send real orders (default: practice, nothing is sent)")
    ap.add_argument("--dry-run", action="store_true",
                    help="read the real account and plan, but send nothing (no orders, no cancels)")
    ap.add_argument("--plan-only", action="store_true", help="practice account, print the plan, touch nothing")
    ap.add_argument("--once", action="store_true", help="run one main cycle and exit")
    ap.add_argument("--cancel-all", action="store_true", help="cancel every open order in the tournament and exit")
    ap.add_argument("--interval", type=float, default=20.0, help="seconds between main cycles")
    ap.add_argument("--tick", type=float, default=1.0, help="seconds between news checks")
    ap.add_argument("--no-feeds", action="store_true", help="no WebSocket/polling feeds: REST each cycle, no news")
    ap.add_argument("--kelly", type=float, default=0.10, help="Kelly fraction (risk aversion = 1 / this)")
    ap.add_argument("--reserve", type=float, default=0.20, help="cash share the core portfolio never spends")
    ap.add_argument("--news-reserve", type=float, default=0.10, help="cash share news trades never spend (election)")
    ap.add_argument("--race-cap", type=float, default=0.30,
                    help="safety cap on one race's share of equity (10%% Kelly stays well below it at today's prices)")
    ap.add_argument("--min-edge", type=float, default=0.03, help="min fair value minus price to buy")
    ap.add_argument("--exit-edge", type=float, default=0.005, help="sell a holding when SIG bids this much over fair")
    ap.add_argument("--max-edge", type=float, default=0.20, help="above this, trade only if both venues agree")
    ap.add_argument("--max-disagree", type=float, default=0.05, help="skip when Kalshi and Polymarket differ by more")
    ap.add_argument("--band", type=float, default=0.05, help="depth window around each venue's mid for weighting")
    ap.add_argument("--max-spread", type=float, default=0.10, help="ignore a venue book wider than this")
    ap.add_argument("--min-order", type=float, default=250.0, help="smallest buy worth sending (SUSQies)")
    ap.add_argument("--max-order", type=float, default=0.0, help="largest single core buy (SUSQies, 0 = no cap)")
    ap.add_argument("--max-spend", type=float, default=20000.0, help="max SUSQies of new core buys per cycle")
    ap.add_argument("--max-orders", type=int, default=25, help="max buys per cycle (a batch holds 50 orders)")
    ap.add_argument("--expire", type=int, default=10, help="order lifetime in seconds (at most half the interval)")
    ap.add_argument("--news-move", type=float, default=0.03, help="fair value move vs the last hour that counts as news")
    ap.add_argument("--news-confirm", type=float, default=10.0, help="seconds a news gap must last before trading")
    ap.add_argument("--news-cooldown", type=float, default=300.0, help="seconds before the same market is tried again")
    ap.add_argument("--news-per-min", type=int, default=6, help="max news buys tried per minute (sells always go)")
    ap.add_argument("--news-max-order", type=float, default=0.0,
                    help="largest single news or dip buy (SUSQies, 0 = no cap beyond Kelly and the pot)")
    ap.add_argument("--news-take", type=float, default=0.01, help="sell a news position once SIG pays fair minus this")
    ap.add_argument("--news-min-gain", type=float, default=0.01, help="...and at least this much over its cost")
    ap.add_argument("--news-retry", type=float, default=3.0,
                    help="seconds before a news trade SIG was too busy for is tried again (instead of --news-cooldown)")
    ap.add_argument("--dip-move", type=float, default=0.03,
                    help="SIG-only dip: SIG's price fell at least this much below its median of the past hour...")
    ap.add_argument("--dip-edge", type=float, default=0.05, help="...and sits at least this far under fair value")
    ap.add_argument("--no-dips", action="store_true", help="don't buy SIG-only dips")
    ap.add_argument("--pot-kelly", type=float, default=0.5,
                    help="Kelly fraction for news and dip buys, on the pot's own wealth (0.5 = half Kelly)")
    ap.add_argument("--no-swaps", action="store_true", help="never sell a holding to buy better bets")
    ap.add_argument("--swap-margin", type=float, default=0.03,
                    help="swap: sell a holding when the best bets return this much more than selling it gives up "
                         "(0.03 = 3 percentage points), and the Kelly risk model agrees")
    ap.add_argument("--swap-max", type=float, default=15000.0, help="max SUSQies of holdings sold for swaps per cycle")
    ap.add_argument("--swap-day-max", type=float, default=40000.0, help="max SUSQies sold for swaps in 24 hours")
    ap.add_argument("--swap-every", type=float, default=120.0,
                    help="seconds between full swap checks (each runs the Kelly sizing a few times); twice "
                         "this after a check that found nothing clear")
    ap.add_argument("--swap-cooldown", type=float, default=6 * 3600.0,
                    help="seconds before a market sold for a swap may be bought again")
    ap.add_argument("--swap-wait", type=float, default=1800.0,
                    help="seconds pot money from a swap waits to be reinvested before it goes back to news and dips")
    ap.add_argument("--lending", choices=("off", "watch", "on"), default="watch",
                    help="SIG lending on linked markets (ALL advance). watch: check whether SIG links markets and lends "
                         "on baskets, report what they'd be worth, trade nothing. on: also trade - buy baskets below "
                         "what they surely pay and complete holdings into baskets as soon as SIG lends on them")
    ap.add_argument("--lending-every", type=float, default=600.0,
                    help="seconds between reads of SIG's linked markets (the collateral is read every cycle while "
                         "lending is live or --lending is on and SIG links markets)")
    ap.add_argument("--lending-min-margin", type=float, default=0.01,
                    help="a basket must cost at least this much less than it surely pays (per basket)")
    ap.add_argument("--lending-max-order", type=float, default=20000.0, help="largest basket order (SUSQies)")
    ap.add_argument("--lending-max-orders", type=int, default=4, help="basket orders per cycle")
    ap.add_argument("--lending-trial", type=float, default=200.0,
                    help="size of basket orders (SUSQies) until a filled basket has shown that SIG lends on it (at most "
                         "%d such orders per start)" % LEND_MAX_TRIALS)
    ap.add_argument("--lending-max-owed", type=float, default=1.0,
                    help="no new baskets once what SIG has lent reaches this share of the equity (a race SIG hasn't "
                         "resolved by the end is closed out at its 5-hour average price, which can be below a "
                         "basket's payout)")
    ap.add_argument("--lending-capital-value", type=float, default=0.05,
                    help="what a SUSQie freed by completing a basket is worth to the core until the results (0.05 = "
                         "5%%): a completing leg is bought while its fair value - price + this x (1 - price) >= 0")
    ap.add_argument("--sig-patience", type=float, default=8.0,
                    help="seconds a news trade's SIG reads may take when SIG is busy before it gives up and tries again")
    ap.add_argument("--trial-stake", type=float, default=1000.0,
                    help="live: size of the first order of each kind (buy/sell x YES/NO), sent alone and checked")
    ap.add_argument("--scenarios", type=int, default=20000, help="simulated elections for sizing")
    ap.add_argument("--rpm", type=float, default=85.0, help="SIG reads per minute (account limit 100)")
    ap.add_argument("--base", default=DEFAULT_BASE)
    a = ap.parse_args()
    if a.dry_run:
        a.live = True  # a dry run reads the real account
    if a.live and a.plan_only:
        a.live = False
    a.expire = max(5, min(a.expire, int(a.interval / 2)))
    if a.pot_kelly <= 0:
        ap.error("--pot-kelly must be above 0 (use --no-dips and a high --news-move to stop news and dip buys)")
    a.news_reserve = min(a.news_reserve, a.reserve)

    TRADER_DIR.mkdir(parents=True, exist_ok=True)
    client, account, problem = connect(a.base, a.rpm, interactive=False)
    if client is None:
        raise SystemExit(problem)
    slug = "midterm-elections"
    if CONFIG_FILE.exists():
        slug = json.loads(CONFIG_FILE.read_text(encoding="utf-8")).get("slug") or slug
    tinfo = client.get("/tournaments/%s" % urllib.parse.quote(slug, safe=""))
    tinfo.setdefault("slug", slug)
    sig = Sig(client, tinfo)
    if a.cancel_all:
        log("cancelled %s open orders" % sig.cancel_all())
        return

    ctx = Ctx()
    ctx.args, ctx.sig, ctx.cycles = a, sig, 0
    ctx.pending_cancel, ctx.cooldown, ctx.sent_any, ctx.validated = False, False, False, set()
    ctx.expected_sign = {}
    ctx.markets, generated = load_universe()
    ctx.by_xid = {m.xid: m for m in ctx.markets}
    ctx.members = defaultdict(list)
    for m in ctx.markets:
        ctx.members[m.race].append(m)
    ctx.xids = [m.xid for m in ctx.markets]
    ctx.fair = FairValues(ctx.markets, a.band, a.max_spread, a.max_disagree)
    ctx.scen = Scenarios(a.scenarios)
    ctx.hist = FvHistory()
    ctx.prices = {}
    ctx.news_seen, ctx.news_cool, ctx.news_times, ctx.news_events = {}, {}, deque(), deque(maxlen=50)
    ctx.news = NewsBook(TRADER_DIR / ("news.json" if a.live and not a.dry_run else
                                      "news_dry.json" if a.dry_run else "news_paper.json"))
    ctx.lend = Lending(a.lending) if a.lending != "off" else None
    if not a.live:
        ctx.paper = Paper.load(tinfo.get("initialBalance") or 100000)
        ctx.paper_start = float(tinfo.get("initialBalance") or 100000)
    # P&L in the status is against what the account started the tournament with, not against a restart
    ctx.start_equity = float(tinfo.get("initialBalance") or 100000)
    mode = ("LIVE DRY RUN (nothing is sent)" if a.dry_run else "LIVE") if a.live else (
        "PLAN-ONLY" if a.plan_only else "PRACTICE")
    log("%s mode: %d SIG markets in %d races (mapping from %s), tournament %s ends %s; %s Kelly, opportunity pot "
        "%.0f%% (%.0f%% of the money kept for election night), race cap %.0f%%, min edge %.0fc, cycle %.0f s, news "
        "check every %.0f s" % (
            mode, len(ctx.markets), len(ctx.members), generated, tinfo.get("name"), tinfo.get("endDate"),
            "{:.0%}".format(a.kelly), 100 * (a.reserve - a.news_reserve), 100 * a.news_reserve, 100 * a.race_cap,
            100 * a.min_edge, a.interval, a.tick))
    log("swaps: %s" % ("off" if a.no_swaps else
                       "sell a holding when the best bets return %.0f+ points more than selling it gives up and the "
                       "Kelly risk model agrees; at most %s per cycle and %s a day; checked every %.0f s; a market sold "
                       "isn't bought back for %.0f h" % (100 * a.swap_margin, money(a.swap_max), money(a.swap_day_max),
                                                         a.swap_every, a.swap_cooldown / 3600)))
    log("lending: %s" % {
        "off": "off",
        "watch": "watch - checks every %.0f min whether SIG links markets and lends on baskets of them, and reports "
                 "what they'd be worth; trades nothing (--lending on trades them)" % (a.lending_every / 60),
        "on": "ON - as soon as SIG links markets: up to %d small baskets (at most %s each) show whether it lends on "
              "them; if it does, completes holdings into baskets (freeing their money for the core) and buys baskets "
              "at least %.1fc below what they surely pay, up to %s an order and %d a cycle, until what it has lent "
              "reaches %.0f%% of the equity; if a filled basket gets nothing lent on it, baskets stop" % (
                  LEND_MAX_TRIALS, money(a.lending_trial), 100 * a.lending_min_margin, money(a.lending_max_order),
                  a.lending_max_orders, 100 * a.lending_max_owed)}[a.lending])
    if a.live and not a.dry_run:
        log("LIVE: real orders will be sent (max %s of core buys per cycle, news buys %s; first order of each kind "
            "%s). Create %s to stop." % (money(a.max_spend), ("up to %s" % money(a.news_max_order)) if a.news_max_order
                                         else "sized by Kelly on the opportunity pot", money(a.trial_stake), STOP_FILE))

    if not a.no_feeds:
        from feeds import Feeds
        ctx.feeds = Feeds(ctx.markets, log)
        ctx.feeds.start()
        t_start = time.monotonic()
        while time.monotonic() - t_start < 30:
            kb, pb, h = ctx.feeds.snapshot()
            if h["poly_connected"] and h["poly_books"] >= 0.9 * h["poly_want"] and h["kalshi_books"] >= 0.9 * h["kalshi_want"]:
                break
            time.sleep(1)
        log("feeds: %s" % json.dumps(ctx.feeds.snapshot()[2]))

    # one fair-value snapshot first, so the first cycle can already check that an edge has lasted
    seed, _ = current_fair_values(ctx)
    ctx.hist.add(seed, time.monotonic())
    prev_fv = {x: r["fv"] for x, r in seed.items() if r["fv"] is not None and r["ok"]}
    time.sleep(min(a.interval, 10.0))
    if ctx.feeds is not None and not a.once:
        ctx.fair_news = FairValues(ctx.markets, a.band, a.max_spread, a.max_disagree)
        start_news_thread(ctx)
        log("news checks run on their own thread, every %.0f s; SIG-only dips: %s" % (
            a.tick, "off" if a.no_dips else "%.0fc drop, %.0fc under fair" % (100 * a.dip_move, 100 * a.dip_edge)))
        log("news and dip buys: %s Kelly on the opportunity pot (%.0f%% of the capital), one pot for both" % (
            "{:g}x".format(a.pot_kelly), 100 * (a.reserve - a.news_reserve)))
    failures, busy_since, warned = 0, None, 0.0
    next_cycle = time.monotonic()
    while True:
        if STOP_FILE.exists():
            shut_down(ctx)
            return
        if (ctx.news_thread is not None and not ctx.news_thread.is_alive() and not ctx.stopping
                and time.monotonic() - ctx.news_started > 60):
            log("[%s] WARNING: the news thread ended; starting it again" % utc_now().strftime("%H:%M:%SZ"))
            start_news_thread(ctx)
        now = time.monotonic()
        if now >= next_cycle:
            next_cycle = now + a.interval
            try:
                prev_fv = run_cycle(ctx, prev_fv)
                failures, busy_since = 0, None
                if a.once:
                    if ctx.feeds is not None:
                        ctx.feeds.stop()
                    return
            except Exception as e:  # one bad cycle must not kill the bot; the next one starts from fresh reads
                prev_fv = {}  # don't let an edge 'persist' across a gap
                if transient(e) and not a.once:  # SIG busy or down: skip this cycle, not a reason to give up
                    busy_since = busy_since or now
                    log("[%s] cycle skipped, SIG busy or unreachable: %s" % (utc_now().strftime("%H:%M:%SZ"),
                                                                             str(e)[:300]))
                    if now - busy_since >= 1800 and now - warned >= 1800:
                        warned = now
                        log("[%s] WARNING: SIG busy or unreachable for %.0f min; still trying every cycle" % (
                            utc_now().strftime("%H:%M:%SZ"), (now - busy_since) / 60))
                else:
                    failures += 1
                    log("[%s] cycle failed (%d in a row): %s" % (utc_now().strftime("%H:%M:%SZ"), failures,
                                                                str(e)[:300]))
                    log(traceback.format_exc(limit=4))
                    if a.live and ctx.sent_any and not a.dry_run:
                        with ctx.lock:
                            ctx.pending_cancel = True
                    if failures >= 20:
                        ctx.halt.set()
                        raise
        time.sleep(max(0.2, min(1.0, next_cycle - time.monotonic())))


def start_news_thread(ctx):
    ctx.news_thread = threading.Thread(target=news_loop, args=(ctx,), name="news", daemon=True)
    ctx.news_started = time.monotonic()
    ctx.news_thread.start()


def shut_down(ctx):
    """STOP file: nothing new is traded, a news action in flight finishes, open orders are cancelled (live), the feeds
    and the news thread end."""
    a = ctx.args
    if STOP_FILE.exists():
        log("STOP file found (%s): %s" % (STOP_FILE, STOP_FILE.read_text(encoding="utf-8").strip()[:300]))
    ctx.halt.set()
    locked = ctx.lock.acquire(timeout=120)
    try:
        if a.live and not a.dry_run:
            try:
                log("cancelled %s open orders" % ctx.sig.cancel_all())
            except Exception as e:  # e.g. not enrolled yet, so nothing to cancel
                log("cancel-all on stop: %s" % str(e)[:200])
    finally:
        if locked:
            ctx.lock.release()
    if ctx.feeds is not None:
        ctx.feeds.stop()
    if ctx.news_thread is not None:
        ctx.news_thread.join(timeout=10)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        sys.exit(130)
