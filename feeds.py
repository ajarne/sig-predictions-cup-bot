"""
feeds.py - live order books from Polymarket (WebSocket) and Kalshi (batch polling), for trader.py.

PolyFeed: one WebSocket to wss://ws-subscriptions-clob.polymarket.com/ws/market subscribed to every YES token. The
  server sends a full "book" per token on subscribe, then "price_change" events
  ({"price_changes": [{"asset_id", "price", "size", "side": "BUY"|"SELL", ...}]}, or the older
  {"asset_id", "changes": [{"price", "side", "size"}]}). Size 0 removes a level. Changes for tokens we didn't ask
  for (the NO side of the same market arrives in the same message) are ignored. A PING every 10 s keeps the socket
  open; a drop reconnects with backoff and fresh snapshots. Every `resync` seconds the books are also replaced from
  the REST batch endpoint, in case a message was ever missed.
KalshiFeed: GET /markets/orderbooks for 100 tickers per request (three requests for every race), every `poll` s.
Feeds.snapshot() returns copies of both sets of books (best levels first, as venue_quote() expects) and their health.
"""

import json
import threading
import time
import urllib.parse

from venues import KALSHI_BASES, Http, Polymarket, parse_kalshi_book

POLY_WS = "wss://ws-subscriptions-clob.polymarket.com/ws/market"


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class PolyFeed(threading.Thread):
    def __init__(self, tokens, log, resync=600.0):
        super().__init__(daemon=True, name="poly-feed")
        self.tokens = sorted({str(t) for t in tokens})
        self.want = set(self.tokens)
        self.log, self.resync = log, resync
        self.lock = threading.Lock()
        self.bids, self.asks, self.updated = {}, {}, {}
        self.connected = False
        self.last_msg = 0.0
        self.msgs = 0
        self.reconnects = 0
        self.last_resync = 0.0
        self.stop_flag = threading.Event()
        self.rest = Polymarket(per_second=5, log=lambda m: None)

    # ---- message handling (also used by the tests)
    def _levels(self, levels):
        out = {}
        for l in levels or []:
            p, s = _f((l or {}).get("price")), _f((l or {}).get("size"))
            if p is not None and s is not None and s > 0:
                out[p] = s
        return out

    def handle(self, data, now=None):
        now = time.monotonic() if now is None else now
        events = data if isinstance(data, list) else [data]
        with self.lock:
            for e in events:
                if not isinstance(e, dict):
                    continue
                et = e.get("event_type")
                if et == "book" or (et is None and "bids" in e and "asks" in e and e.get("asset_id") is not None):
                    t = str(e.get("asset_id"))
                    if t in self.want:
                        self.bids[t], self.asks[t] = self._levels(e.get("bids")), self._levels(e.get("asks"))
                        self.updated[t] = now
                elif et == "price_change":
                    changes = e.get("price_changes")
                    if changes is None:
                        changes = [dict(c, asset_id=e.get("asset_id")) for c in e.get("changes") or []]
                    for c in changes:
                        t = str(c.get("asset_id"))
                        if t not in self.want or t not in self.bids:
                            continue
                        side = str(c.get("side") or "").upper()
                        book = self.bids[t] if side == "BUY" else self.asks[t] if side == "SELL" else None
                        p, s = _f(c.get("price")), _f(c.get("size"))
                        if book is None or p is None or s is None:
                            continue
                        if s > 0:
                            book[p] = s
                        else:
                            book.pop(p, None)
                        self.updated[t] = now
            self.msgs += 1

    def rest_resync(self):
        self.last_resync = time.monotonic()
        try:
            books = self.rest.books(self.tokens)
        except Exception as e:  # noqa: BLE001 - a failed resync just waits for the next one
            self.log("    Polymarket resync failed: %s" % str(e)[:120])
            return
        now = time.monotonic()
        with self.lock:
            for t, b in books.items():
                if b is not None and t in self.want:
                    self.bids[t] = {p: q for p, q in b.get("bids") or [] if q > 0}
                    self.asks[t] = {p: q for p, q in b.get("asks") or [] if q > 0}
                    self.updated[t] = now

    def run(self):
        from websockets.sync.client import connect
        backoff = 1.0
        while not self.stop_flag.is_set():
            try:
                with connect(POLY_WS, open_timeout=10, close_timeout=2, ping_interval=None, max_size=None) as ws:
                    with self.lock:  # books from before a drop may be stale; the subscription resends them all
                        self.bids, self.asks, self.updated = {}, {}, {}
                    ws.send(json.dumps({"assets_ids": self.tokens, "type": "market"}))
                    self.connected, backoff = True, 1.0
                    self.last_msg = last_ping = self.last_resync = time.monotonic()  # the socket sends fresh books
                    while not self.stop_flag.is_set():
                        now = time.monotonic()
                        if now - last_ping >= 10:
                            ws.send("PING")
                            last_ping = now
                        if now - self.last_resync >= self.resync:
                            self.rest_resync()
                        try:
                            msg = ws.recv(timeout=2)
                        except TimeoutError:
                            if time.monotonic() - self.last_msg > 60:
                                raise ConnectionError("no message for 60 s")
                            continue
                        self.last_msg = time.monotonic()
                        if not msg or msg == "PONG":
                            continue
                        try:
                            self.handle(json.loads(msg))
                        except ValueError:
                            continue
            except Exception as e:  # noqa: BLE001 - any failure: reconnect
                self.connected = False
                self.reconnects += 1
                if not self.stop_flag.is_set():
                    self.log("    Polymarket feed: %s; reconnecting in %.0f s" % (str(e)[:120], backoff))
                self.stop_flag.wait(backoff)
                backoff = min(60.0, backoff * 2)
        self.connected = False

    def snapshot(self):
        with self.lock:
            books = {t: {"bids": sorted(self.bids[t].items(), reverse=True), "asks": sorted(self.asks[t].items())}
                     for t in self.bids}
            updated = dict(self.updated)
        return books, updated


class KalshiFeed(threading.Thread):
    def __init__(self, tickers, log, poll=3.0):
        super().__init__(daemon=True, name="kalshi-feed")
        self.tickers = sorted({str(t) for t in tickers})
        self.log, self.poll = log, poll
        self.http = Http("Kalshi", per_second=8, timeout=10)
        self.base = KALSHI_BASES[0]
        self.lock = threading.Lock()
        self.books = {}
        self.fetched_at = 0.0
        self.errors = 0
        self.polls = 0
        self.stop_flag = threading.Event()

    def fetch(self):
        books = {}
        for i in range(0, len(self.tickers), 100):
            q = urllib.parse.urlencode([("tickers", t) for t in self.tickers[i:i + 100]])
            r = self.http.request("GET", self.base + "/markets/orderbooks?" + q)
            for ob in (r or {}).get("orderbooks") or []:
                if ob.get("ticker"):
                    books[ob["ticker"]] = parse_kalshi_book({"orderbook_fp": ob.get("orderbook_fp") or {}})
        return books

    def run(self):
        while not self.stop_flag.is_set():
            t0 = time.monotonic()
            try:
                books = self.fetch()
                with self.lock:
                    self.books, self.fetched_at = books, time.monotonic()
                self.polls += 1
            except Exception as e:  # noqa: BLE001 - keep polling; the trader sees the age of the data
                self.errors += 1
                if self.errors % 20 == 1:
                    self.log("    Kalshi poll failed (%d so far): %s" % (self.errors, str(e)[:120]))
                alt = [b for b in KALSHI_BASES if b != self.base]
                if alt and self.errors % 5 == 0:
                    self.base = alt[0]
            self.stop_flag.wait(max(0.2, self.poll - (time.monotonic() - t0)))

    def snapshot(self):
        with self.lock:
            return dict(self.books), self.fetched_at


class Feeds:
    def __init__(self, markets, log, kalshi_poll=3.0, poly_resync=600.0):
        self.poly = PolyFeed([m.poly for m in markets if m.poly], log, poly_resync)
        self.kalshi = KalshiFeed([m.kalshi for m in markets if m.kalshi], log, kalshi_poll)

    def start(self):
        self.poly.start()
        self.kalshi.start()

    def stop(self):
        self.poly.stop_flag.set()
        self.kalshi.stop_flag.set()

    def snapshot(self, now=None):
        now = time.monotonic() if now is None else now
        pb, _ = self.poly.snapshot()
        kb, k_at = self.kalshi.snapshot()
        health = {"poly_connected": self.poly.connected, "poly_books": len(pb), "poly_want": len(self.poly.want),
                  "kalshi_books": len(kb), "kalshi_want": len(self.kalshi.tickers),
                  "kalshi_age": (now - k_at) if k_at else None, "poly_msgs": self.poly.msgs,
                  "poly_reconnects": self.poly.reconnects, "kalshi_errors": self.kalshi.errors}
        if not self.poly.connected:
            pb = {}  # a dropped socket means these books may be stale: don't use them
        if not k_at or now - k_at > 20:
            kb = {}
        return kb, pb, health
