#!/usr/bin/env python3
"""
research/collect.py - download everything public about the SIG tournament, for analysis. Read-only.

Saves into data/research/<UTC time>/ (and points data/research/latest at it):
  meta.json             run info, counts, errors
  markets.json          SIG markets with their exchanges (initial and latest prices)
  mapping.json          SIG exchange -> Kalshi ticker / Polymarket token, from the latest fair_values CSV
  leaderboards.json     {period: {sort: [entries]}}: periods 1d 7d 30d all, sorts pnl roi volume trades, top 200
  relationships.json    the engine's links between markets (mutually exclusive, implication, ...)
  constraints.json      the engine's price-constraint checks on those links (violations)
  books.json            {marketId: order book, depth 200, with asOf per exchange}
  candles_1h.json       {exchangeId: hourly candles since --since}
  trades/<exchangeId>.json   every trade since --since (price, size, side, time)
  ext_kalshi_1h.json    {ticker: hourly candlesticks}       (separate thread: not SIG's rate limit)
  ext_poly_1h.json      {token: [{t, p}] hourly prices}

SIG reads are paced at --rpm (default 85 of the 100 per minute allowed). Progress goes to stdout.
Run:  python3 research/collect.py [--since 2026-10-01] [--max-pages 400]
"""

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sig_discover import (DATA_DIR, DEFAULT_BASE, Client, combined_book, connect, resolve_tournament,  # noqa: E402
                          try_get)
from venues import CLOB, Http, Kalshi, VenueError  # noqa: E402


def say(msg):
    print("%s %s" % (dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S"), msg), flush=True)


def dump(path, obj):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def latest_mapping():
    files = sorted(DATA_DIR.glob("fair_values_*.csv"))
    if not files:
        return {}
    with open(files[-1], newline="", encoding="utf-8") as f:
        return {r["sig_exchange_id"]: {k: r.get(k) for k in (
            "sig_market_id", "title", "race", "party", "kalshi_ticker", "poly_token", "fair_value", "k_mid", "p_mid")}
            for r in csv.DictReader(f)}


def external_history(mapping, since_ts, out_dir, errors):
    """Hourly Kalshi candlesticks and Polymarket prices for every matched market."""
    end_ts = int(time.time())
    kalshi, k_out = Kalshi(per_second=8.0, log=say), {}
    tickers = sorted({m["kalshi_ticker"] for m in mapping.values() if m.get("kalshi_ticker")})
    for i, tk in enumerate(tickers, 1):
        series = tk.split("-")[0]
        try:
            r = kalshi.get("/series/%s/markets/%s/candlesticks" % (series, urllib.parse.quote(tk, safe="")),
                           {"start_ts": since_ts, "end_ts": end_ts, "period_interval": 60}, ok404=True)
            k_out[tk] = (r or {}).get("candlesticks") or []
        except VenueError as e:
            errors.append({"step": "kalshi candles", "id": tk, "error": str(e)[:200]})
        if i % 50 == 0:
            say("    external: Kalshi %d/%d" % (i, len(tickers)))
    dump(out_dir / "ext_kalshi_1h.json", k_out)
    clob, p_out = Http("Polymarket CLOB", per_second=5.0), {}
    tokens = sorted({m["poly_token"] for m in mapping.values() if m.get("poly_token")})
    for i, tok in enumerate(tokens, 1):
        try:
            r = clob.request("GET", CLOB + "/prices-history",
                             {"market": tok, "startTs": since_ts, "endTs": end_ts, "fidelity": 60}, ok404=True)
            p_out[tok] = (r or {}).get("history") or []
        except VenueError as e:
            errors.append({"step": "poly history", "id": tok, "error": str(e)[:200]})
        if i % 50 == 0:
            say("    external: Polymarket %d/%d" % (i, len(tokens)))
    dump(out_dir / "ext_poly_1h.json", p_out)
    say("    external history done: Kalshi %d, Polymarket %d" % (len(k_out), len(p_out)))


class Pool:
    """One SIG client per worker thread, each paced at rpm / workers, so together they stay under rpm."""

    def __init__(self, base, key, rpm, workers):
        self.base, self.key, self.rate = base, key, rpm / max(1, workers)
        self.local, self.lock, self.clients = threading.local(), threading.Lock(), []

    def client(self):
        c = getattr(self.local, "c", None)
        if c is None:
            c = self.local.c = Client(self.base, self.key, self.rate)
            with self.lock:
                self.clients.append(c)
        return c

    def calls(self):
        return sum(c.calls for c in self.clients)


def main():
    ap = argparse.ArgumentParser(description="Download SIG tournament data for analysis (read-only).")
    ap.add_argument("--since", default="2026-10-01", help="start date (UTC) for trades and history")
    ap.add_argument("--rpm", type=float, default=85, help="SIG reads per minute (limit 100)")
    ap.add_argument("--max-pages", type=int, default=400, help="max trade pages (200 trades each) per exchange")
    ap.add_argument("--workers", type=int, default=4, help="parallel SIG requests (they share --rpm)")
    ap.add_argument("--ext-from", help="reuse the Kalshi/Polymarket history saved by an earlier run (folder name)")
    ap.add_argument("--trades-only", metavar="FOLDER", help="only (re)download trade tapes into this earlier run's folder")
    ap.add_argument("--trades-since", help="start date (UTC) for trade tapes (default: --since)")
    args = ap.parse_args()

    started = time.time()
    since = dt.datetime.fromisoformat(args.since).replace(tzinfo=dt.timezone.utc)
    since_iso, since_ts = since.strftime("%Y-%m-%dT%H:%M:%SZ"), int(since.timestamp())
    tsince = dt.datetime.fromisoformat(args.trades_since or args.since).replace(tzinfo=dt.timezone.utc)
    trades_since_iso = tsince.strftime("%Y-%m-%dT%H:%M:%SZ")
    if args.trades_only:
        out_dir = DATA_DIR / "research" / args.trades_only
        if not (out_dir / "candles_1h.json").exists():
            raise SystemExit("%s has no candles_1h.json" % out_dir)
    else:
        out_dir = DATA_DIR / "research" / dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out_dir / "trades").mkdir(parents=True, exist_ok=True)
    latest = DATA_DIR / "research" / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(out_dir.name)
    errors = []
    meta = json.loads((out_dir / "meta.json").read_text()) if (out_dir / "meta.json").exists() else {}
    meta.setdefault("startedAt", dt.datetime.now(dt.timezone.utc).isoformat())
    meta.update(since=since_iso, tradesSince=trades_since_iso)

    client, account, problem = connect(DEFAULT_BASE, args.rpm, interactive=False)
    if client is None:
        raise SystemExit(problem)
    t, _ = resolve_tournament(client, errors=errors)
    slug, tid = t["slug"], t["id"]
    q = urllib.parse.quote(slug, safe="")
    meta["tournament"] = {k: t.get(k) for k in ("id", "slug", "name", "startDate", "endDate", "memberCount", "marketCount")}

    # SIG answers slowly (1-3 s a request), so several workers share the per-minute budget
    pool = Pool(client.base, client.key, args.rpm, args.workers)
    done = {"n": 0}
    lock = threading.Lock()

    def tick(label, every, total_n):
        with lock:
            done["n"] += 1
            if done["n"] % every == 0 or done["n"] == total_n:
                say("    %s %d/%d (%d SIG reads)" % (label, done["n"], total_n, client.calls + pool.calls()))

    ext = None
    if args.trades_only:
        markets = json.loads((out_dir / "markets.json").read_text(encoding="utf-8"))
        candles = json.loads((out_dir / "candles_1h.json").read_text(encoding="utf-8"))
        exchanges = [(str(m["id"]), str(x["id"])) for m in markets for x in (m.get("exchanges") or [])]
        for old in (out_dir / "trades").glob("*.json"):
            old.unlink()
        say("trade tapes only, since %s, into %s" % (trades_since_iso, out_dir.name))
    else:
        mapping = latest_mapping()
        dump(out_dir / "mapping.json", mapping)
        prev = DATA_DIR / "research" / args.ext_from if args.ext_from else None
        if prev and (prev / "ext_kalshi_1h.json").exists() and (prev / "ext_poly_1h.json").exists():
            for name in ("ext_kalshi_1h.json", "ext_poly_1h.json"):
                shutil.copyfile(prev / name, out_dir / name)
            say("outside price history copied from %s" % prev.name)
        else:
            ext = threading.Thread(target=external_history, args=(mapping, since_ts, out_dir, errors), daemon=True)
            ext.start()

        say("markets ...")
        markets = client.paged("/tournaments/%s/markets" % q, {"limit": 100, "status": "any"})
        dump(out_dir / "markets.json", markets)
        exchanges = [(str(m["id"]), str(x["id"])) for m in markets for x in (m.get("exchanges") or [])]
        say("    %d markets, %d exchanges" % (len(markets), len(exchanges)))

        say("leaderboards ...")
        boards = {}
        for period in ("1d", "7d", "30d", "all"):
            for sort in ("pnl", "roi", "volume", "trades"):
                rows = []
                for offset in (0, 100):
                    r = try_get(client, errors, "leaderboard %s %s" % (period, sort), "/tournaments/%s/leaderboard" % q,
                                {"period": period, "sort": sort, "limit": 100, "offset": offset}) or {}
                    rows.extend(r.get("leaderboard") or [])
                    if offset == 0:
                        boards.setdefault("_totals", {})["%s/%s" % (period, sort)] = r.get("total")
                boards.setdefault(period, {})[sort] = rows
        dump(out_dir / "leaderboards.json", boards)

        say("relationships ...")
        try:
            rels = client.paged("/relationships", {"tournamentId": tid, "limit": 100})
        except Exception as e:  # noqa: BLE001
            errors.append({"step": "relationships", "error": str(e)[:200]})
            rels = []
        dump(out_dir / "relationships.json", rels)
        dump(out_dir / "constraints.json", try_get(client, errors, "constraints", "/relationships/constraints",
                                                   {"tournamentId": tid}) or {})

        say("order books ...")
        market_ids = sorted({m for m, _ in exchanges}, key=int)

        def one_book(mid):
            ob = try_get(pool.client(), errors, "orderbook %s" % mid, "/markets/%s/orderbook" % mid,
                         {"tournamentId": tid, "depth": 100})
            book = combined_book(ob)
            if book:
                book["_fetchedAt"] = dt.datetime.now(dt.timezone.utc).isoformat()
            tick("books", 50, len(market_ids))
            return mid, book

        done["n"] = 0
        with ThreadPoolExecutor(args.workers) as ex:
            books = {mid: b for mid, b in ex.map(one_book, market_ids) if b}
        dump(out_dir / "books.json", books)

        say("hourly candles ...")

        def one_candles(item):
            _, xid = item
            r = try_get(pool.client(), errors, "candles %s" % xid, "/exchanges/%s/price-history" % xid,
                        {"tournamentId": tid, "resolution": "1h", "from": since_iso, "limit": 1000}) or {}
            tick("candles", 50, len(exchanges))
            return xid, r.get("candles") or []

        done["n"] = 0
        with ThreadPoolExecutor(args.workers) as ex:
            candles = dict(ex.map(one_candles, exchanges))
        dump(out_dir / "candles_1h.json", candles)

    say("trades since %s ..." % trades_since_iso)
    # busiest exchanges first, so a partial run still covers most of the volume
    order = sorted(exchanges, key=lambda e: -sum(c.get("volume") or 0 for c in candles.get(e[1]) or []))
    counts = {}

    def one_tape(item):
        mid, xid = item
        rows, cursor = [], None
        for _ in range(args.max_pages):
            p = {"tournamentId": tid, "from": trades_since_iso, "limit": 200}
            if cursor:
                p["cursor"] = cursor
            r = try_get(pool.client(), errors, "trades %s" % xid, "/exchanges/%s/trades" % xid, p) or {}
            rows.extend(r.get("data") or [])
            pg = r.get("pagination") or {}
            cursor = pg.get("nextCursor")
            if not pg.get("hasMore") or not cursor:
                break
        else:
            errors.append({"step": "trades", "id": xid, "error": "stopped at --max-pages"})
        dump(out_dir / "trades" / ("%s.json" % xid), {"marketId": mid, "exchangeId": xid, "trades": rows})
        counts[xid] = len(rows)
        tick("trade tapes (%d trades so far)" % sum(counts.values()), 10, len(order))
        return xid

    done["n"] = 0
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one_tape, order))
    total = sum(counts.values())
    if ext:
        ext.join(timeout=600)

    meta.update(finishedAt=dt.datetime.now(dt.timezone.utc).isoformat(), minutes=round((time.time() - started) / 60, 1),
                sigReads=client.calls + pool.calls(), trades=total, markets=len(markets), exchanges=len(exchanges),
                errors=errors[:200], errorCount=len(errors))
    dump(out_dir / "meta.json", meta)
    say("done in %.1f min: %d trades, %d SIG reads, %d errors -> %s" % (
        meta["minutes"], total, meta["sigReads"], len(errors), out_dir))


if __name__ == "__main__":
    main()
