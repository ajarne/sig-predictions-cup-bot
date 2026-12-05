#!/usr/bin/env python3
"""
sig_status.py - where we stand in the SIG tournament, and how much could be traded at the biggest gaps.
Read-only: no orders are sent. Uses about 5 + --top reads of the 100-per-minute budget.

Prints the tournament (dates, rules text, my balance, enrolment), my buying power and Smart Score, the top
of the leaderboard, and for the --top biggest gaps in the latest data/fair_values_*.csv the SIG order
book behind each gap: how many contracts are offered at a price better than fair value by more than
--margin, and the expected value of taking all of them (per contract: fair value - price paid).

Run:  python3 sig_status.py [--top 15] [--margin 0.02]
"""

import argparse
import csv
import json
import urllib.parse

from sig_discover import (DATA_DIR, DEFAULT_BASE, combined_book, connect, log, num, resolve_tournament,
                          try_get)


def latest_fair_values():
    files = sorted(DATA_DIR.glob("fair_values_*.csv"))
    if not files:
        raise SystemExit("No data/fair_values_*.csv yet: run python3 fair_value.py first.")
    with open(files[-1], newline="", encoding="utf-8") as f:
        return files[-1].name, list(csv.DictReader(f))


def takeable(levels, fv, side, margin):
    """Contracts we could take from one side of the book at better than fair value by more than margin."""
    qty = cost = edge = 0.0
    for lvl in levels or []:
        p, q = num(lvl.get("price")), num(lvl.get("quantity")) or 0.0
        if p is None:
            continue
        gain = (fv - p) if side == "buy" else (p - fv)
        if gain > margin:
            qty += q
            edge += gain * q
            cost += (p if side == "buy" else 1.0 - p) * q  # buying NO costs 1 - YES price
    return qty, cost, edge


def main():
    ap = argparse.ArgumentParser(description="Read-only status of the SIG tournament and the size behind the gaps.")
    ap.add_argument("--top", type=int, default=15, help="how many of the biggest gaps to check (one read each)")
    ap.add_argument("--margin", type=float, default=0.02, help="minimum edge per contract to count (default 0.02)")
    args = ap.parse_args()

    client, account, problem = connect(DEFAULT_BASE, rpm=60, interactive=False)
    if client is None:
        raise SystemExit(problem)
    errors = []
    t, _ = resolve_tournament(client, errors=errors)
    slug, tid = t["slug"], t["id"]
    q = urllib.parse.quote(slug, safe="")

    log("\n== Tournament")
    log("  %s: %s -> %s, status %s, %s members, %s markets" % (
        t.get("name"), t.get("startDate"), t.get("endDate"), t.get("status"), t.get("memberCount"), t.get("marketCount")))
    log("  balance %s %s (started with %s), enrolment pending: %s, joined: %s" % (
        t.get("myBalance"), t.get("currencyName") or "", t.get("initialBalance"), t.get("isPendingEnrolment"),
        t.get("joinedAt")))
    desc = (t.get("description") or "").strip()
    if desc:
        log("  rules/description: %s%s" % (desc[:1500].replace("\n", " "), " ..." if len(desc) > 1500 else ""))

    log("\n== Me")
    acct = try_get(client, errors, "account", "/account", {"tournamentId": tid}) or {}
    keep = {k: v for k, v in acct.items() if any(s in k.lower() for s in ("balance", "power", "advance", "cash", "enrol"))}
    log("  account: %s" % json.dumps(keep))
    ss = try_get(client, errors, "smart-score", "/tournaments/%s/me/smart-score" % q)
    log("  smart score: %s" % (json.dumps(ss) if ss else "none yet (no trades)"))

    log("\n== Leaderboard (all time, by P&L)")
    lb = try_get(client, errors, "leaderboard", "/tournaments/%s/leaderboard" % q, {"period": "all", "limit": 10}) or {}
    for e in lb.get("leaderboard") or []:
        log("  #%-4s %-24s P&L %10s  ROI %7s%%  trades %5s  volume %s" % (
            e.get("rank"), (e.get("username") or "")[:24], e.get("pnl"), e.get("roi"), e.get("tradesCount"), e.get("volume")))
    log("  ranked members: %s, my rank: %s" % (lb.get("total"), lb.get("myRank")))

    name, rows = latest_fair_values()
    gaps = []
    for r in rows:
        fv = num(r.get("fair_value"))
        if fv is None:
            continue
        for side, col in (("buy", "buy_yes_edge"), ("sell", "sell_yes_edge")):
            e = num(r.get(col))
            if e is not None and e > args.margin:
                gaps.append((e, side, fv, r))
    gaps.sort(key=lambda g: g[0], reverse=True)
    log("\n== Size behind the %d biggest gaps (from %s, edge > %.2f per contract)" % (min(args.top, len(gaps)), name, args.margin))
    log("  %-9s %6s %6s %9s %9s %9s  %s" % ("side", "SIG", "FV", "contracts", "cost", "exp.value", "market"))
    tot_qty = tot_cost = tot_edge = 0.0
    for e, side, fv, r in gaps[:args.top]:
        ob = try_get(client, errors, "orderbook", "/markets/%s/orderbook" % r["sig_market_id"], {"tournamentId": tid, "depth": 50})
        book = combined_book(ob) or {}
        bx = next((x for x in book.get("exchanges") or [] if str(x.get("exchangeId")) == str(r["sig_exchange_id"])), None)
        if not bx:
            log("  %-9s (no book) %s" % (side, r["title"][:60]))
            continue
        levels = bx.get("asks") if side == "buy" else bx.get("bids")
        qty, cost, edge = takeable(levels, fv, side, args.margin)
        best = num(bx.get("bestAsk") if side == "buy" else bx.get("bestBid"))
        tot_qty, tot_cost, tot_edge = tot_qty + qty, tot_cost + cost, tot_edge + edge
        log("  %-9s %6s %6.3f %9.0f %9.1f %9.1f  %s" % (
            "BUY YES" if side == "buy" else "SELL YES", "-" if best is None else "%.3f" % best, fv, qty, cost, edge,
            r["title"][:70]))
    log("  %-9s %6s %6s %9.0f %9.1f %9.1f  (all of the above; cost = cash tied up)" % ("TOTAL", "", "", tot_qty, tot_cost, tot_edge))
    if errors:
        log("\n  skipped: %s" % "; ".join("%s %s %s" % (x["step"], x["status"], x.get("code") or "") for x in errors))
    log("\nNo orders were sent.")


if __name__ == "__main__":
    main()
