#!/usr/bin/env python3
"""
fair_value.py - match every SIG Predictions Cup market to Kalshi and Polymarket and work out a fair
value from their order books, giving more weight to the book that shows more size near its mid.

Read-only: no orders are sent anywhere. Takes about a minute.

Run:   python3 fair_value.py
       python3 fair_value.py --no-sig      fair values for every race Kalshi/Polymarket list (no SIG key needed)
Tune:  --band 0.05        depth is counted within this distance of each book's mid (both sides)
       --max-spread 0.10  ignore a venue whose bid/ask spread is wider than this
       --weight depth     how to weight venues: depth (default), volume (contracts traded) or equal

Saved in ./data:
  fair_values_<time>.csv   one row per SIG market: both venues' quotes and depth, fair value, SIG bid/ask, gap
  mapping.json             SIG market/exchange -> Kalshi ticker / Polymarket token (the bot will reuse this)
  mapping_review.csv       the matches as a readable table
  venues_<time>.json       everything found on Kalshi and Polymarket, including events that couldn't be read
Manual fixes go in mapping_overrides.json next to this script:
  {"<SIG market id>": {"kalshi": "TICKER" or null, "polymarket": "<token id>" or null}}
"""

import argparse
import csv
import datetime as dt
import json
import sys
import time
import urllib.parse
from pathlib import Path

from matching import match_markets, race_label, races_from_venues
from sig_discover import ApiError, CONFIG_FILE, DATA_DIR, DEFAULT_BASE, connect, resolve_tournament, write_json
from venues import Kalshi, Polymarket, VenueError

HERE = Path(__file__).resolve().parent
OVERRIDES_FILE = HERE / "mapping_overrides.json"


def log(msg=""):
    print(msg, flush=True)


def utc_stamp():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def r4(x):
    return None if x is None else round(x, 4)


# --------------------------------------------------------------------------- fair value maths

def venue_quote(book, band, max_spread):
    """Best bid/ask, mid, spread and depth near the mid for one YES book. 'ok' says whether to use it.
    A book with only cheap asks (nobody bids on a long shot) counts its bid as 0; one with only
    rich bids counts its ask as 1, as long as the resulting spread is within max_spread."""
    bids, asks = (book or {}).get("bids") or [], (book or {}).get("asks") or []
    if not bids and not asks:
        return {"ok": False, "why": "empty book"}
    note = ""
    if bids and asks:
        bb, ba = max(p for p, _ in bids), min(p for p, _ in asks)
    elif asks:
        bb, ba = 0.0, min(p for p, _ in asks)
        note = "no bids, bid taken as 0"
    else:
        bb, ba = max(p for p, _ in bids), 1.0
        note = "no asks, ask taken as 1"
    if ba <= bb:
        return {"ok": False, "why": "crossed book", "bid": bb, "ask": ba}
    mid, spread = (bb + ba) / 2.0, ba - bb
    depth_bid = sum(q for p, q in bids if p >= mid - band - 1e-9)
    depth_ask = sum(q for p, q in asks if p <= mid + band + 1e-9)
    q = {"ok": True, "why": "", "note": note, "bid": bb, "ask": ba, "mid": mid, "spread": spread,
         "depth_bid": depth_bid, "depth_ask": depth_ask, "depth": depth_bid + depth_ask}
    if spread > max_spread + 1e-9:
        q.update(ok=False, why=(note + "; " if note else "") + "spread %.3f wider than %.2f" % (spread, max_spread))
    return q


def combine(quotes, mode):
    """quotes: {venue: (quote, traded_volume)}. Weighted mean of usable mids -> (fv, {venue: weight share})."""
    usable = {v: (q, vol) for v, (q, vol) in quotes.items() if q and q.get("ok")}
    if not usable:
        return None, {}
    if mode == "volume":
        w = {v: float(vol or 0.0) for v, (q, vol) in usable.items()}
    elif mode == "equal":
        w = {v: 1.0 for v in usable}
    else:
        w = {v: q["depth"] for v, (q, vol) in usable.items()}
    total = sum(w.values())
    if total <= 0:
        w, total = {v: 1.0 for v in usable}, float(len(usable))
    fv = sum(w[v] * usable[v][0]["mid"] for v in usable) / total
    return fv, {v: w[v] / total for v in usable}


# --------------------------------------------------------------------------- SIG side

def sig_markets_from_api(args):
    client, account, problem = connect(args.sig_base, args.rpm)
    if client is None:
        log("    SIG: %s" % problem)
        return [], {}, None
    tinfo, _ = resolve_tournament(client, args.slug)
    slug, tid = tinfo["slug"], tinfo["id"]
    markets = client.paged("/tournaments/%s/markets" % urllib.parse.quote(slug, safe=""),
                           {"limit": 100, "status": "open"})
    rows, ids = [], []
    for m in markets:
        exs = m.get("exchanges") or []
        for x in exs:
            title = m.get("title") or ""
            if len(exs) > 1 and x.get("option"):
                title = "%s [%s]" % (title, x["option"])
            rows.append({"id": str(m.get("id")), "exchange_id": str(x.get("id")), "title": title})
            ids.append(str(x.get("id")))
    quotes = {}
    for i in range(0, len(ids), 100):
        r = client.get("/exchanges/prices", {"ids": ",".join(ids[i:i + 100]), "tournamentId": tid}) or {}
        for q in r.get("data") or []:
            quotes[str(q.get("exchangeId"))] = {"bid": q.get("bestBid"), "ask": q.get("bestAsk"),
                                                "last": q.get("latestPrice")}
    log("    %d open SIG markets, prices for %d" % (len(rows), len(quotes)))
    return rows, quotes, tinfo


def sig_markets_from_snapshot():
    snaps = sorted(DATA_DIR.glob("snapshot_*.json"))
    if not snaps:
        return [], {}
    snap = json.loads(snaps[-1].read_text(encoding="utf-8"))
    rows = []
    for m in snap.get("markets") or []:
        if m.get("status") != "open":
            continue
        for x in m.get("exchanges") or []:
            rows.append({"id": str(m.get("id")), "exchange_id": str(x.get("id")), "title": m.get("title")})
    quotes = {str(k): {"bid": v.get("bestBid"), "ask": v.get("bestAsk"), "last": v.get("latestPrice")}
              for k, v in (snap.get("prices") or {}).items()}
    log("    using %d markets from %s (prices from %s)" % (len(rows), snaps[-1].name, snap["meta"].get("takenAt")))
    return rows, quotes


# --------------------------------------------------------------------------- main

def main():
    saved_base = DEFAULT_BASE
    if CONFIG_FILE.exists():
        try:
            saved_base = json.loads(CONFIG_FILE.read_text()).get("base") or DEFAULT_BASE
        except ValueError:
            pass
    ap = argparse.ArgumentParser(description="Fair values for SIG markets from Kalshi and Polymarket order books.")
    ap.add_argument("--no-sig", action="store_true", help="skip SIG; fair values for every race on Kalshi/Polymarket")
    ap.add_argument("--slug", help="SIG tournament slug (found automatically)")
    ap.add_argument("--sig-base", default=saved_base, help="SIG API base URL")
    ap.add_argument("--rpm", type=float, default=85, help="SIG requests per minute (limit 100)")
    ap.add_argument("--band", type=float, default=0.05, help="depth window around each mid (default 0.05)")
    ap.add_argument("--max-spread", type=float, default=0.10, help="skip a venue with a wider spread (default 0.10)")
    ap.add_argument("--weight", choices=["depth", "volume", "equal"], default="depth")
    ap.add_argument("--depth", type=int, default=100, help="Kalshi order book levels to fetch (max 100)")
    ap.add_argument("--poly-tag", action="append", default=None, help="Polymarket tag to scan (default: midterms)")
    ap.add_argument("--kalshi-base", default=None, help="Kalshi API base URL")
    args = ap.parse_args()
    poly_tags = args.poly_tag or ["midterms"]

    started = time.monotonic()
    stamp = utc_stamp()
    DATA_DIR.mkdir(exist_ok=True)

    # 1. SIG ----------------------------------------------------------------------------
    sig_rows, sig_quotes, tinfo = [], {}, None
    if not args.no_sig:
        log("1/5 SIG markets ...")
        try:
            sig_rows, sig_quotes, tinfo = sig_markets_from_api(args)
        except (ApiError, ValueError) as e:
            log("    SIG API problem: %s" % e)
        if not sig_rows:
            sig_rows, sig_quotes = sig_markets_from_snapshot()
    if not sig_rows:
        log("1/5 No SIG market list, so computing fair values for every race Kalshi/Polymarket list.")

    # 2-3. venues -----------------------------------------------------------------------
    venue_markets, skipped, venue_errors = [], [], []
    log("2/5 Kalshi races ...")
    kalshi = Kalshi(base=args.kalshi_base, log=log)
    try:
        k, s = kalshi.discover()
        venue_markets += k
        skipped += s
        log("    %d party/candidate markets in %d races" % (len(k), len({(m["office"], m["state"], m["district"]) for m in k})))
    except VenueError as e:
        venue_errors.append(str(e))
        log("    Kalshi unavailable: %s" % e)
        if e.status == 0:
            log("    (Spanish internet providers were ordered to block Kalshi in May 2026; its data server may now be blocked too)")
    log("3/5 Polymarket races ...")
    poly = Polymarket(log=log)
    try:
        p, s = poly.discover(tags=poly_tags)
        venue_markets += p
        skipped += s
        log("    %d party/candidate markets in %d races" % (len(p), len({(m["office"], m["state"], m["district"]) for m in p})))
    except VenueError as e:
        venue_errors.append(str(e))
        log("    Polymarket unavailable: %s" % e.message[:100])
        if e.status == 0:
            log("    (Spanish internet providers block Polymarket since May 2026, so from Spain fair values use Kalshi only)")
    venues_path = DATA_DIR / ("venues_%s.json" % stamp)
    venues_dump = {"takenAt": stamp, "markets": venue_markets, "unparsed_events": skipped, "errors": venue_errors}
    write_json(venues_path, venues_dump)
    if not venue_markets:
        log("\nERROR: no data from Kalshi or Polymarket. Check your internet connection and try again.")
        sys.exit(1)

    # 4. match ----------------------------------------------------------------------------
    log("4/5 Matching ...")
    overrides = {}
    if OVERRIDES_FILE.exists():
        overrides = json.loads(OVERRIDES_FILE.read_text(encoding="utf-8"))
        log("    applying %d manual overrides from %s" % (len(overrides), OVERRIDES_FILE.name))
    venue_only = not sig_rows
    rows = match_markets(sig_rows or races_from_venues(venue_markets), venue_markets, overrides)

    def brief(vm, venue):
        if not vm:
            return None
        keep = ("id", "event", "title", "label", "party", "kind", "condition_id", "market_id")
        return {k: vm.get(k) for k in keep if vm.get(k) is not None}

    mapping = {"generatedAt": stamp, "tournamentId": (tinfo or {}).get("id"), "venueOnly": venue_only,
               "markets": [{"sigMarketId": r["sig_market_id"], "sigExchangeId": r["sig_exchange_id"],
                            "title": r["title"], "office": r["office"], "state": r["state"],
                            "district": r["district"], "party": r["party"],
                            "kalshi": brief(r["kalshi"], "kalshi"), "polymarket": brief(r["polymarket"], "polymarket"),
                            "notes": r["notes"]} for r in rows]}
    if not venue_only:
        write_json(DATA_DIR / "mapping.json", mapping)
    with open(DATA_DIR / ("mapping_review.csv" if not venue_only else "mapping_review_venues.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sig_market_id", "title", "race", "party", "kalshi_ticker", "kalshi_title", "kalshi_label",
                    "polymarket_event", "polymarket_question", "polymarket_label", "notes"])
        for r in rows:
            kk, pp = r["kalshi"] or {}, r["polymarket"] or {}
            w.writerow([r["sig_market_id"], r["title"],
                        race_label(r["office"], r["state"], r["district"]) if r["office"] else "", r["party"],
                        kk.get("id"), kk.get("title"), kk.get("label"), pp.get("event"), pp.get("title"),
                        pp.get("label"), " | ".join(r["notes"])])
    n_k = sum(1 for r in rows if r["kalshi"])
    n_p = sum(1 for r in rows if r["polymarket"])
    n_both = sum(1 for r in rows if r["kalshi"] and r["polymarket"])
    n_none = sum(1 for r in rows if not r["kalshi"] and not r["polymarket"])
    log("    %d %s: Kalshi %d, Polymarket %d, both %d, neither %d" % (
        len(rows), "races" if venue_only else "SIG markets", n_k, n_p, n_both, n_none))

    # 5. books and fair values ------------------------------------------------------------------
    k_ids = sorted({r["kalshi"]["id"] for r in rows if r["kalshi"]})
    p_ids = sorted({r["polymarket"]["id"] for r in rows if r["polymarket"]})
    log("5/5 Order books: %d Kalshi, %d Polymarket (about %.0f s) ..." % (len(k_ids), len(p_ids),
                                                                        len(k_ids) * kalshi.http.interval + 3))
    k_books, p_books = {}, {}
    for i, t in enumerate(k_ids, 1):
        try:
            k_books[t] = kalshi.orderbook(t, depth=max(1, min(100, args.depth)))
        except VenueError as e:
            k_books[t] = None
            venue_errors.append(str(e))
        if i % 50 == 0:
            log("    Kalshi books %d/%d" % (i, len(k_ids)))
    if p_ids:
        try:
            p_books = poly.books(p_ids)
        except VenueError as e:
            venue_errors.append(str(e))

    out = []
    for r in rows:
        kv, pv = r["kalshi"], r["polymarket"]
        kq = venue_quote(k_books.get(kv["id"]), args.band, args.max_spread) if kv else None
        pq = venue_quote(p_books.get(pv["id"]), args.band, args.max_spread) if pv else None
        fv, shares = combine({"kalshi": (kq, kv and kv.get("volume")), "polymarket": (pq, pv and pv.get("volume"))},
                             args.weight)
        notes = list(r["notes"])
        for name, q in (("Kalshi", kq), ("Polymarket", pq)):
            if q is not None and not q["ok"]:
                notes.append("%s not used: %s" % (name, q["why"]))
            elif q is not None and q.get("note"):
                notes.append("%s: %s" % (name, q["note"]))
        if kq and pq and kq.get("ok") and pq.get("ok") and abs(kq["mid"] - pq["mid"]) > 0.05:
            notes.append("venues disagree by %.0f cents" % (100 * abs(kq["mid"] - pq["mid"])))
        sq = sig_quotes.get(r["sig_exchange_id"]) or {}
        sbid, sask = sq.get("bid"), sq.get("ask")
        out.append({
            "sig_market_id": r["sig_market_id"], "sig_exchange_id": r["sig_exchange_id"], "title": r["title"],
            "race": race_label(r["office"], r["state"], r["district"]) if r["office"] else "", "party": r["party"],
            "kalshi_ticker": kv and kv["id"], "k_bid": r4((kq or {}).get("bid")), "k_ask": r4((kq or {}).get("ask")),
            "k_mid": r4((kq or {}).get("mid")), "k_spread": r4((kq or {}).get("spread")),
            "k_depth": r4((kq or {}).get("depth")), "k_volume": kv and kv.get("volume"),
            "poly_question": pv and pv.get("title"), "poly_token": pv and pv["id"],
            "p_bid": r4((pq or {}).get("bid")), "p_ask": r4((pq or {}).get("ask")),
            "p_mid": r4((pq or {}).get("mid")), "p_spread": r4((pq or {}).get("spread")),
            "p_depth": r4((pq or {}).get("depth")), "p_volume": pv and pv.get("volume"),
            "fair_value": r4(fv), "kalshi_weight": r4(shares.get("kalshi")), "poly_weight": r4(shares.get("polymarket")),
            "sig_bid": sbid, "sig_ask": sask, "sig_last": sq.get("last"),
            "buy_yes_edge": r4(fv - sask) if (fv is not None and sask is not None) else None,
            "sell_yes_edge": r4(sbid - fv) if (fv is not None and sbid is not None) else None,
            "notes": " | ".join(notes),
            "_key": (r["office"], r["state"], r["district"]),
        })

    # sanity check per race: the parties' fair values should add up to about 1
    races = {}
    for o in out:
        if o["fair_value"] is not None and o["party"] in ("D", "R", "I") and o["_key"][0]:
            races.setdefault(o["_key"], {})[o["party"]] = o["fair_value"]
    for o in out:
        pr = races.get(o["_key"]) or {}
        total = sum(pr.values())
        if "D" in pr and "R" in pr and (total > 1.03 or ("I" not in pr and total < 0.9)):
            o["notes"] = (o["notes"] + " | " if o["notes"] else "") + "%s fair values add to %.2f" % (
                "+".join(sorted(pr)), total)

    csv_path = DATA_DIR / ("fair_values_%s.csv" % stamp)
    cols = [c for c in out[0].keys() if not c.startswith("_")] if out else []
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)

    # summary -----------------------------------------------------------------------------------
    have = [o for o in out if o["fair_value"] is not None]
    both = sum(1 for o in have if o["kalshi_weight"] and o["poly_weight"])
    k_only = sum(1 for o in have if o["kalshi_weight"] and not o["poly_weight"])
    p_only = sum(1 for o in have if o["poly_weight"] and not o["kalshi_weight"])
    log("\n" + "=" * 78)
    log("Fair value for %d of %d (both venues %d, Kalshi only %d, Polymarket only %d); weighting: %s%s" % (
        len(have), len(out), both, k_only, p_only, args.weight,
        " within +/-%.2f of each mid" % args.band if args.weight == "depth" else ""))
    gaps = []
    for o in have:
        for side, edge, px in (("BUY YES ", o["buy_yes_edge"], o["sig_ask"]), ("SELL YES", o["sell_yes_edge"], o["sig_bid"])):
            if edge is not None and edge > 0:
                gaps.append((edge, side, px, o))
    gaps.sort(key=lambda g: g[0], reverse=True)
    if gaps:
        log("\nBiggest gaps between SIG and fair value (per share; SELL YES = buy NO):")
        for edge, side, px, o in gaps[:15]:
            log("  %+.3f %s SIG %.3f  FV %.3f  (K %s / P %s)  %s" % (
                edge, side, px, o["fair_value"], "-" if o["k_mid"] is None else "%.3f" % o["k_mid"],
                "-" if o["p_mid"] is None else "%.3f" % o["p_mid"], (o["title"] or "")[:60]))
    elif not venue_only:
        log("No SIG quote is outside fair value right now (or SIG prices weren't available).")
    unmatched = [o for o in out if not o["kalshi_ticker"] and not o["poly_token"]]
    if unmatched and not venue_only:
        log("\nNot found on Kalshi or Polymarket (%d):" % len(unmatched))
        for o in unmatched[:20]:
            log("  - %s" % o["title"])
    log("\nSaved %s, %s and %s in %s/" % (csv_path.name, "mapping.json" if not venue_only else "mapping_review_venues.csv",
                                           "mapping_review.csv" if not venue_only else "venues_%s.json" % stamp,
                                           DATA_DIR.name))
    if venue_errors:
        write_json(venues_path, venues_dump)  # now includes the order-book errors too
        log("%d venue requests failed; details in %s" % (len(venue_errors), venues_path.name))
    log("Done in %.0f s. No orders were sent." % (time.monotonic() - started))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        sys.exit(130)
