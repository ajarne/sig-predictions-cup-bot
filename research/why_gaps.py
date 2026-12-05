#!/usr/bin/env python3
"""
research/why_gaps.py - is the SIG vs Kalshi/Polymarket gap random, or does it have a shape?

1. Using the latest data/fair_values_*.csv: average (SIG mid - fair value) by fair-value bucket, and a straight-line
   fit SIG = a + b * FV (b < 1 means SIG prices are squeezed toward the middle: longshots too dear, favourites too cheap).
2. The resolution tree SIG stores for a few of the most-off markets (GET /markets/{id}/nodes), to compare their
   definitions with Kalshi's and Polymarket's.
Read-only; a handful of SIG reads.

Run:  python3 research/why_gaps.py [--markets 5]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sig_discover import DATA_DIR, DEFAULT_BASE, connect, resolve_tournament, try_get  # noqa: E402


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", type=int, default=5, help="how many of the most-off markets to show rules for")
    args = ap.parse_args()
    files = sorted(DATA_DIR.glob("fair_values_*.csv"))
    rows = list(csv.DictReader(open(files[-1], newline="", encoding="utf-8")))
    pts = []
    for r in rows:
        fv, b, a = num(r.get("fair_value")), num(r.get("sig_bid")), num(r.get("sig_ask"))
        if fv is None or b is None or a is None:
            continue
        pts.append((fv, (a + b) / 2, r))
    print("== %d markets from %s" % (len(pts), files[-1].name))
    print("   fair value bucket   markets   avg SIG mid - FV   avg |gap|   SIG nearer 0.5 than FV")
    for lo, hi in ((0, .05), (.05, .2), (.2, .4), (.4, .6), (.6, .8), (.8, .95), (.95, 1.01)):
        b = [(fv, m) for fv, m, _ in pts if lo <= fv < hi]
        if not b:
            continue
        toward = sum(1 for fv, m in b if abs(m - 0.5) < abs(fv - 0.5))
        print("   %.2f-%.2f %15d %+18.3f %11.3f %10d of %d" % (
            lo, min(hi, 1.0), len(b), sum(m - fv for fv, m in b) / len(b), sum(abs(m - fv) for fv, m in b) / len(b),
            toward, len(b)))
    n = len(pts)
    mx, my = sum(fv for fv, _, _ in pts) / n, sum(m for _, m, _ in pts) / n
    sxx = sum((fv - mx) ** 2 for fv, _, _ in pts)
    sxy = sum((fv - mx) * (m - my) for fv, m, _ in pts)
    slope = sxy / sxx
    print("   straight-line fit: SIG mid = %.3f + %.3f x FV  (slope below 1 = squeezed toward the middle)" % (my - slope * mx, slope))

    client, _, problem = connect(DEFAULT_BASE, 60, interactive=False)
    if client is None:
        raise SystemExit(problem)
    t, _ = resolve_tournament(client)
    worst = sorted(pts, key=lambda p: -abs(p[1] - p[0]))[:args.markets]
    for fv, m, r in worst:
        print("\n== %s  (SIG mid %.3f, FV %.3f, Kalshi %s, Polymarket question: %s)" % (
            r["title"], m, fv, r.get("kalshi_ticker"), (r.get("poly_question") or "")[:90]))
        tree = try_get(client, [], "nodes", "/markets/%s/nodes" % r["sig_market_id"], {"tournamentId": t["id"]})
        print("   " + json.dumps(tree, separators=(",", ":"))[:1500])


if __name__ == "__main__":
    main()
