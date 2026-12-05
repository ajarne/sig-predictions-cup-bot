#!/usr/bin/env python3
"""
research/kelly_inputs.py - compact per-race inputs for the position-sizing simulations.

For every race with SIG markets: each party's outside fair value and SIG's best bid / ask with the quantity at
that price (YES-normalised), from data/research/<folder>/books.json and mapping.json. Writes
data/research/<folder>/kelly_inputs.json and prints its size. No API calls.

Run:  python3 research/kelly_inputs.py [folder]
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from matching import find_state  # noqa: E402

base = ROOT / "data" / "research" / (sys.argv[1] if len(sys.argv) > 1 else "latest")
books = json.loads((base / "books.json").read_text())
mapping = json.loads((base / "mapping.json").read_text())


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


top = {}
for b in books.values():
    for x in b.get("exchanges") or []:
        bids = sorted(((num(l["price"]), num(l["quantity"])) for l in x.get("bids") or []), reverse=True)
        asks = sorted((num(l["price"]), num(l["quantity"])) for l in x.get("asks") or [])
        top[str(x.get("exchangeId"))] = {
            "bid": bids[0][0] if bids else None, "bq": sum(q for p, q in bids if bids and p == bids[0][0]),
            "ask": asks[0][0] if asks else None, "aq": sum(q for p, q in asks if asks and p == asks[0][0])}

races = {}
for xid, m in mapping.items():
    race = m.get("race") or ""
    if not race or num(m.get("fair_value")) is None or xid not in top:
        continue
    r = races.setdefault(race, {"race": race, "parties": {}})
    dm = re.match(r"^([A-Z]{2})-(\d+|AL) House", race)
    r["state"] = dm.group(1) if dm else (find_state(race) or "US")
    r["office"] = "control" if race.startswith("U.S.") else ("house" if dm else ("gov" if "Governor" in race else "senate"))
    t = top[xid]
    r["parties"][m.get("party") or "O"] = {"fv": round(num(m["fair_value"]), 4), "bid": t["bid"], "bq": t["bq"],
                                           "ask": t["ask"], "aq": t["aq"]}
out = sorted(races.values(), key=lambda r: r["race"])
(base / "kelly_inputs.json").write_text(json.dumps(out, separators=(",", ":")))
print("%d races, %d bytes -> %s" % (len(out), (base / "kelly_inputs.json").stat().st_size, base / "kelly_inputs.json"))
