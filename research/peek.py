#!/usr/bin/env python3
"""research/peek.py - show the shape of what collect.py has saved so far (keys and one sample per file)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
base = ROOT / "data" / "research" / (sys.argv[1] if len(sys.argv) > 1 else "latest")


def short(x, n=700):
    s = json.dumps(x, separators=(",", ":"))
    return s if len(s) <= n else s[:n] + " ..."


def sample(obj):
    if isinstance(obj, dict):
        keys = list(obj.keys())
        first = next((v for k, v in obj.items() if not str(k).startswith("_") and v), None)
        return "dict with %d keys, e.g. %s\n    sample value: %s" % (len(keys), keys[:5], short(first))
    if isinstance(obj, list):
        return "list of %d, first: %s" % (len(obj), short(obj[0]) if obj else "-")
    return short(obj)


print("folder:", base.resolve())
for f in sorted(base.glob("*.json")):
    try:
        obj = json.loads(f.read_text(encoding="utf-8"))
    except ValueError as e:
        print("\n%s: unreadable (%s)" % (f.name, e))
        continue
    print("\n%s (%d KB): %s" % (f.name, f.stat().st_size // 1024, sample(obj)))
tdir = base / "trades"
files = sorted(tdir.glob("*.json")) if tdir.exists() else []
n = 0
for f in files:
    n += len(json.loads(f.read_text(encoding="utf-8")).get("trades") or [])
print("\ntrades: %d files, %d trades" % (len(files), n))
if files:
    t = json.loads(files[0].read_text(encoding="utf-8"))
    print("  %s: %s" % (files[0].name, short((t.get("trades") or [])[:3])))
