#!/usr/bin/env python3
"""
monitor.py - one-screen health report for the running trader (read-only, no API calls).

Run:  python3 monitor.py [minutes]      what happened in the last N minutes (default 30)

Shows: service state and restarts, the process (CPU, memory, uptime), a STOP file if any, counts of cycles,
failures, orders, news events and venue problems in the window, the last cycle lines, every notable line in the
window (stops, failures, orders, results, news, swaps, lending), and the key parts of data/trader/status.txt.
"""

import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
T = ROOT / "data" / "trader"
STAMP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)Z\]")


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def main():
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(minutes=minutes)
    print("now %s UTC, window %.0f min" % (now.strftime("%Y-%m-%d %H:%M:%S"), minutes))
    print("service: %s, since %s, restarts %s" % (
        sh("systemctl is-active sigbot-trader"), sh("systemctl show sigbot-trader -p ActiveEnterTimestamp --value"),
        sh("systemctl show sigbot-trader -p NRestarts --value")))
    proc = sh("ps -C python3 -o pid=,%cpu=,rss=,etime=,args= | grep trader.py | grep -v grep")
    print("process: %s" % (proc or "NONE"))
    print("load: %s | memory: %s" % (sh("cut -d' ' -f1-3 /proc/loadavg"),
                                     sh("free -m | awk '/Mem:/{print $3\" MB used of \"$2}'")))
    if (T / "STOP").exists():
        print("STOP FILE: %s" % (T / "STOP").read_text().strip())
    log = T / "service.log"
    lines = log.read_text(errors="replace").splitlines() if log.exists() else []
    start = len(lines)
    for i, l in enumerate(lines):
        m = STAMP.match(l)
        if m and datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc) >= cutoff:
            start = i
            break
    win = lines[start:]
    cycles = [l for l in win if STAMP.match(l) and "| " in l and "prices:" in l]
    notable = [l for l in win if any(k in l for k in ("!!", "cycle failed", "cycle skipped", "NEWS", "result:",
                                                       "Traceback", "cancelled", "STOP", "rate limited", "feed:",
                                                       "Kalshi poll failed", "venue problems", "sizing solver failed",
                                                       "LIVE mode", "news check", "trying again", "news trade went",
                                                       "SIG DIP", "SWAP", "from a swap", "LENDING", "lending check",
                                                       "WARNING", "sending it again", "giving up on it", "Error",
                                                       "error"))]
    orders = [l for l in win if l.startswith("    ") and (" Buy " in l or " Sell " in l) and "qty" in l]
    print("in window: %d cycles, %d failed, %d skipped (SIG busy), %d order lines, %d news lines, %d stop lines, "
          "%d venue-problem lines, %d SIG-busy retries, %d news retries" % (
              len(cycles), sum("cycle failed" in l for l in win), sum("cycle skipped" in l for l in win), len(orders),
              sum(("NEWS" in l or "SIG DIP" in l) for l in win), sum("!!" in l for l in win), sum("venue problems" in l for l in win),
              sum("server busy" in l for l in win), sum("trying again" in l for l in win)))
    pid = (proc.split() or [""])[0]
    threads = sh("grep '^Threads:' /proc/%s/status 2>/dev/null | cut -f2" % pid) if pid.isdigit() else ""
    print("trader threads: %s (main + news + 2 feeds + helpers)" % (threads or "-"))
    print("\nlast cycles:")
    for l in cycles[-3:]:
        print("  " + l[:330])
    if notable:
        print("\nnotable lines (last 25):")
        for l in notable[-25:]:
            print("  " + l[:330])
    if orders:
        print("\norders in window (last 30):")
        for l in orders[-30:]:
            print("  " + l.strip()[:200])
    st = T / "status.txt"
    if st.exists():
        s = st.read_text(errors="replace").splitlines()
        print("\nstatus.txt:")
        for l in s[:5]:
            print("  " + l[:300])
        held = 0
        in_hold = False
        for l in s:
            if l.startswith("HOLDINGS"):
                in_hold = True
                continue
            if in_hold:
                if not l.strip():
                    break
                held += 1
        print("  holdings: %d positions" % held)
        for i, l in enumerate(s):
            if l.startswith("FEEDS") or l.startswith("TARGET"):
                print("  " + l[:300])
            if l.startswith("NEWS"):
                for x in s[i:i + 8]:
                    print("  " + x[:300])
                break


if __name__ == "__main__":
    main()
