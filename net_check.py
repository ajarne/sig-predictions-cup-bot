#!/usr/bin/env python3
"""
net_check.py - which data routes work from this computer, and how fast. Read-only, ~20 seconds.

Tests Polymarket's official addresses (market list, order books, trades, live WebSocket feed),
a third-party relay (SimpleFunctions), Kalshi, SIG and a public Polygon node, and prints:
connect time (TCP+TLS), request round trip (median of 3), and for WebSockets the time from
subscribing to the first order-book message. Saves data/net_check_<time>.json.

Run:  python3 net_check.py
"""

import base64
import datetime as dt
import http.client
import json
import os
import socket
import ssl
import statistics
import struct
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# an active Polymarket outcome (Democrats control the Senate after 2026) used to ask for a real order book
TOKEN = "113287701564209339913693347405685749986285999146352375265161592243948562084773"

HTTP_TARGETS = [
    ("Polymarket market list", "gamma-api.polymarket.com", "GET", "/events?limit=1&closed=false", None),
    ("Polymarket order books", "clob.polymarket.com", "GET", "/book?token_id=" + TOKEN, None),
    ("Polymarket trades", "data-api.polymarket.com", "GET", "/trades?limit=1", None),
    ("Polymarket website", "polymarket.com", "GET", "/", None),
    ("SimpleFunctions relay", "data.simplefunctions.dev", "GET", "/v1/", None),
    ("Kalshi", "api.elections.kalshi.com", "GET", "/trade-api/v2/markets/CONTROLS-2026-D", None),
    ("SIG", "sig.thesuper.market", "GET", "/api/v1/account", None),
    ("Polygon node (on-chain)", "polygon-rpc.com", "POST", "/",
     {"jsonrpc": "2.0", "method": "eth_blockNumber", "params": [], "id": 1}),
]
WS_TARGETS = [
    ("Polymarket live feed", "ws-subscriptions-clob.polymarket.com", "/ws/market",
     {"assets_ids": [TOKEN], "type": "market"}),
    ("SimpleFunctions live feed", "app.simplefunctions.dev", "/ws", None),
]


def ctx():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def describe(e):
    if isinstance(e, ConnectionResetError):
        return "BLOCKED (connection reset)"
    if isinstance(e, socket.gaierror):
        return "BLOCKED? (name lookup failed)"
    if isinstance(e, (socket.timeout, TimeoutError)):
        return "BLOCKED? (timed out)"
    if isinstance(e, ssl.SSLError):
        return "BLOCKED? (TLS error: %s)" % (e.reason or e)
    if isinstance(e, ConnectionRefusedError):
        return "BLOCKED? (refused)"
    return "error: %s" % (str(e)[:60] or type(e).__name__)


def ms(a, b):
    return round((b - a) * 1000, 1)


def sig_key():
    """The SIG API key (environment or .env), so the SIG probe is a normal signed-in request."""
    key = os.environ.get("SIG_API_KEY", "").strip()
    if not key:
        try:
            for line in (HERE / ".env").read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("SIG_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
        except OSError:
            pass
    return key


def probe_http(name, host, method, path, body):
    out = {"route": name, "host": host}
    try:
        t0 = time.perf_counter()
        ips = sorted({ai[4][0] for ai in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)})
        t1 = time.perf_counter()
        out.update(ips=ips[:3], dns_ms=ms(t0, t1))
        conn = http.client.HTTPSConnection(host, timeout=8, context=ctx())
        conn.connect()
        t2 = time.perf_counter()
        out["connect_ms"] = ms(t1, t2)
        rtts, status = [], None
        data = None if body is None else json.dumps(body).encode()
        headers = {"User-Agent": "sig-bot-netcheck/1.0", "Accept": "application/json"}
        if data:
            headers["Content-Type"] = "application/json"
        if host == "sig.thesuper.market" and sig_key():
            # without a key SIG answers 401, and repeated 401s get slowed down a lot (30 s seen)
            headers["Authorization"] = "Bearer " + sig_key()
        for _ in range(3):
            t = time.perf_counter()
            conn.request(method, path, body=data, headers=headers)
            resp = conn.getresponse()
            resp.read()
            rtts.append(ms(t, time.perf_counter()))
            status = resp.status
            if resp.getheader("Connection", "").lower() == "close":
                conn.close()
                conn = http.client.HTTPSConnection(host, timeout=8, context=ctx())
        conn.close()
        out.update(ok=True, status=status, request_ms=statistics.median(rtts),
                   result="OK (HTTP %s)" % status)
    except Exception as e:  # noqa: BLE001 - report every failure the same way
        out.update(ok=False, result=describe(e))
    return out


def _ws_frame(text):
    payload = text.encode()
    mask = os.urandom(4)
    head = bytes([0x81])
    n = len(payload)
    if n < 126:
        head += bytes([0x80 | n])
    elif n < 65536:
        head += bytes([0x80 | 126]) + struct.pack("!H", n)
    else:
        head += bytes([0x80 | 127]) + struct.pack("!Q", n)
    return head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))


def _read_exact(s, n):
    buf = b""
    while len(buf) < n:
        chunk = s.recv(n - len(buf))
        if not chunk:
            raise ConnectionResetError("closed")
        buf += chunk
    return buf


def _read_frame(s):
    b1, b2 = _read_exact(s, 2)
    n = b2 & 0x7F
    if n == 126:
        n = struct.unpack("!H", _read_exact(s, 2))[0]
    elif n == 127:
        n = struct.unpack("!Q", _read_exact(s, 8))[0]
    if b2 & 0x80:
        _read_exact(s, 4)
    return b1 & 0x0F, _read_exact(s, n)


def probe_ws(name, host, path, subscribe):
    out = {"route": name, "host": host}
    try:
        t0 = time.perf_counter()
        ips = sorted({ai[4][0] for ai in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)})
        sock = socket.create_connection((host, 443), timeout=8)
        s = ctx().wrap_socket(sock, server_hostname=host)
        t1 = time.perf_counter()
        out.update(ips=ips[:3], connect_ms=ms(t0, t1))
        key = base64.b64encode(os.urandom(16)).decode()
        s.sendall(("GET %s HTTP/1.1\r\nHost: %s\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                   "Sec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\nUser-Agent: sig-bot-netcheck/1.0\r\n\r\n"
                   % (path, host, key)).encode())
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = s.recv(4096)
            if not chunk:
                raise ConnectionResetError("closed during handshake")
            head += chunk
        status_line = head.split(b"\r\n", 1)[0].decode("latin-1")
        if " 101 " not in status_line + " ":
            out.update(ok=False, result="refused upgrade: %s" % status_line[:60])
            return out
        t2 = time.perf_counter()
        out["handshake_ms"] = ms(t1, t2)
        if not subscribe:
            out.update(ok=True, result="OK (WebSocket open)")
            s.close()
            return out
        s.sendall(_ws_frame(json.dumps(subscribe)))
        t3 = time.perf_counter()
        while True:
            op, payload = _read_frame(s)
            if op in (1, 2):
                break
        t4 = time.perf_counter()
        txt = payload.decode("utf-8", "replace")
        out.update(ok=True, first_message_ms=ms(t3, t4), sample=txt[:90],
                   result="OK (first order-book message after %.0f ms)" % ms(t3, t4))
        s.close()
    except Exception as e:  # noqa: BLE001
        out.update(ok=False, result=describe(e))
    return out


def main():
    print("Testing data routes from this computer (about 20 seconds) ...\n")
    results = []
    for name, host, method, path, body in HTTP_TARGETS:
        r = probe_http(name, host, method, path, body)
        results.append(r)
        print("  %-26s %-38s %-34s connect %6s ms  request %6s ms" % (
            name, host, r["result"][:34], r.get("connect_ms", "-"), r.get("request_ms", "-")))
    for name, host, path, sub in WS_TARGETS:
        r = probe_ws(name, host, path, sub)
        results.append(r)
        print("  %-26s %-38s %-34s connect %6s ms" % (name, host, r["result"][:34], r.get("connect_ms", "-")))
        if r.get("sample"):
            print("      first message: %s" % r["sample"])
    ok = {r["route"]: r.get("ok") for r in results}
    print()
    if ok.get("Polymarket live feed"):
        print("Best route: Polymarket's own live WebSocket feed works from here, the fastest option.")
    elif ok.get("Polymarket order books"):
        print("Polymarket's order-book address works from here (no live feed): poll it directly.")
    elif ok.get("SimpleFunctions live feed") or ok.get("SimpleFunctions relay"):
        print("Polymarket is blocked on every address; SimpleFunctions works, or use a relay outside Spain.")
    else:
        print("Polymarket is blocked on every address tested; a relay outside Spain is the way to get it.")
    out_dir = HERE / "data"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / ("net_check_%s.json" % dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    path.write_text(json.dumps({"takenAt": dt.datetime.now(dt.timezone.utc).isoformat(), "results": results}, indent=1))
    print("Saved %s" % path.relative_to(HERE))


if __name__ == "__main__":
    main()
