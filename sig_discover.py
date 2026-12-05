#!/usr/bin/env python3
"""
sig_discover.py - read-only snapshot of the SIG Predictions Cup on The Super Market (API v1).

It only sends GET requests. It never places, changes or cancels orders.

Saved in ./data next to this script:
  snapshot_<UTC time>.json  markets, prices, order books, ALL relationships and their
                            constraint checks, leaderboard, your balance/advance/positions
  history_<UTC time>.json   recent trades and hourly candles per exchange (skip: --no-history)
  markets_<UTC time>.csv    one row per exchange: title, prices, spread, top-of-book size
plus ./sig_config.json (base URL, tournament slug and id) for the later scripts.

Run:
  python3 sig_discover.py            full run, roughly 8-10 minutes (stays under 100 reads/min)
  python3 sig_discover.py --quick    markets, prices, relationships, leaderboard only (~1 minute)

The API key comes from the SIG_API_KEY environment variable, then from .env next to this
script, and otherwise is asked for (hidden input). It needs the `read` scope.
Python 3.8+, standard library only (certifi is used if installed).
"""

import argparse
import contextlib
import csv
import datetime as dt
import email.utils
import getpass
import json
import os
import random
import re
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_BASE = "https://sig.thesuper.market/api/v1"
ENV_FILE = HERE / ".env"
CONFIG_FILE = HERE / "sig_config.json"
DATA_DIR = HERE / "data"
TOURNAMENT_HINT = re.compile(r"predict|cup|midterm|election", re.I)
PARTY_RE = re.compile(r"\b(Democratic|Democrats?|Republicans?|GOP)\b", re.I)


# --------------------------------------------------------------------------- utilities

def log(msg=""):
    sys.stdout.write(str(msg) + "\n")  # one write per line, so lines from two threads never interleave
    sys.stdout.flush()


def die(msg, code=1):
    print("\nERROR: " + msg, file=sys.stderr, flush=True)
    sys.exit(code)


def utc_now():
    return dt.datetime.now(dt.timezone.utc)


def write_json(path, obj, compact=False):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        if compact:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def num(x):
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def first(*vals):
    for v in vals:
        if v is not None:
            return v
    return None


def fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


# --------------------------------------------------------------------------- API key

def load_key():
    key = os.environ.get("SIG_API_KEY", "").strip()
    if key:
        return key, "environment"
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("SIG_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
                if key:
                    return key, ".env"
    try:
        key = getpass.getpass("Paste your Super Market API key (typing is hidden), then press Enter: ").strip()
    except (EOFError, KeyboardInterrupt):
        key = ""
    return key, "prompt"


def save_key(key):
    lines = []
    if ENV_FILE.exists():
        lines = [l for l in ENV_FILE.read_text(encoding="utf-8").splitlines()
                 if not l.strip().startswith("SIG_API_KEY=")]
    lines.append("SIG_API_KEY=" + key)
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        os.chmod(ENV_FILE, 0o600)
    except OSError:
        pass


# --------------------------------------------------------------------------- HTTP client

class ApiError(Exception):
    def __init__(self, status, code, message, details=None, path=""):
        super().__init__("HTTP %s %s on %s: %s" % (status, code or "", path, message))
        self.status, self.code, self.message, self.details, self.path = status, code, message, details, path


def parse_error(raw):
    try:
        err = json.loads(raw.decode("utf-8")).get("error") or {}
        return err.get("code"), err.get("message") or "", err.get("details")
    except Exception:
        text = raw.decode("utf-8", "replace").strip().replace("\n", " ")
        return None, text[:200], None


def retry_seconds(value):
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(value)
            return max(0.0, (when - utc_now()).total_seconds())
        except Exception:
            return None


def make_ssl_context():
    try:
        import certifi  # optional: fixes python.org macOS builds that ship without root certificates
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


class Client:
    """GET-only client: paces requests under the per-account read limit and retries 429/5xx. Safe to share between
    threads: the pacing covers all of them, and deadline() shortens the retries for the calling thread only."""

    def __init__(self, base, key, rpm):
        self.base = base.rstrip("/")
        self.key = key
        self.base_interval = self.interval = 60.0 / max(1.0, rpm)
        self.last = 0.0
        self.calls = 0
        self.ctx = make_ssl_context()
        self._pace = threading.Lock()
        self._local = threading.local()

    @contextlib.contextmanager
    def deadline(self, seconds):
        """Within this block, reads from the calling thread give up once `seconds` have passed: a busy, slow or
        unreachable server raises ApiError with code DEADLINE instead of waiting out the usual retries, so the
        caller can try again shortly with fresh data."""
        old = getattr(self._local, "deadline", None)
        self._local.deadline = time.monotonic() + seconds
        try:
            yield
        finally:
            self._local.deadline = old

    def _take_turn(self, deadline=None, path=""):
        """Wait for this request's slot: one request every `interval` seconds across all threads. Inside deadline(),
        a slot after the deadline (e.g. everyone is sitting out a rate limit) gives up at once, without a request."""
        with self._pace:
            now = time.monotonic()
            slot = max(now, self.last + self.interval)
            if deadline is not None and slot > deadline:
                raise ApiError(0, "DEADLINE", "gave up (deadline): next request slot in %.1f s" % (slot - now),
                               path=path)
            self.last = slot
            self.calls += 1
        if slot > now:
            time.sleep(slot - now)

    def _rate_limited(self, wait):
        """429: every thread sits out `wait`, and requests stay slower for a while (see _went_through)."""
        with self._pace:
            self.interval = min(self.interval * 1.25, 3.0)
            self.last = max(self.last, time.monotonic() + wait)

    def _went_through(self):
        with self._pace:  # back towards the normal pace after a rate limit: ~150 good requests from the slowest
            self.interval = max(self.base_interval, self.interval * 0.99)

    def get(self, path, params=None, ok404=False):
        query = {k: v for k, v in (params or {}).items() if v is not None}
        url = self.base + path + ("?" + urllib.parse.urlencode(query) if query else "")
        deadline = getattr(self._local, "deadline", None)

        def out_of_time(wait, status, why):
            # inside deadline(): rather than sleep past it, give up now
            if deadline is not None and time.monotonic() + wait > deadline:
                raise ApiError(status, "DEADLINE", "gave up (deadline): %s" % why, path=path)

        for attempt in range(1, 8):
            out_of_time(0.0, 0, "no time left for another try")
            self._take_turn(deadline, path)
            timeout = 40.0 if deadline is None else max(2.0, min(40.0, deadline - time.monotonic()))
            req = urllib.request.Request(url, headers={
                "Authorization": "Bearer " + self.key,
                "Accept": "application/json",
                "User-Agent": "sig-discover/1.0",
            })
            try:
                with urllib.request.urlopen(req, timeout=timeout, context=self.ctx) as resp:
                    status, body = resp.status, resp.read()
            except urllib.error.HTTPError as e:
                code, message, details = parse_error(e.read() or b"")
                wait_hint = retry_seconds(e.headers.get("Retry-After") if e.headers else None)
                if e.code == 429 and attempt < 7:
                    wait = (60.0 if wait_hint is None else wait_hint) + random.uniform(0.2, 1.5)
                    self._rate_limited(wait)  # every thread's next request waits it out (in _take_turn)
                    out_of_time(wait, 429, "rate limited")
                    log("    rate limited, waiting %.0fs" % wait)
                    continue
                if e.code in (500, 502, 503, 504) and attempt < 6:
                    wait = min(60.0, (wait_hint or 1.0) * 2 ** (attempt - 1)) * random.uniform(1.0, 1.5)
                    out_of_time(wait, e.code, "server busy (%s %s)" % (e.code, code or ""))
                    log("    server busy (%s %s), retrying in %.1fs" % (e.code, code or "", wait))
                    time.sleep(wait)
                    continue
                if e.code == 404 and ok404:
                    return None
                raise ApiError(e.code, code, message, details, path)
            except urllib.error.URLError as e:
                reason = getattr(e, "reason", e)
                if isinstance(reason, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(reason):
                    die("Python can't verify HTTPS certificates. Run `pip3 install certifi` (or, with the "
                        "python.org installer, double-click 'Install Certificates.command' in your Python "
                        "folder) and try again.")
                if attempt < 5:
                    wait = min(30.0, 2.0 ** attempt)
                    out_of_time(wait, 0, "network error (%s)" % reason)
                    log("    network error (%s), retrying in %.0fs" % (reason, wait))
                    time.sleep(wait)
                    continue
                raise ApiError(0, "NETWORK", str(reason), path=path)
            except OSError as e:  # timeouts and connection resets while reading
                if attempt < 5:
                    wait = min(30.0, 2.0 ** attempt)
                    out_of_time(wait, 0, "connection problem (%s)" % e)
                    log("    connection problem (%s), retrying in %.0fs" % (e, wait))
                    time.sleep(wait)
                    continue
                raise ApiError(0, "NETWORK", str(e), path=path)
            self._went_through()
            if not body:
                return None
            try:
                return json.loads(body.decode("utf-8"))
            except ValueError:
                raise ApiError(status, "NOT_JSON", "the server did not return JSON (wrong --base?)", path=path)
        raise ApiError(0, "GAVE_UP", "too many retries", path=path)

    def paged(self, path, params, key="data", max_pages=200):
        """Cursor pagination: follows pagination.nextCursor while pagination.hasMore."""
        out, cursor = [], None
        for _ in range(max_pages):
            p = dict(params)
            if cursor:
                p["cursor"] = cursor
            r = self.get(path, p) or {}
            out.extend(r.get(key) or [])
            pg = r.get("pagination") or {}
            cursor = pg.get("nextCursor")
            if not pg.get("hasMore") or not cursor:
                break
        return out


def try_get(client, snapshot_errors, label, path, params=None):
    """For optional data: record the error and keep going instead of stopping the run."""
    try:
        return client.get(path, params)
    except ApiError as e:
        snapshot_errors.append({"step": label, "status": e.status, "code": e.code, "message": e.message})
        log("    (skipped %s: HTTP %s %s %s)" % (label, e.status, e.code or "", e.message[:120]))
        return None


# --------------------------------------------------------------------------- analysis helpers

def pick_tournament(tours):
    def rank(t):
        text = " ".join(str(t.get(k) or "") for k in ("name", "slug", "description"))
        return (bool(TOURNAMENT_HINT.search(text)), t.get("status") == "active", str(t.get("endDate") or ""))
    if not tours:
        return None
    best = sorted(tours, key=rank, reverse=True)[0]
    hinted, active, _ = rank(best)
    if hinted or (active and sum(1 for t in tours if t.get("status") == "active") == 1):
        return best
    return None


KEY_HELP = ("    A key is the long random string shown once when you create it, not the key's name.\n"
            "    On the site: My Profile -> API Keys -> enter a name, tick read + trade, validity 90 days,\n"
            "    click Create Key, and copy the key straight away.")


def connect(base=DEFAULT_BASE, rpm=85, interactive=None, attempts=3):
    """Check the saved API key with GET /account. If it's rejected and someone is at the keyboard,
    ask for a new one and offer to save it. Returns (client, account, None) or (None, None, problem)."""
    if interactive is None:
        interactive = sys.stdin.isatty()
    if interactive:
        key, source = load_key()
    else:
        key, source = os.environ.get("SIG_API_KEY", "").strip(), "environment"
        if not key:
            key, source = _env_key(), ".env"
    if not key:
        return None, None, "No API key. Create one at My Profile -> API Keys on the site (scopes: read + trade)."
    client = Client(base, key, rpm)
    for _ in range(attempts):
        log("    checking the SIG API key (from %s, %d characters) ..." % (source, len(key)))
        try:
            account = client.get("/account")
        except ApiError as e:
            if e.status == 403:
                return None, None, ("The key works but access was refused (%s: %s). If it mentions terms, residence "
                                    "or email, fix that on the site first." % (e.code, e.message))
            if e.status != 401:
                return None, None, str(e)
            log("    The key was rejected (%s: %s)." % (e.code, e.message))
            log(KEY_HELP)
            if not interactive:
                return None, None, "No working API key."
            try:
                new_key = getpass.getpass("    Paste the new key (typing is hidden) or just press Enter to stop: ").strip()
            except (EOFError, KeyboardInterrupt):
                new_key = ""
            if not new_key:
                return None, None, "No working API key."
            key, source = new_key, "prompt"
            client.key = key
            continue
        log("    signed in as %s" % (account.get("username") or account.get("id")))
        if source == "prompt":
            try:
                answer = input("    Save this key in %s (replacing any saved key) so the bot can use it? [Y/n] "
                               % ENV_FILE.name)
            except EOFError:
                answer = "n"
            if answer.strip().lower() in ("", "y", "yes", "s", "si"):
                save_key(key)
                log("    saved to %s" % ENV_FILE)
        return client, account, None
    return None, None, "The key was rejected three times. Make sure you copy the whole key."


def _env_key():
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("SIG_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def resolve_tournament(client, slug=None, errors=None):
    """Find the Predictions Cup (or the given slug). Saves sig_config.json. Returns (tournament, my_tournaments)."""
    errors = [] if errors is None else errors
    tours_resp = try_get(client, errors, "tournaments", "/tournaments", {"status": "any", "limit": 100}) or {}
    tours = tours_resp.get("data") or []
    for t in tours:
        log("    - %-40s slug=%-32s status=%-7s ends=%s" % (
            (t.get("name") or "")[:40], t.get("slug"), t.get("status"), (t.get("endDate") or "")[:10]))
    if not slug:
        chosen = pick_tournament(tours)
        if not chosen:
            if not tours:
                raise ValueError("This key can't see any tournament. Check that you're registered for the Predictions "
                                 "Cup on sig.thesuper.market (and accepted the terms), or pass --slug <tournament-slug>.")
            raise ValueError("Several tournaments found and none is clearly the Predictions Cup; rerun with --slug <slug>.")
        slug = chosen["slug"]
    tinfo = client.get("/tournaments/%s" % urllib.parse.quote(slug, safe=""))
    tinfo.setdefault("slug", slug)
    log("    using '%s' (slug %s), %s members, %s markets, ends %s" % (
        tinfo.get("name"), slug, tinfo.get("memberCount"), tinfo.get("marketCount"), tinfo.get("endDate")))
    if tinfo.get("isPendingEnrolment"):
        log("    NOTE: your enrolment in this tournament is still pending, so trading may be refused.")
    write_json(CONFIG_FILE, {"base": client.base, "slug": slug, "tournamentId": tinfo["id"],
                             "tournamentName": tinfo.get("name"), "savedAt": utc_now().isoformat()})
    return tinfo, tours


def race_key(title):
    """'Will the Democratic Party win X?' and 'Will the Republican Party win X?' share one key."""
    m = PARTY_RE.search(title or "")
    if not m:
        return None, None
    party = "D" if m.group(1).lower().startswith("democ") else "R"
    key = PARTY_RE.sub("{party}", title, count=1)
    key = re.sub(r"\s+", " ", key).strip().lower()
    return party, key


def book_stats(bids, asks, band=0.05):
    bids = [(num(l.get("price")), num(l.get("quantity")) or 0.0) for l in (bids or []) if num(l.get("price")) is not None]
    asks = [(num(l.get("price")), num(l.get("quantity")) or 0.0) for l in (asks or []) if num(l.get("price")) is not None]
    out = {"bestBid": None, "bestAsk": None, "bidQtyTop": None, "askQtyTop": None,
           "bidQtyBand": None, "askQtyBand": None, "bidLevels": len(bids), "askLevels": len(asks)}
    if bids:
        bb = max(p for p, _ in bids)
        out.update(bestBid=bb, bidQtyTop=sum(q for p, q in bids if p == bb),
                   bidQtyBand=sum(q for p, q in bids if p >= bb - band - 1e-9))
    if asks:
        ba = min(p for p, _ in asks)
        out.update(bestAsk=ba, askQtyTop=sum(q for p, q in asks if p == ba),
                   askQtyBand=sum(q for p, q in asks if p <= ba + band + 1e-9))
    return out


def combined_book(resp):
    """GET /markets/{id}/orderbook returns either the book itself or {contexts:[...]}."""
    if not isinstance(resp, dict):
        return None
    if "exchanges" in resp:
        return resp
    for ctx in resp.get("contexts") or []:
        if isinstance(ctx, dict) and isinstance(ctx.get("orderbook"), dict):
            return ctx["orderbook"]
    return None


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Read-only snapshot of the SIG Predictions Cup (no orders are sent).")
    ap.add_argument("--base", default=os.environ.get("SIG_API_BASE", DEFAULT_BASE),
                    help="API base URL (default %(default)s)")
    ap.add_argument("--slug", help="tournament slug; found automatically if omitted")
    ap.add_argument("--quick", action="store_true", help="skip order books, trades and candles")
    ap.add_argument("--no-history", action="store_true", help="skip trades and candles")
    ap.add_argument("--depth", type=int, default=50, help="order book levels per side (max 200)")
    ap.add_argument("--resolution", default="1h", choices=["1m", "5m", "1h", "1d", "1w"], help="candle size")
    ap.add_argument("--rpm", type=float, default=85, help="max requests per minute (the API allows 100)")
    ap.add_argument("--max-markets", type=int, default=0, help=argparse.SUPPRESS)
    args = ap.parse_args()

    started = time.monotonic()
    stamp = utc_now().strftime("%Y%m%dT%H%M%SZ")
    DATA_DIR.mkdir(exist_ok=True)
    snap_path = DATA_DIR / ("snapshot_%s.json" % stamp)
    hist_path = DATA_DIR / ("history_%s.json" % stamp)
    csv_path = DATA_DIR / ("markets_%s.csv" % stamp)

    errors = []
    snap = {"meta": {"takenAt": utc_now().isoformat(), "base": args.base, "script": "sig_discover.py 1.1"},
            "errors": errors}
    history = {"meta": {"takenAt": utc_now().isoformat(), "resolution": args.resolution}, "exchanges": {}}

    # 1. key check -------------------------------------------------------------------
    log("1/8 Checking your API key ...")
    c, account, problem = connect(args.base, args.rpm)
    if c is None:
        die(problem)
    snap["account"] = account
    who = account.get("username") or account.get("id")

    # 2. tournament --------------------------------------------------------------------
    log("2/8 Finding the Predictions Cup tournament ...")
    try:
        tinfo, tours = resolve_tournament(c, args.slug, errors)
    except (ApiError, ValueError) as e:
        die(str(e))
    snap["tournaments"] = tours
    snap["tournament"] = tinfo
    slug, tid = tinfo["slug"], tinfo["id"]
    sslug = urllib.parse.quote(slug, safe="")

    # 3. balance, ALL advance, positions --------------------------------------------------
    log("3/8 Reading your balance, ALL advance and positions ...")
    snap["accountInTournament"] = try_get(c, errors, "account(tournament)", "/account", {"tournamentId": tid})
    snap["collateral"] = try_get(c, errors, "collateral", "/portfolio/collateral", {"tournamentId": tid})
    snap["positions"] = try_get(c, errors, "positions", "/tournaments/%s/portfolio/positions" % sslug)
    snap["pnl"] = try_get(c, errors, "pnl", "/tournaments/%s/portfolio/pnl" % sslug, {"period": "all"})
    snap["smartScore"] = try_get(c, errors, "smart-score", "/tournaments/%s/me/smart-score" % sslug)
    try:
        snap["openOrders"] = c.paged("/orders", {"status": "open", "tournamentId": tid, "limit": 200})
    except ApiError as e:
        errors.append({"step": "orders", "status": e.status, "code": e.code, "message": e.message})
    write_json(snap_path, snap)

    # 4. markets ---------------------------------------------------------------------------
    log("4/8 Listing every market ...")
    markets = c.paged("/tournaments/%s/markets" % sslug, {"limit": 100, "status": "any"})
    if args.max_markets:
        markets = markets[:args.max_markets]
    snap["markets"] = markets
    by_status = {}
    for m in markets:
        by_status[m.get("status")] = by_status.get(m.get("status"), 0) + 1
    exchanges = [(m, x) for m in markets for x in (m.get("exchanges") or [])]
    log("    %d markets %s, %d exchanges" % (len(markets), by_status, len(exchanges)))
    write_json(snap_path, snap)

    # 5. prices ------------------------------------------------------------------------------
    log("5/8 Bulk prices ...")
    quotes, missing = {}, []
    ids = [str(x["id"]) for _, x in exchanges]
    for i in range(0, len(ids), 100):
        r = c.get("/exchanges/prices", {"ids": ",".join(ids[i:i + 100]), "tournamentId": tid}) or {}
        for q in r.get("data") or []:
            quotes[str(q.get("exchangeId"))] = q
        missing.extend(r.get("missingIds") or [])
    snap["prices"] = quotes
    snap["pricesMissingIds"] = missing
    write_json(snap_path, snap)

    # 6. relationships and constraint checks ------------------------------------------------------
    log("6/8 ALL relationships and constraint checks ...")
    try:
        snap["relationships"] = c.paged("/relationships", {"tournamentId": tid, "limit": 200})
    except ApiError as e:
        errors.append({"step": "relationships", "status": e.status, "code": e.code, "message": e.message})
        snap["relationships"] = []
    snap["constraints"] = try_get(c, errors, "constraints", "/relationships/constraints",
                                  {"tournamentId": tid, "violationsOnly": "false"})
    log("    %d relationships" % len(snap["relationships"]))

    # 7. leaderboard -------------------------------------------------------------------------------
    log("7/8 Leaderboard ...")
    lb = {}
    for name, params in [("all_pnl_0", {"period": "all", "sort": "pnl", "limit": 100, "offset": 0}),
                         ("all_pnl_100", {"period": "all", "sort": "pnl", "limit": 100, "offset": 100}),
                         ("all_pnl_200", {"period": "all", "sort": "pnl", "limit": 100, "offset": 200}),
                         ("all_trades", {"period": "all", "sort": "trades", "limit": 100}),
                         ("week_pnl", {"period": "7d", "sort": "pnl", "limit": 100})]:
        lb[name] = try_get(c, errors, "leaderboard " + name, "/tournaments/%s/leaderboard" % sslug, params)
    snap["leaderboard"] = lb
    write_json(snap_path, snap)

    # 8. order books and history ---------------------------------------------------------------------
    open_markets = [m for m in markets if m.get("status") == "open"]
    open_ex = [(m, x) for m in open_markets for x in (m.get("exchanges") or [])]
    books = {}
    if not args.quick:
        calls = len(open_markets) + (0 if args.no_history else 2 * len(open_ex))
        log("8/8 Order books%s for %d open markets: about %d requests, ~%.0f min. Ctrl+C stops and keeps what's saved."
            % ("" if args.no_history else ", trades and candles", len(open_markets), calls, calls * c.interval / 60))
        try:
            for i, m in enumerate(open_markets, 1):
                ob = try_get(c, errors, "orderbook %s" % m["id"], "/markets/%s/orderbook" % m["id"],
                             {"tournamentId": tid, "depth": max(1, min(200, args.depth))})
                book = combined_book(ob)
                if book:
                    books[str(m["id"])] = book
                if i % 25 == 0 or i == len(open_markets):
                    log("    books %d/%d" % (i, len(open_markets)))
                    snap["orderbooks"] = books
                    write_json(snap_path, snap)
            snap["orderbooks"] = books
            write_json(snap_path, snap)
            if not args.no_history:
                for i, (m, x) in enumerate(open_ex, 1):
                    xid = str(x["id"])
                    tr = try_get(c, errors, "trades %s" % xid, "/exchanges/%s/trades" % xid,
                                 {"tournamentId": tid, "limit": 200})
                    entry = {"marketId": str(m["id"]), "title": m.get("title"), "option": x.get("option"),
                             "trades": (tr or {}).get("data") or [], "tradesHasMore": ((tr or {}).get("pagination") or {}).get("hasMore")}
                    if entry["trades"]:
                        ph = try_get(c, errors, "candles %s" % xid, "/exchanges/%s/price-history" % xid,
                                     {"tournamentId": tid, "resolution": args.resolution, "limit": 1000})
                        entry["candles"] = (ph or {}).get("candles") or []
                    history["exchanges"][xid] = entry
                    if i % 25 == 0 or i == len(open_ex):
                        log("    history %d/%d" % (i, len(open_ex)))
                        write_json(hist_path, history, compact=True)
        except KeyboardInterrupt:
            log("\n    stopped early; keeping what was downloaded")
            snap["orderbooks"] = books
            snap["meta"]["stoppedEarly"] = True
    else:
        log("8/8 Skipping order books and history (--quick)")

    snap["meta"]["requests"] = c.calls
    snap["meta"]["seconds"] = round(time.monotonic() - started, 1)
    write_json(snap_path, snap)
    if history["exchanges"]:
        write_json(hist_path, history, compact=True)

    # ------------------------------------------------------------------------- CSV + summary
    flagged = {}
    rows = []
    for m, x in exchanges:
        xid = str(x["id"])
        q = quotes.get(xid) or {}
        book = books.get(str(m["id"])) or {}
        bx = next((e for e in book.get("exchanges") or [] if str(e.get("exchangeId")) == xid), None)
        st = book_stats(bx.get("bids"), bx.get("asks")) if bx else {}
        hx = history["exchanges"].get(xid) or {}
        trades = hx.get("trades") or []
        party, rkey = race_key(m.get("title"))
        if book.get("hasArbitrageOpportunity"):
            flagged[str(m["id"])] = m.get("title")
        rows.append({
            "market_id": m.get("id"), "exchange_id": xid, "title": m.get("title"), "option": x.get("option"),
            "status": m.get("status"), "categories": "|".join(m.get("categories") or []),
            "settlement_date": m.get("settlementDate"),
            "latest_price": num(first(q.get("latestPrice"), x.get("latestPrice"))),
            "initial_price": num(x.get("initialPrice")),
            "best_bid": num(first(q.get("bestBid"), st.get("bestBid"))),
            "best_ask": num(first(q.get("bestAsk"), st.get("bestAsk"))),
            "spread": num(q.get("spread")),
            "bid_qty_top": st.get("bidQtyTop"), "ask_qty_top": st.get("askQtyTop"),
            "bid_qty_5c": st.get("bidQtyBand"), "ask_qty_5c": st.get("askQtyBand"),
            "overround": num(book.get("overround")), "platform_arb_flag": book.get("hasArbitrageOpportunity"),
            "recent_trades": len(trades), "last_trade_at": trades[0].get("createdAt") if trades else None,
            "party": party, "race_key": rkey, "n_exchanges_in_market": len(m.get("exchanges") or []),
        })
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    log("\n" + "=" * 78)
    at = snap.get("accountInTournament") or {}
    log("Tournament: %s  (%s)   you: %s" % (tinfo.get("name"), slug, who))
    log("Cash %s   ALL advance available %s   buying power %s" % (
        at.get("balance"), at.get("availableAdvance"), at.get("buyingPower")))
    spreads = sorted(r["spread"] for r in rows if r["status"] == "open" and r["spread"] is not None)
    if spreads:
        log("Open exchanges with quotes: %d   median spread %.3f" % (len(spreads), spreads[len(spreads) // 2]))
    no_bid = sum(1 for r in rows if r["status"] == "open" and r["best_bid"] is None)
    no_ask = sum(1 for r in rows if r["status"] == "open" and r["best_ask"] is None)
    log("Open exchanges with no bid: %d, no ask: %d" % (no_bid, no_ask))

    # D/R pairs: selling YES on both (= buying NO on both) locks in a profit when the YES bids sum > 1
    races = {}
    for r in rows:
        if r["status"] == "open" and r["race_key"] and r["n_exchanges_in_market"] == 1:
            races.setdefault(r["race_key"], {})[r["party"]] = r
    pairs = []
    for k, pr in races.items():
        d, rp = pr.get("D"), pr.get("R")
        if d and rp and d["best_bid"] is not None and rp["best_bid"] is not None:
            size = None
            if d["bid_qty_top"] is not None and rp["bid_qty_top"] is not None:
                size = min(d["bid_qty_top"], rp["bid_qty_top"])
            pairs.append((d["best_bid"] + rp["best_bid"] - 1.0, k, d, rp, size))
    pairs.sort(key=lambda t: t[0], reverse=True)
    log("\nD/R pairs found: %d. Best 'buy NO on both' edges (YES bids sum - 1, per pair of shares):" % len(pairs))
    for edge, k, d, rp, size in pairs[:12]:
        log("  %+.3f  D bid %s / R bid %s  top size %s  %s" % (
            edge, fmt(d["best_bid"]), fmt(rp["best_bid"]), "-" if size is None else int(size), k[:60]))

    cons = (snap.get("constraints") or {}).get("data") or []
    viol = sorted((x for x in cons if x.get("evaluationStatus") == "violated"),
                  key=lambda x: num(x.get("violationAmount")) or 0, reverse=True)
    log("\nPlatform constraint checks: %d evaluated, %d violated; markets the book flags as arbitrage: %d"
        % (len(cons), len(viol), len(flagged)))
    for x in viol[:8]:
        titles = "; ".join("%s %s %s" % (t.get("action"), t.get("outcomeSide"), (t.get("marketTitle") or "")[:40])
                           for t in (x.get("suggestedCorrectiveTrades") or [])[:3])
        log("  %.3f %-18s %s" % (num(x.get("violationAmount")) or 0, x.get("type"), titles))

    top = ((lb.get("all_pnl_0") or {}).get("leaderboard") or [])[:10]
    if top:
        log("\nLeaderboard (all time)          pnl        roi   trades      volume  winRate")
        for e in top:
            log("  %3s %-22s %10.0f %8.2f %8s %11.0f  %s" % (
                e.get("rank"), (e.get("username") or "")[:22], num(e.get("pnl")) or 0, num(e.get("roi")) or 0,
                e.get("tradesCount"), num(e.get("volume")) or 0, fmt(num(e.get("winRate")), 2)))
        log("  your rank: %s" % ((lb.get("all_pnl_0") or {}).get("myRank")))

    log("\nSaved:")
    for p in (snap_path, hist_path, csv_path, CONFIG_FILE):
        if p.exists():
            log("  %s  (%.1f MB)" % (p, p.stat().st_size / 1e6))
    if errors:
        log("%d optional requests failed (details in the snapshot under 'errors')." % len(errors))
    log("Done: %d requests in %.1f min. No orders were sent." % (c.calls, (time.monotonic() - started) / 60))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        sys.exit(130)
    except ApiError as e:
        die(str(e))
