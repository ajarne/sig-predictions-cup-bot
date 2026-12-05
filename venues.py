"""
venues.py - read-only market data from Kalshi and Polymarket (public endpoints, no account needed).

Kalshi, Trade API v2 (prices are dollar strings like "0.6100", sizes fixed-point strings like "50.00"):
  GET /series?category=Elections
  GET /events?series_ticker=..&status=open&with_nested_markets=true&limit=200&cursor=..
  GET /markets/{ticker}/orderbook?depth=N
      -> {"orderbook_fp": {"yes_dollars": [[price, qty], ...], "no_dollars": [[price, qty], ...]}}
      Bids only: a NO bid at p is a YES ask at 1 - p.
  Race markets seen in 2026: SENATE{ST}-26-D/-R, GOVPARTY{ST}-26-D/-R(/candidate), KXHOUSERACE-{ST}{NN}-26-D/-R.

Polymarket:
  Gamma  GET /events?tag_slug=midterms&closed=false&limit=..&offset=..
         race events: "Tennessee Senate Election Winner", "Arizona Governor Election Winner",
         "OH-09 House Election Winner"; markets carry question, groupItemTitle ("Bill Hagerty (R)"),
         outcomes and clobTokenIds as JSON strings, bestBid, bestAsk, volumeNum, liquidityNum.
  CLOB   POST /books  [{"token_id": ..}, ..] (max 500)  -> bids ascending, asks descending,
         levels {"price": "0.65", "size": "17008.19"}.  GET /book?token_id=.. for one book.

Everything is normalized to the YES side of one party in one race:
  {"venue", "office", "state", "district", "special", "party", "kind", "id", ...}
"""

import json
import os
import random
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request

from matching import parse_party, parse_race, state_from_code

KALSHI_BASES = tuple(os.environ.get("KALSHI_API_URL", "").split(",")) if os.environ.get("KALSHI_API_URL") else (
    "https://api.elections.kalshi.com/trade-api/v2", "https://external-api.kalshi.com/trade-api/v2")
GAMMA = os.environ.get("POLY_GAMMA_URL", "https://gamma-api.polymarket.com")
CLOB = os.environ.get("POLY_CLOB_URL", "https://clob.polymarket.com")
STATE_CODES = ("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ "
               "NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY").split()
# events that are about something other than who wins a race (chamber control is handled by parse_race)
NOT_A_RACE = re.compile(r"primar|nominee|balance of power|combo|margin|turnout|popular vote|seats|trifecta|sweep|"
                        r"endorse|drop out|ballot|recount|supermajority|share of|how many|lieutenant|\blt\.? gov|"
                        r"state senate|state house|county|\brounds?\b|outright|leader|within \d|bluest|reddest|"
                        r"which issue|most governorships|first round|\bvote\b", re.I)


# --------------------------------------------------------------------------- HTTP

class VenueError(Exception):
    def __init__(self, venue, status, message, url=""):
        super().__init__("%s HTTP %s: %s (%s)" % (venue, status, message, url))
        self.venue, self.status, self.message, self.url = venue, status, message, url


def _ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def fnum(x):
    """'0.0140' / 0.014 / None -> float or None."""
    if x is None or x == "":
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class Http:
    """Small paced JSON client with retries (429, 5xx, network)."""

    def __init__(self, name, per_second=8.0, timeout=30):
        self.name = name
        self.interval = 1.0 / max(0.1, per_second)
        self.timeout = timeout
        self.last = 0.0
        self.calls = 0
        self.ctx = _ssl_context()

    def request(self, method, url, params=None, body=None, ok404=False):
        if params:
            q = {k: v for k, v in params.items() if v is not None}
            if q:
                url = url + "?" + urllib.parse.urlencode(q)
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Accept": "application/json", "User-Agent": "sig-bot/1.0"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        for attempt in range(1, 7):
            pause = self.interval - (time.monotonic() - self.last)
            if pause > 0:
                time.sleep(pause)
            self.last = time.monotonic()
            self.calls += 1
            req = urllib.request.Request(url, data=data, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout, context=self.ctx) as resp:
                    raw = resp.read()
                return json.loads(raw.decode("utf-8")) if raw else None
            except urllib.error.HTTPError as e:
                text = (e.read() or b"")[:300].decode("utf-8", "replace")
                if e.code == 404 and ok404:
                    return None
                if e.code in (429, 500, 502, 503, 504) and attempt < 6:
                    hint = e.headers.get("Retry-After") if e.headers else None
                    try:
                        wait = float(hint)
                    except (TypeError, ValueError):
                        wait = min(30.0, 0.5 * 2 ** attempt)
                    time.sleep(wait + random.uniform(0, 0.5))
                    continue
                raise VenueError(self.name, e.code, text.strip(), url)
            except urllib.error.URLError as e:
                reason = getattr(e, "reason", e)
                if "CERTIFICATE_VERIFY_FAILED" in str(reason):
                    raise VenueError(self.name, 0, "Python can't verify HTTPS certificates; run `pip3 install certifi`", url)
                if attempt < 3:  # can't connect at all: don't spend long retrying
                    time.sleep(1.5 * attempt)
                    continue
                raise VenueError(self.name, 0, str(reason), url)
            except (OSError, ValueError) as e:  # timeouts, resets, bad JSON
                if attempt < 5:
                    time.sleep(min(20.0, 2.0 ** attempt))
                    continue
                raise VenueError(self.name, 0, str(e), url)
        raise VenueError(self.name, 0, "too many retries", url)


# --------------------------------------------------------------------------- order books

def _levels(pairs):
    out = []
    for lvl in pairs or []:
        if isinstance(lvl, dict):
            p, q = fnum(lvl.get("price")), fnum(lvl.get("size", lvl.get("quantity")))
        else:
            p, q = (fnum(lvl[0]), fnum(lvl[1])) if len(lvl) >= 2 else (None, None)
        if p is not None and q is not None and q > 0:
            out.append((p, q))
    return out


def parse_kalshi_book(resp):
    """Kalshi book -> {"bids": [(p, q)], "asks": [(p, q)]} on the YES side. None if missing."""
    if not isinstance(resp, dict):
        return None
    ob = resp.get("orderbook_fp")
    if isinstance(ob, dict) and ("yes_dollars" in ob or "no_dollars" in ob):
        yes, no = _levels(ob.get("yes_dollars")), _levels(ob.get("no_dollars"))
    else:  # older shape: {"orderbook": {"yes": [[cents, qty]], "no": [[cents, qty]]}} or *_dollars inside it
        ob = resp.get("orderbook") or {}
        if "yes_dollars" in ob or "no_dollars" in ob:
            yes, no = _levels(ob.get("yes_dollars")), _levels(ob.get("no_dollars"))
        else:
            yes = [(p / 100.0, q) for p, q in _levels(ob.get("yes"))]
            no = [(p / 100.0, q) for p, q in _levels(ob.get("no"))]
    return {"bids": sorted(yes, reverse=True),
            "asks": sorted((round(1.0 - p, 6), q) for p, q in no)}


def parse_poly_book(resp):
    """Polymarket CLOB book (YES token) -> {"bids": [...], "asks": [...]}; best levels first."""
    if not isinstance(resp, dict):
        return None
    return {"bids": sorted(_levels(resp.get("bids")), reverse=True),
            "asks": sorted(_levels(resp.get("asks")))}


# --------------------------------------------------------------------------- Kalshi

class Kalshi:
    def __init__(self, base=None, per_second=10.0, log=print):
        self.http = Http("Kalshi", per_second)
        self.base = base
        self.log = log

    def get(self, path, params=None, ok404=False):
        bases = [self.base] if self.base else list(KALSHI_BASES)
        err = None
        for b in bases:
            try:
                r = self.http.request("GET", b + path, params, ok404=ok404)
                self.base = b
                return r
            except VenueError as e:
                err = e
                if e.status not in (0, 403, 404, 502, 503):
                    break
        raise err

    def series(self, category="Elections"):
        out, cursor = [], None
        for _ in range(50):
            r = self.get("/series", {"category": category, "cursor": cursor}) or {}
            out.extend(r.get("series") or [])
            cursor = r.get("cursor")
            if not cursor:
                break
        return out

    def events(self, series_ticker, status="open"):
        out, cursor = [], None
        for _ in range(50):
            r = self.get("/events", {"series_ticker": series_ticker, "status": status,
                                     "with_nested_markets": "true", "limit": 200, "cursor": cursor}, ok404=True) or {}
            batch = r.get("events") or []
            out.extend(batch)
            cursor = r.get("cursor")
            if not cursor or not batch:
                break
        return out

    def orderbook(self, ticker, depth=50):
        r = self.get("/markets/%s/orderbook" % urllib.parse.quote(ticker, safe=""), {"depth": depth}, ok404=True)
        return parse_kalshi_book(r)

    def discover(self, extra_series=()):
        """All open 2026 Senate / Governor / House race markets and chamber control, normalized."""
        tickers = {"KXHOUSERACE", "CONTROLS", "CONTROLH"} | set(extra_series)
        for st in STATE_CODES:
            tickers.update(("SENATE" + st, "SENATEPARTY" + st, "GOVPARTY" + st, "KXGOVPARTY" + st))
        try:
            for s in self.series("Elections"):
                t, title = s.get("ticker") or "", s.get("title") or ""
                tags = " ".join(s.get("tags") or [])
                if re.search(r"Senate|Governor|House", tags + " " + title) and not NOT_A_RACE.search(title + " " + tags):
                    tickers.add(t)
        except VenueError as e:
            self.log("    (Kalshi series list unavailable: %s; using the standard series names)" % e)
        self.log("    scanning %d Kalshi series ..." % len(tickers))
        markets, skipped = [], []
        for t in sorted(tickers):
            for ev in self.events(t):
                markets.extend(self._normalize_event(ev, skipped))
        return markets, skipped

    @staticmethod
    def _is_2026_cycle(ev, text):
        """True for races decided by the November 2026 election (Kalshi sometimes labels a governor race
        by its inauguration year, e.g. GOVPARTYKS-27, so the rules text is checked as well)."""
        et = ev.get("event_ticker") or ""
        if re.search(r"-(20)?26$|-26NOV", et) or re.search(r"\b2026\b", text):
            return True
        rules = " ".join(m.get("rules_primary") or "" for m in ev.get("markets") or [])
        return bool(re.search(r"\b2026 (general )?election|term beginning in 2027", rules))

    def _normalize_event(self, ev, skipped):
        et = ev.get("event_ticker") or ""
        text = " ".join(str(ev.get(k) or "") for k in ("title", "sub_title"))
        if not self._is_2026_cycle(ev, text):
            return []
        if NOT_A_RACE.search(ev.get("title") or ""):
            return []
        series = ev.get("series_ticker") or et.split("-")[0]
        hint = None
        m = re.match(r"^(?:SENATEPARTY|SENATE|GOVPARTY|GOV)([A-Z]{2})$", series)
        if m and m.group(1) in STATE_CODES:
            hint = state_from_code(m.group(1))
        dm = re.match(r"^KXHOUSERACE-([A-Z]{2})(\d{1,2}|AL)-", et)
        race = parse_race(" ".join([text, series, hint or "", ("%s-%s House" % dm.groups()) if dm else ""]))
        if not race:
            skipped.append({"venue": "kalshi", "event": et, "title": ev.get("title")})
            return []
        out = []
        for mk in ev.get("markets") or []:
            if (mk.get("status") or "active") not in ("active", "open"):
                continue
            tk = mk.get("ticker") or ""
            suffix = tk[len(et) + 1:] if tk.startswith(et + "-") else tk.rsplit("-", 1)[-1]
            party = {"D": "D", "DEM": "D", "R": "R", "REP": "R", "GOP": "R", "I": "I", "IND": "I"}.get(suffix.upper())
            kind = "party" if party else "candidate"
            if not party:
                # independents show up as e.g. "Dan Osborn:: Independent" in the subtitle
                party = parse_party(" ".join(str(mk.get(k) or "") for k in ("title", "subtitle"))) or "O"
                kind = "party" if re.search(r"democrat|republican|\bindependents\b", mk.get("title") or "", re.I) else "candidate"
            bid = fnum(mk.get("yes_bid_dollars"))
            ask = fnum(mk.get("yes_ask_dollars"))
            if bid is None and mk.get("yes_bid") is not None:
                bid = fnum(mk.get("yes_bid")) / 100.0
            if ask is None and mk.get("yes_ask") is not None:
                ask = fnum(mk.get("yes_ask")) / 100.0
            out.append(dict(race, venue="kalshi", party=party, kind=kind, id=tk, event=et,
                            title=mk.get("title"), label=mk.get("yes_sub_title"), subtitle=mk.get("subtitle"),
                            bid=bid, ask=ask, bid_size=fnum(mk.get("yes_bid_size_fp")),
                            ask_size=fnum(mk.get("yes_ask_size_fp")),
                            volume=fnum(mk.get("volume_fp")) or fnum(mk.get("volume")) or 0.0,
                            open_interest=fnum(mk.get("open_interest_fp")),
                            rules=(mk.get("rules_primary") or "")[:300]))
        return out


# --------------------------------------------------------------------------- Polymarket

def _json_list(x):
    if isinstance(x, list):
        return x
    if isinstance(x, str) and x.strip().startswith("["):
        try:
            return json.loads(x)
        except ValueError:
            return []
    return []


class Polymarket:
    def __init__(self, per_second=5.0, log=print):
        self.gamma = Http("Polymarket", per_second)
        self.clob = Http("Polymarket CLOB", per_second)
        self.log = log

    def events(self, tag_slug="midterms", page=100):
        """All open events with this tag. Pages until an empty page, in case the server caps page size."""
        out, offset, seen = [], 0, set()
        for _ in range(200):
            r = self.gamma.request("GET", GAMMA + "/events", {"tag_slug": tag_slug, "closed": "false",
                                                               "limit": page, "offset": offset})
            batch = r if isinstance(r, list) else ((r or {}).get("data") or (r or {}).get("events") or [])
            fresh = [e for e in batch if (e.get("id") or e.get("slug")) not in seen]
            if not fresh:
                break
            for e in fresh:
                seen.add(e.get("id") or e.get("slug"))
            out.extend(fresh)
            offset += len(batch)
        return out

    def discover(self, tags=("midterms",)):
        seen, events = set(), []
        for tag in tags:
            for ev in self.events(tag):
                key = ev.get("id") or ev.get("slug")
                if key not in seen:
                    seen.add(key)
                    events.append(ev)
        markets, skipped = [], []
        for ev in events:
            title = ev.get("title") or ""
            if ev.get("closed") or NOT_A_RACE.search(title):
                continue
            race = parse_race(title)
            if not race:
                skipped.append({"venue": "polymarket", "event": ev.get("slug"), "title": title})
                continue
            for mk in ev.get("markets") or []:
                if mk.get("active") is False or mk.get("closed") is True:
                    continue
                q, label = mk.get("question") or "", mk.get("groupItemTitle") or ""
                party = parse_party(q)
                kind = "party" if party else "candidate"
                if not party:
                    m = re.search(r"\((D|R|I)\)\s*$", label)
                    party = m.group(1) if m else "O"
                outcomes = [str(o).strip().lower() for o in _json_list(mk.get("outcomes"))]
                tokens = [str(t) for t in _json_list(mk.get("clobTokenIds"))]
                if not tokens:
                    continue
                yes = tokens[outcomes.index("yes")] if "yes" in outcomes and len(tokens) == len(outcomes) else tokens[0]
                markets.append(dict(race, venue="polymarket", party=party, kind=kind, id=yes,
                                    event=ev.get("slug"), title=q, label=label,
                                    condition_id=mk.get("conditionId"), market_id=mk.get("id"),
                                    bid=fnum(mk.get("bestBid")), ask=fnum(mk.get("bestAsk")),
                                    volume=fnum(mk.get("volumeNum")) or fnum(mk.get("volume")) or 0.0,
                                    liquidity=fnum(mk.get("liquidityNum")) or fnum(mk.get("liquidity"))))
        return markets, skipped

    def books(self, token_ids, chunk=200):
        books, ids = {}, [str(t) for t in token_ids]
        for i in range(0, len(ids), chunk):
            part = ids[i:i + chunk]
            try:
                r = self.clob.request("POST", CLOB + "/books", body=[{"token_id": t} for t in part])
            except VenueError as e:
                self.log("    (Polymarket batch books failed: %s; fetching one by one)" % e.message[:80])
                r = None
            for b in r if isinstance(r, list) else []:
                if isinstance(b, dict) and b.get("asset_id") is not None:
                    books[str(b["asset_id"])] = parse_poly_book(b)
            for t in part:
                if t not in books:
                    try:
                        books[t] = parse_poly_book(self.clob.request("GET", CLOB + "/book", {"token_id": t}, ok404=True))
                    except VenueError:
                        books[t] = None
        return books
