"""
matching.py - turn market titles into race keys and match SIG markets to Kalshi / Polymarket.

A race key is (office, state, district): office is "senate", "governor" or "house"; state is the
two-letter code; district is "" for statewide races, "01".."53" for House seats and "AL" for
at-large seats. A market is the YES side of one party ("D", "R", or "O" for anyone else).

Title shapes handled:
  SIG         "Will the Democratic Party win the Alaska Senate?"  /  "... the NH-01 House race?"
  Kalshi      event "Alaska Senate winner?" (SENATEAK-26), "Rhode Island Governor winner?" (GOVPARTYRI-26),
              "AL-01 House winner?" (KXHOUSERACE-AL01-26); markets -D / -R (+ independents)
  Polymarket  "Tennessee Senate Election Winner", "Arizona Governor Election Winner",
              "OH-09 House Election Winner"; questions "Will the Democrats win ...?"
"""

import re
from collections import defaultdict

STATES = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO",
    "Connecticut": "CT", "Delaware": "DE", "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID",
    "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA",
    "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
    "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY", "North Carolina": "NC",
    "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
    "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX",
    "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA", "West Virginia": "WV",
    "Wisconsin": "WI", "Wyoming": "WY",
}
ALIASES = {"Deleware": "DE", "Hawai'i": "HI", "Hawaiʻi": "HI"}
CODES = set(STATES.values())
CODE_TO_NAME = {v: k for k, v in STATES.items()}
AT_LARGE = {"AK", "DE", "ND", "SD", "VT", "WY"}  # single-seat states in the 2026 House map

_NAMES = sorted(list(STATES) + list(ALIASES), key=len, reverse=True)  # "West Virginia" before "Virginia"
STATE_RE = re.compile(r"\b(" + "|".join(re.escape(n) for n in _NAMES) + r")\b", re.I)
DISTRICT_RE = re.compile(r"\b([A-Z]{2})[- ]?(\d{1,2}|AL)\b")
_NAME_LOOKUP = {n.lower(): c for n, c in list(STATES.items()) + list(ALIASES.items())}


def state_from_code(code):
    return CODE_TO_NAME.get(code)


def find_state(text):
    m = STATE_RE.search(text or "")
    return _NAME_LOOKUP.get(m.group(1).lower()) if m else None


def norm_district(state, d):
    if state in AT_LARGE:
        return "AL"
    d = (d or "").upper()
    if d in ("AL", "00", ""):
        return "AL"
    return "%02d" % int(d)


def parse_party(text):
    """'D', 'R', 'I' (an independent) or None."""
    t = text or ""
    dem = re.search(r"\bdemocrat", t, re.I)
    rep = re.search(r"\brepublican|\bGOP\b", t, re.I)
    if dem and not rep:
        return "D"
    if rep and not dem:
        return "R"
    if not dem and not rep and re.search(r"\bindependents?\b", t, re.I):
        return "I"
    return None


# chamber control: "U.S. Senate", "Which party will win the House", "control the Senate" with no state in sight
CONTROL_RE = re.compile(r"\b(?:U\.\s?S\.|US|United States)\s+(Senate|House)\b|\bcontrols? the (Senate|House)\b|"
                        r"\bwhich party will win the (Senate|House)\b", re.I)


def parse_race(text):
    """'... Alaska Senate ...' -> {"office": "senate", "state": "AK", "district": "", "special": False}.
    Chamber control comes back as office "senate_control" / "house_control" with state "US"."""
    t = " %s " % (text or "")
    special = bool(re.search(r"\bspecial\b", t, re.I))
    st = find_state(t)
    district = next((m for m in DISTRICT_RE.finditer(t) if m.group(1) in CODES), None)
    control = CONTROL_RE.search(t)
    if control and not st and not district:
        chamber = next(g for g in control.groups() if g).lower()
        return {"office": chamber + "_control", "state": "US", "district": "", "special": False}
    if re.search(r"\bHouse\b", t, re.I):
        if district:
            s = district.group(1)
            return {"office": "house", "state": s, "district": norm_district(s, district.group(2)), "special": special}
        if st in AT_LARGE and not re.search(r"\bstate house\b", t, re.I):
            return {"office": "house", "state": st, "district": "AL", "special": special}
    if re.search(r"\bgovern(or|ors|orship)\b|gubernatorial", t, re.I):
        office = "governor"
    elif re.search(r"\bsenat(e|or|orial)\b", t, re.I):
        office = "senate"
    else:
        return None
    if not st:
        return None
    return {"office": office, "state": st, "district": "", "special": special}


def race_label(office, state, district):
    if office == "house":
        return "%s-%s House" % (state, district)
    if office and office.endswith("_control"):
        return "U.S. %s control" % office.split("_")[0].capitalize()
    return "%s %s" % (state_from_code(state) or state, (office or "").capitalize())


# --------------------------------------------------------------------------- matching

def _liquidity(m):
    return max(m.get("volume") or 0.0, m.get("liquidity") or 0.0)


def _pick(cands, special):
    """Best venue market among candidates for one SIG market, plus notes."""
    notes = []
    if not cands:
        return None, notes
    if len({c.get("special") for c in cands}) > 1:
        same = [c for c in cands if bool(c.get("special")) == bool(special)]
        if same:
            cands = same
    cands = sorted(cands, key=lambda c: (c.get("kind") == "party", _liquidity(c)), reverse=True)
    if len({c.get("event") for c in cands}) > 1:
        notes.append("%d %s events for this race; used %s (party markets first, then most traded)" % (
            len({c.get("event") for c in cands}), cands[0]["venue"], cands[0].get("event")))
    if cands[0].get("kind") != "party":
        notes.append("%s only lists candidates here; matched by the candidate's party label" % cands[0]["venue"])
    return cands[0], notes


def match_markets(sig_markets, venue_markets, overrides=None):
    """sig_markets: [{"id", "exchange_id", "title"}]. Returns one row per SIG market."""
    index = defaultdict(list)
    by_id = {}
    for vm in venue_markets:
        index[(vm["venue"], vm["office"], vm["state"], vm["district"], vm["party"])].append(vm)
        by_id[(vm["venue"], str(vm["id"]))] = vm
    overrides = overrides or {}
    rows = []
    for s in sig_markets:
        race, party = parse_race(s.get("title")), parse_party(s.get("title"))
        row = {"sig_market_id": str(s.get("id")), "sig_exchange_id": str(s.get("exchange_id") or ""),
               "title": s.get("title"), "office": None, "state": None, "district": None, "party": party,
               "special": False, "kalshi": None, "polymarket": None, "notes": []}
        if race and party:
            row.update(office=race["office"], state=race["state"], district=race["district"],
                       special=race["special"])
            for venue in ("kalshi", "polymarket"):
                pick, notes = _pick(index.get((venue, race["office"], race["state"], race["district"], party), []),
                                    race["special"])
                row[venue] = pick
                row["notes"].extend(notes)
        else:
            row["notes"].append("could not read the race/party from the SIG title")
        ov = overrides.get(row["sig_market_id"]) or {}
        for venue in ("kalshi", "polymarket"):
            if venue in ov:
                if ov[venue] is None:
                    row[venue] = None
                    row["notes"].append("%s match removed by override" % venue)
                else:
                    row[venue] = by_id.get((venue, str(ov[venue])))
                    row["notes"].append("%s set by override%s" % (venue, "" if row[venue] else " (id not found!)"))
        rows.append(row)
    return rows


PARTY_NAMES = {"D": "Democratic", "R": "Republican", "I": "Independent"}


def races_from_venues(venue_markets):
    """Venue-only mode: one row per (race, party) that Kalshi or Polymarket lists for D, R or an independent."""
    seen = set()
    for vm in venue_markets:
        if vm["party"] in PARTY_NAMES:
            seen.add((vm["office"], vm["state"], vm["district"], vm["party"]))
    rows = []
    for office, state, district, party in sorted(seen):
        if office == "house":
            what = "%s-%s House race" % (state, district)
        elif office.endswith("_control"):
            what = "U.S. %s" % office.split("_")[0].capitalize()
        else:
            what = race_label(office, state, district)
        rows.append({"id": "", "exchange_id": "", "title": "Will the %s Party win the %s?" % (PARTY_NAMES[party], what)})
    return rows
