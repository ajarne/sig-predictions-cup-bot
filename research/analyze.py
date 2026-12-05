#!/usr/bin/env python3
"""
research/analyze.py - what the collected data says about how money is being made in the tournament.

Reads data/research/latest (from collect.py) and the latest fair values, prints a report and writes
summary.json next to the data (compact tables for charts). Read-only, no API calls.

Sections: leaderboard styles, how far SIG prices have moved from their 0.50 seeds toward Kalshi/Polymarket,
volume over time and by market, trade sizes and direction versus fair value, the market maker's order books,
links between markets (and price-constraint violations), and whether SIG follows outside price moves.

Run:  python3 research/analyze.py [folder]
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "data" / "research" / (sys.argv[1] if len(sys.argv) > 1 else "latest")
OUT = {}


def load(name, default=None):
    p = BASE / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def say(s=""):
    print(s, flush=True)


def table(df, cols, n=15, fmt=None):
    fmt = fmt or {}
    if df is None or len(df) == 0:
        say("    (none)")
        return
    d = df[cols].head(n).copy()
    for c, spec in fmt.items():
        if c in d:
            d[c] = d[c].map(lambda v, s=spec: "" if pd.isna(v) else s.format(v))
    say(d.to_string(index=False))


# ----------------------------------------------------------------------------------------------- data

markets = load("markets.json", [])
mapping = load("mapping.json", {})
ex_rows = []
for m in markets:
    for x in m.get("exchanges") or []:
        xid = str(x["id"])
        mp = mapping.get(xid, {})
        ex_rows.append({"xid": xid, "mid": str(m["id"]), "title": m.get("title"), "status": m.get("status"),
                        "created": m.get("createdAt"), "seed": f(x.get("initialPrice")), "latest": f(x.get("latestPrice")),
                        "race": mp.get("race"), "party": mp.get("party"), "fv": f(mp.get("fair_value")),
                        "k_mid": f(mp.get("k_mid")), "p_mid": f(mp.get("p_mid")),
                        "kalshi": mp.get("kalshi_ticker"), "poly": mp.get("poly_token")})
EX = pd.DataFrame(ex_rows).set_index("xid")


def hourly_ext():
    """{xid: Series of outside fair value (mean of Kalshi mid and Polymarket price) as of each hour}"""
    kal, pol = load("ext_kalshi_1h.json", {}), load("ext_poly_1h.json", {})
    out = {}
    for xid, r in EX.iterrows():
        parts = []
        ks = kal.get(r["kalshi"] or "", [])
        if ks:
            pts = []
            for c in ks:
                b = f((c.get("yes_bid") or {}).get("close_dollars"))
                a = f((c.get("yes_ask") or {}).get("close_dollars"))
                mid = (a + b) / 2 if (a == a and b == b and 0 < a <= 1 and 0 <= b < 1 and a >= b) else f((c.get("price") or {}).get("close_dollars"))
                pts.append((c.get("end_period_ts"), mid))
            s = pd.Series({pd.Timestamp(t, unit="s", tz="UTC"): v for t, v in pts if t and v == v})
            if len(s):
                parts.append(s.sort_index().resample("1h").last().ffill())
        ps = pol.get(r["poly"] or "", [])
        if ps:
            s = pd.Series({pd.Timestamp(p["t"], unit="s", tz="UTC"): f(p["p"]) for p in ps if p.get("t")})
            if len(s):
                parts.append(s.sort_index().resample("1h").last().ffill())
        if parts:
            df = pd.concat(parts, axis=1, sort=True).ffill()
            out[xid] = df.mean(axis=1)
    return out


def hourly_sig():
    """{xid: DataFrame(close, volume, trades) indexed by the end of each hour}"""
    candles = load("candles_1h.json", {})
    out = {}
    for xid, cs in candles.items():
        if not cs:
            continue
        df = pd.DataFrame(cs)
        df["t"] = pd.to_datetime(df["time"], utc=True) + pd.Timedelta(hours=1)
        df = df.set_index("t").sort_index()
        out[xid] = df[["close", "volume", "tradeCount", "vwap"]].astype(float)
    return out


def load_trades():
    rows = []
    tdir = BASE / "trades"
    for p in sorted(tdir.glob("*.json")) if tdir.exists() else []:
        d = json.loads(p.read_text(encoding="utf-8"))
        for t in d.get("trades") or []:
            rows.append((d["exchangeId"], t.get("createdAt"), f(t.get("price")), f(t.get("size")), t.get("side"),
                         f(t.get("volume"))))
    df = pd.DataFrame(rows, columns=["xid", "t", "price", "size", "side", "volume"])
    if len(df):
        df["t"] = pd.to_datetime(df["t"], utc=True)
        df = df.sort_values("t").reset_index(drop=True)
    return df


# ----------------------------------------------------------------------------------------------- 1. leaderboards

def leaderboards():
    say("=" * 100)
    say("1. LEADERBOARD: who is winning, and how they trade")
    lb = load("leaderboards.json", {})
    totals = lb.get("_totals", {})
    res = {}
    for period in ("all", "7d", "1d"):
        rows = (lb.get(period) or {}).get("pnl") or []
        df = pd.DataFrame(rows)
        if not len(df):
            continue
        for c in ("pnl", "roi", "volume", "tradesCount", "winRate"):
            if c in df:
                df[c] = df[c].map(f)
        df["avg_trade"] = df["volume"] / df["tradesCount"].replace(0, np.nan)
        df["pnl_per_trade"] = df["pnl"] / df["tradesCount"].replace(0, np.nan)
        say("\n  Top by P&L, period %s (%s traders ranked in this period)" % (period, totals.get("%s/pnl" % period)))
        table(df, ["rank", "username", "pnl", "roi", "tradesCount", "volume", "avg_trade", "pnl_per_trade", "winRate"], 15,
              {"pnl": "{:,.0f}", "roi": "{:.1f}%", "volume": "{:,.0f}", "avg_trade": "{:,.0f}", "pnl_per_trade": "{:,.0f}",
               "winRate": "{:.0f}"})
        top = df.head(100)
        res[period] = {
            "ranked": totals.get("%s/pnl" % period),
            "top": df.head(25)[["rank", "username", "pnl", "roi", "tradesCount", "volume"]].to_dict("records"),
            "positive_in_top200": int((df["pnl"] > 0).sum()),
            "pnl_top10": float(df.head(10)["pnl"].sum()), "pnl_top100": float(top["pnl"].sum()),
            "median_roi_top100": float(top["roi"].median()), "median_trades_top100": float(top["tradesCount"].median()),
            "median_avg_trade_top100": float(top["avg_trade"].median()),
        }
        say("    top 100: P&L sum %s, median ROI %.1f%%, median trades %d, median trade size %s" % (
            "{:,.0f}".format(res[period]["pnl_top100"]), res[period]["median_roi_top100"],
            res[period]["median_trades_top100"], "{:,.0f}".format(res[period]["median_avg_trade_top100"])))
    # styles among the all-time top 100
    df = pd.DataFrame(((lb.get("all") or {}).get("pnl") or [])[:100])
    if len(df):
        for c in ("pnl", "roi", "volume", "tradesCount"):
            df[c] = df[c].map(f)
        df["style"] = pd.cut(df["tradesCount"], [-1, 500, 2000, 10000, 1e9],
                             labels=["<500 trades", "500-2k", "2k-10k", ">10k trades"])
        g = df.groupby("style", observed=False).agg(traders=("pnl", "size"), median_pnl=("pnl", "median"),
                                                    median_roi=("roi", "median"), median_volume=("volume", "median"))
        say("\n  All-time top 100 by number of trades:")
        say(g.to_string(float_format=lambda v: "{:,.1f}".format(v)))
        res["styles"] = g.reset_index().astype({"style": str}).to_dict("records")
        corr = df[["tradesCount", "roi"]].corr(method="spearman").iloc[0, 1]
        say("    rank correlation trades vs ROI: %.2f (negative = busier traders earn less per SUSQie traded)" % corr)
        res["corr_trades_roi"] = float(corr)
    sets = {p: set(r.get("username") for r in ((lb.get(p) or {}).get("pnl") or [])[:50]) for p in ("all", "7d", "1d")}
    if sets.get("all"):
        say("\n  Of the all-time top 50: %d are in this week's top 50, %d in today's top 50" % (
            len(sets["all"] & sets.get("7d", set())), len(sets["all"] & sets.get("1d", set()))))
        res["overlap_all_7d"], res["overlap_all_1d"] = len(sets["all"] & sets.get("7d", set())), len(sets["all"] & sets.get("1d", set()))
    OUT["leaderboard"] = res


# ----------------------------------------------------------------------------------------------- 2. convergence

def convergence(ext, sig):
    say("\n" + "=" * 100)
    say("2. PRICES: SIG markets were seeded at a price and drift toward Kalshi/Polymarket as people trade")
    ex = EX.copy()
    say("  seed prices: %s" % ex["seed"].round(3).value_counts().head(5).to_dict())
    ex["gap_seed"] = ex["seed"] - ex["fv"]
    ex["gap_now"] = ex["latest"] - ex["fv"]
    ex["closed"] = 1 - ex["gap_now"].abs() / ex["gap_seed"].abs().replace(0, np.nan)
    ok = ex.dropna(subset=["fv", "latest"])
    say("  %d markets with a fair value: seed gap |seed - FV| median %.3f, now |SIG last - FV| median %.3f, mean %.3f" % (
        len(ok), ok["gap_seed"].abs().median(), ok["gap_now"].abs().median(), ok["gap_now"].abs().mean()))
    for thr in (0.02, 0.05, 0.10):
        say("    markets still more than %.2f away from fair value: %d" % (thr, int((ok["gap_now"].abs() > thr).sum())))
    say("  share of the seed gap already closed: median %.0f%%" % (100 * ok["closed"].median()))
    # daily mean |SIG - outside| across markets
    rows = []
    for xid, df in sig.items():
        if xid not in ext:
            continue
        s = df["close"].reindex(df.index.union(ext[xid].index)).sort_index().ffill()
        e = ext[xid].reindex(s.index).ffill()
        g = (s - e).dropna()
        if len(g):
            rows.append(g.rename(xid))
    if rows:
        gaps = pd.concat(rows, axis=1, sort=True)
        daily = gaps.abs().resample("1D").mean()
        per_day = daily.mean(axis=1)
        say("\n  Average |SIG price - outside price| per day (markets with trades so far):")
        for d, v in per_day.items():
            say("    %s  %.3f  (%d markets)" % (d.date(), v, int(daily.loc[d].notna().sum())))
        OUT["gap_by_day"] = [{"day": str(d.date()), "gap": float(v)} for d, v in per_day.items()]
    biggest = ok.reindex(ok["gap_now"].abs().sort_values(ascending=False).index)
    say("\n  Still furthest from fair value:")
    table(biggest.reset_index(), ["title", "seed", "latest", "fv", "gap_now"], 15,
          {"seed": "{:.3f}", "latest": "{:.3f}", "fv": "{:.3f}", "gap_now": "{:+.3f}"})
    OUT["convergence"] = {"n": int(len(ok)), "median_gap_seed": float(ok["gap_seed"].abs().median()),
                          "median_gap_now": float(ok["gap_now"].abs().median()),
                          "median_closed": float(ok["closed"].median()),
                          "furthest": biggest.reset_index()[["title", "seed", "latest", "fv", "gap_now"]].head(25).to_dict("records")}
    return ok


# ----------------------------------------------------------------------------------------------- 3. volume

def volume(sig):
    say("\n" + "=" * 100)
    say("3. WHERE THE TRADING IS")
    if not sig:
        say("  (no candles)")
        return
    vol = pd.concat({x: d["volume"] for x, d in sig.items()}, axis=1, sort=True).fillna(0)
    cnt = pd.concat({x: d["tradeCount"] for x, d in sig.items()}, axis=1, sort=True).fillna(0)
    daily = vol.sum(axis=1).resample("1D").sum()
    dcnt = cnt.sum(axis=1).resample("1D").sum()
    say("  Volume (SUSQies) and trades per day:")
    for d in daily.index:
        say("    %s  %15s  %8d trades" % (d.date(), "{:,.0f}".format(daily[d]), dcnt[d]))
    hours = vol.sum(axis=1)
    hod = hours.groupby(hours.index.hour).sum()
    say("  busiest UTC hours: %s" % ", ".join("%02d:00 %.0f%%" % (h, 100 * v / hod.sum()) for h, v in hod.sort_values(ascending=False).head(6).items()))
    # candle index is the END of each hour, so hour h here = trades between h-1 and h
    recent = hours[hours.index >= hours.index.max() - pd.Timedelta(days=5)]
    by = recent.groupby([recent.index.date, recent.index.hour]).sum().unstack(fill_value=0)
    share = by.div(by.sum(axis=1), axis=0)
    say("  share of each day's volume in the hour ending at (UTC), last 5 days:")
    cols = [h for h in range(24) if h in share.columns]
    top_h = share[cols].mean().sort_values(ascending=False).head(6).index.tolist()
    for d, r in share.iterrows():
        say("    %s  %s" % (d, "  ".join("%02d:00 %4.0f%%" % (h, 100 * r[h]) for h in sorted(top_h))))
    tot = vol.sum().rename("volume").to_frame().join(EX[["title", "seed", "latest", "fv"]])
    tot["share"] = tot["volume"] / tot["volume"].sum()
    last24 = vol[vol.index >= vol.index.max() - pd.Timedelta(hours=24)].sum()
    tot["vol_24h"] = last24
    tot["abs_seed_gap"] = (tot["seed"] - tot["fv"]).abs()
    tot = tot.sort_values("volume", ascending=False)
    say("\n  Busiest markets (all time):")
    table(tot.reset_index(), ["title", "volume", "share", "vol_24h", "seed", "latest", "fv"], 15,
          {"volume": "{:,.0f}", "share": "{:.1%}", "vol_24h": "{:,.0f}", "seed": "{:.2f}", "latest": "{:.3f}", "fv": "{:.3f}"})
    c = tot[["volume", "abs_seed_gap"]].corr(method="spearman").iloc[0, 1]
    say("  rank correlation of a market's volume with how wrong its seed was: %.2f" % c)
    top10 = tot["share"].head(10).sum()
    say("  top 10 markets = %.0f%% of all volume" % (100 * top10))
    OUT["volume"] = {"daily": [{"day": str(d.date()), "volume": float(daily[d]), "trades": int(dcnt[d])} for d in daily.index],
                     "by_hour": {int(h): float(v) for h, v in hod.items()},
                     "top_markets": tot.reset_index().head(25)[["title", "volume", "share", "vol_24h", "seed", "latest", "fv"]].to_dict("records"),
                     "corr_volume_seedgap": float(c), "top10_share": float(top10)}


# ----------------------------------------------------------------------------------------------- 4. trades

def trades(ext):
    say("\n" + "=" * 100)
    say("4. TRADES: sizes, sides, and whether they were good trades against the outside price")
    tr = load_trades()
    if not len(tr):
        say("  (no trades downloaded yet)")
        return
    say("  %d trades, %s SUSQies notional, %s -> %s" % (len(tr), "{:,.0f}".format(tr["volume"].sum()), tr["t"].min(), tr["t"].max()))
    say("  sides: %s" % tr["side"].value_counts().to_dict())
    q = tr["volume"].quantile([0.5, 0.9, 0.99]).to_dict()
    say("  trade notional: median %s, 90th pct %s, 99th pct %s, max %s" % tuple("{:,.0f}".format(v) for v in (q[0.5], q[0.9], q[0.99], tr["volume"].max())))
    big = tr[tr["volume"] >= tr["volume"].quantile(0.99)]
    say("  top 1%% of trades carry %.0f%% of the volume" % (100 * big["volume"].sum() / tr["volume"].sum()))
    # outside fair value at the time of each trade
    fv_at = np.full(len(tr), np.nan)
    for xid, idx in tr.groupby("xid").groups.items():
        s = ext.get(xid)
        if s is None or not len(s):
            continue
        pos = s.index.as_unit("ns").searchsorted(pd.DatetimeIndex(tr.loc[idx, "t"]).as_unit("ns"), side="right") - 1
        fv_at[np.asarray(idx)] = np.where(pos >= 0, s.values[np.clip(pos, 0, len(s) - 1)], np.nan)
    tr["fv_at"] = fv_at
    yes = tr["side"].astype(str).str.upper().str.startswith("Y")
    # price impact: how much does the price move per trade (consecutive trades in the same market)
    tr["dp"] = tr.groupby("xid")["price"].diff()
    say("  average absolute price change between consecutive trades in a market: %.4f" % tr["dp"].abs().mean())
    # is 'side' the aggressor? buyers lift the price, sellers push it down
    side_dp = tr.groupby(yes.map({True: "YES", False: "NO"}))["dp"].mean().to_dict()
    say("  mean price change on YES-side trades %+.4f, on NO-side trades %+.4f (opposite signs would mean side = aggressor)" % (
        side_dp.get("YES", np.nan), side_dp.get("NO", np.nan)))
    # aggressor by the tick rule: a trade above the previous price in that market was a buy, below was a sell,
    # unchanged keeps the last direction (sweeps walk the ladder one way)
    tick = np.sign(tr["dp"]).replace(0, np.nan)
    tr["dir"] = tick.groupby(tr["xid"]).ffill()
    buy, sell = tr["dir"] > 0, tr["dir"] < 0
    tr["edge_if_taker"] = np.where(buy, tr["fv_at"] - tr["price"], np.where(sell, tr["price"] - tr["fv_at"], np.nan))
    tr["edge_value"] = tr["edge_if_taker"] * tr["size"]
    m = tr.dropna(subset=["edge_if_taker"])
    pos_share = (m["volume"] * (m["edge_if_taker"] > 0)).sum() / m["volume"].sum()
    say("  aggressor found by the tick rule for %.0f%% of volume; of that, %.0f%% was traded at a price better than outside fair value" % (
        100 * m["volume"].sum() / tr["volume"].sum(), 100 * pos_share))
    say("    value aggressors captured vs outside price: %s SUSQies (avg %.3f per contract)" % (
        "{:,.0f}".format(m["edge_value"].sum()), m["edge_value"].sum() / m["size"].sum()))
    daily = m.set_index("t").resample("1D").agg({"edge_value": "sum", "volume": "sum", "size": "sum"})
    daily["edge_per_contract"] = daily["edge_value"] / daily["size"].replace(0, np.nan)
    say("  by day: value captured by aggressors / per contract:")
    for d, r in daily.iterrows():
        say("    %s  %14s  %.3f" % (d.date(), "{:,.0f}".format(r["edge_value"]), r["edge_per_contract"]))
    good = m[m["edge_if_taker"] > 0.01]
    say("  aggressor trades 1c+ better than fair value: %s notional, %s SUSQies of value" % (
        "{:,.0f}".format(good["volume"].sum()), "{:,.0f}".format(good["edge_value"].sum())))
    # flow a market maker quoting around fair value could have taken: trades where the aggressor paid 1c+ over fair value
    bad = m[m["edge_if_taker"] < -0.01]
    bd = bad.set_index("t").resample("1D").agg({"volume": "sum", "size": "sum", "edge_value": "sum"})
    say("  trades where the aggressor paid 1c+ worse than outside fair value: %.0f%% of volume; by day (notional, avg loss/contract):" % (
        100 * bad["volume"].sum() / m["volume"].sum()))
    for d, r in bd.iterrows():
        say("    %s  %13s  %.3f" % (d.date(), "{:,.0f}".format(r["volume"]), -r["edge_value"] / r["size"] if r["size"] else np.nan))
    # bursts: trades in the same market less than 2 seconds apart (typical of bots sweeping a ladder)
    gap_s = tr.groupby("xid")["t"].diff().dt.total_seconds()
    say("  trades within 2 s of the previous trade in the same market: %.0f%%" % (100 * (gap_s < 2).mean()))
    recent = tr[tr["t"] >= tr["t"].max() - pd.Timedelta(days=2)]
    say("  last 48 h: %d trades, %s notional, median trade %s" % (len(recent), "{:,.0f}".format(recent["volume"].sum()),
                                                                   "{:,.0f}".format(recent["volume"].median())))
    # busiest single minutes: scheduled events (e.g. the market maker refreshing its ladders) show up as spikes
    per_min = tr.set_index("t").resample("1min").agg({"price": "size", "volume": "sum", "xid": "nunique"})
    per_min.columns = ["trades", "notional", "markets"]
    spikes = per_min.sort_values("trades", ascending=False).head(12)
    say("  busiest minutes (UTC): trades / notional / markets touched")
    for t_, r in spikes.iterrows():
        say("    %s  %6d  %12s  %4d" % (t_.strftime("%m-%d %H:%M"), r["trades"], "{:,.0f}".format(r["notional"]), r["markets"]))
    by_min = per_min["trades"].groupby([per_min.index.hour, per_min.index.minute]).mean().sort_values(ascending=False).head(6)
    say("  minutes of the day with the most trades on average: %s" % ", ".join(
        "%02d:%02d (%.0f/min)" % (h, mi, v) for (h, mi), v in by_min.items()))
    OUT["spikes"] = [{"t": t_.isoformat(), "trades": int(r["trades"]), "notional": float(r["notional"]), "markets": int(r["markets"])}
                     for t_, r in spikes.iterrows()]
    sizes = tr.groupby(pd.cut(tr["volume"], [0, 100, 1000, 10000, 100000, 1e12])).agg(
        trades=("price", "size"), volume=("volume", "sum"), edge=("edge_if_taker", "mean"))
    say("\n  by trade size (notional):")
    say(sizes.to_string(float_format=lambda v: "{:,.3f}".format(v)))
    OUT["bad_flow_daily"] = [{"day": str(d.date()), "volume": float(r["volume"]),
                              "loss_per_contract": None if not r["size"] else float(-r["edge_value"] / r["size"])} for d, r in bd.iterrows()]
    OUT["side_dp"] = {k: float(v) for k, v in side_dp.items()}
    OUT["trades"] = {"n": int(len(tr)), "notional": float(tr["volume"].sum()), "sides": tr["side"].value_counts().to_dict(),
                     "quantiles": {str(k): float(v) for k, v in q.items()}, "share_good_volume": float(pos_share),
                     "edge_value_total": float(m["edge_value"].sum()),
                     "daily": [{"day": str(d.date()), "edge_value": float(r["edge_value"]), "volume": float(r["volume"]),
                                "edge_per_contract": None if pd.isna(r["edge_per_contract"]) else float(r["edge_per_contract"])}
                               for d, r in daily.iterrows()],
                     "by_size": [{"bin": str(i), "trades": int(r["trades"]), "volume": float(r["volume"]),
                                  "edge": None if pd.isna(r["edge"]) else float(r["edge"])} for i, r in sizes.iterrows()]}
    return tr


# ----------------------------------------------------------------------------------------------- 5. books

def books():
    say("\n" + "=" * 100)
    say("5. THE MARKET MAKER'S ORDER BOOKS")
    bk = load("books.json", {})
    rows = []
    for mid, b in bk.items():
        for x in b.get("exchanges") or []:
            bids = sorted(((f(l["price"]), f(l["quantity"])) for l in x.get("bids") or []), reverse=True)
            asks = sorted((f(l["price"]), f(l["quantity"])) for l in x.get("asks") or [])
            xid = str(x.get("exchangeId"))
            fv = EX["fv"].get(xid, np.nan)
            bb, ba = (bids[0][0] if bids else np.nan), (asks[0][0] if asks else np.nan)
            steps = np.diff([p for p, _ in asks[:20]]) if len(asks) > 2 else []
            top = [q for _, q in bids[:10]] + [q for _, q in asks[:10]]
            mode = pd.Series(top).mode().iloc[0] if top else np.nan
            rows.append({"xid": xid, "title": EX["title"].get(xid), "bid": bb, "ask": ba, "spread": ba - bb,
                         "odd_levels": sum(1 for q in top if q != mode), "level_mode": mode,
                         "bid_levels": len(bids), "ask_levels": len(asks),
                         "qty_best_bid": bids[0][1] if bids else 0, "qty_best_ask": asks[0][1] if asks else 0,
                         "bid_qty_5c": sum(q for p, q in bids if p >= bb - 0.05), "ask_qty_5c": sum(q for p, q in asks if p <= ba + 0.05),
                         "ask_step": float(np.median(steps)) if len(steps) else np.nan,
                         "ask_qty_level": float(np.median([q for _, q in asks[:20]])) if asks else np.nan,
                         "fv": fv,
                         "ev_buy": sum((fv - p) * q for p, q in asks if fv - p > 0.02) if fv == fv else 0,
                         "ev_sell": sum((p - fv) * q for p, q in bids if p - fv > 0.02) if fv == fv else 0,
                         "cash_buy": sum(p * q for p, q in asks if fv - p > 0.02) if fv == fv else 0,
                         "cash_sell": sum((1 - p) * q for p, q in bids if p - fv > 0.02) if fv == fv else 0,
                         "overround": b.get("overround"), "arb_flag": b.get("hasArbitrageOpportunity")})
    df = pd.DataFrame(rows)
    if not len(df):
        say("  (no books)")
        return
    say("  %d books. Spread: median %.3f; levels per side: median %d bids / %d asks; ask ladder step median %.3f" % (
        len(df), df["spread"].median(), df["bid_levels"].median(), df["ask_levels"].median(), df["ask_step"].median()))
    say("  quantity per level (asks, top 20): median %s contracts; within 5c of best: median %s bid / %s ask" % (
        "{:,.0f}".format(df["ask_qty_level"].median()), "{:,.0f}".format(df["bid_qty_5c"].median()), "{:,.0f}".format(df["ask_qty_5c"].median())))
    df["ev"] = df["ev_buy"] + df["ev_sell"]
    df["cash"] = df["cash_buy"] + df["cash_sell"]
    df["ev_per_cash"] = df["ev"] / df["cash"].replace(0, np.nan)
    say("  value on offer past fair value (+2c margin), all markets: %s SUSQies, needing %s SUSQies of cash" % (
        "{:,.0f}".format(df["ev"].sum()), "{:,.0f}".format(df["cash"].sum())))
    say("  platform arbitrage flags: %d; overround median %s" % (int(df["arb_flag"].fillna(False).sum()), df["overround"].median()))
    say("  most common quantity per level: %s; levels (of the top 10 per side) with a different size, i.e. probably "
        "other traders' orders: median %d per book, %d books with 5+" % (
            df["level_mode"].value_counts().head(3).to_dict(), df["odd_levels"].median(), int((df["odd_levels"] >= 5).sum())))
    best = df.sort_values("ev_per_cash", ascending=False)
    say("\n  Best value per SUSQie of cash (taking everything past fair value + 2c):")
    table(best, ["title", "bid", "ask", "fv", "ev", "cash", "ev_per_cash"], 15,
          {"bid": "{:.3f}", "ask": "{:.3f}", "fv": "{:.3f}", "ev": "{:,.0f}", "cash": "{:,.0f}", "ev_per_cash": "{:.1%}"})
    OUT["books"] = {"n": int(len(df)), "median_spread": float(df["spread"].median()), "median_ask_step": float(df["ask_step"].median()),
                    "median_qty_level": float(df["ask_qty_level"].median()), "ev_total": float(df["ev"].sum()),
                    "cash_total": float(df["cash"].sum()),
                    "best": best.head(25)[["title", "bid", "ask", "fv", "ev", "cash", "ev_per_cash"]].to_dict("records")}
    return df


# ----------------------------------------------------------------------------------------------- 6. links

def links():
    say("\n" + "=" * 100)
    say("6. LINKS BETWEEN MARKETS (the engine's relationships) and price-constraint violations")
    rels = load("relationships.json", [])
    cons = load("constraints.json", {})
    types = pd.Series([r.get("type") for r in rels]).value_counts().to_dict() if rels else {}
    say("  %d relationships by type: %s" % (len(rels), types))
    for r in rels[:3]:
        say("    e.g. %s: %s" % (r.get("type"), (r.get("label") or r.get("reason") or "")[:120]))
    data = cons.get("data") or []
    say("  constraint checks: %d, violations: %s (computed %s)" % (len(data), cons.get("violationsCount"), cons.get("computedAt")))
    viol = sorted([c for c in data if f(c.get("violationAmount")) > 0], key=lambda c: -f(c.get("violationAmount")))
    for c in viol[:12]:
        obs = ", ".join("%s %s @%s" % ((o.get("marketTitle") or "")[:45], o.get("outcome") or "", o.get("price")) for o in (c.get("observedPrices") or [])[:3])
        fix = "; ".join("%s %s %s" % (t.get("action"), t.get("outcomeSide"), (t.get("marketTitle") or "")[:40]) for t in (c.get("suggestedCorrectiveTrades") or [])[:2])
        say("    %.3f %s | %s | fix: %s" % (f(c.get("violationAmount")), c.get("type"), obs, fix))
    # race level: the parties of one race are separate SIG markets; their prices should add up to about 1
    bk = load("books.json", {})
    best = {}
    for b in bk.values():
        for x in b.get("exchanges") or []:
            bids = [f(l["price"]) for l in x.get("bids") or []]
            asks = [f(l["price"]) for l in x.get("asks") or []]
            best[str(x.get("exchangeId"))] = (max(bids) if bids else np.nan, min(asks) if asks else np.nan)
    ex = EX.copy()
    ex["bid"] = [best.get(x, (np.nan, np.nan))[0] for x in ex.index]
    ex["ask"] = [best.get(x, (np.nan, np.nan))[1] for x in ex.index]
    g = ex.dropna(subset=["race"]).groupby("race").agg(n=("party", "size"), parties=("party", lambda s: "".join(sorted(str(v) for v in s))),
                                                      sum_ask=("ask", lambda s: s.sum(min_count=len(s))), sum_bid=("bid", lambda s: s.sum(min_count=len(s))),
                                                      sum_fv=("fv", "sum"))
    g = g[g["n"] >= 2]
    say("\n  Races with 2+ party markets on SIG: %d. Buying every party costs < 1 in %d; selling every party pays > 1 in %d." % (
        len(g), int((g["sum_ask"] < 1).sum()), int((g["sum_bid"] > 1).sum())))
    say("  sum of best asks: median %.3f, min %.3f; sum of best bids: median %.3f, max %.3f" % (
        g["sum_ask"].median(), g["sum_ask"].min(), g["sum_bid"].median(), g["sum_bid"].max()))
    # depth-aware: walk the ladders of every party in the race together while the combination still pays
    ladders = {}
    for b in bk.values():
        for x in b.get("exchanges") or []:
            ladders[str(x.get("exchangeId"))] = (
                sorted(([f(l["price"]), f(l["quantity"])] for l in x.get("bids") or []), key=lambda l: -l[0]),
                sorted(([f(l["price"]), f(l["quantity"])] for l in x.get("asks") or []), key=lambda l: l[0]))

    def sweep(xids, side, margin=0.005):
        """side 'sell': buy NO on every party while the YES bids add up to more than 1 (pays at least n-1, costs n - sum).
        side 'buy': buy YES on every party while the asks add up to less than 1 (pays 1 if one of them wins)."""
        books_ = [[l[:] for l in (ladders.get(x, ([], []))[0 if side == "sell" else 1])] for x in xids]
        if not all(books_):
            return 0.0, 0.0, 0.0
        sets = profit = cost = 0.0
        while all(books_):
            px = [bk_[0][0] for bk_ in books_]
            gain = (sum(px) - 1) if side == "sell" else (1 - sum(px))
            if gain <= margin:
                break
            q = min(bk_[0][1] for bk_ in books_)
            sets += q
            profit += gain * q
            cost += ((len(px) - sum(px)) if side == "sell" else sum(px)) * q
            for bk_ in books_:
                bk_[0][1] -= q
                if bk_[0][1] <= 1e-9:
                    bk_.pop(0)
        return sets, profit, cost

    arb = []
    for race, grp in ex.dropna(subset=["race"]).groupby("race"):
        if len(grp) < 2:
            continue
        other = 1 - grp["fv"].sum()  # chance that none of the listed parties wins
        for side in ("sell", "buy"):
            sets, profit, cost = sweep(list(grp.index), side)
            if sets:
                arb.append({"race": race, "parties": "".join(sorted(str(p) for p in grp["party"])), "side": side,
                            "sets": sets, "profit": profit, "cash": cost, "return": profit / cost if cost else np.nan,
                            "risk_other_wins": max(0.0, other) if side == "buy" else 0.0})
    A = pd.DataFrame(arb)
    if len(A):
        A = A.sort_values("profit", ascending=False)
        s, b_ = A[A["side"] == "sell"], A[A["side"] == "buy"]
        say("\n  Locked-in combinations inside SIG (no outside price needed), taking the whole ladder while it pays > 0.5c:")
        say("    buy NO on every party of a race (YES bids add to > 1, pays at least 1 per set): %d races, profit %s on %s cash (%.1f%%)" % (
            len(s), "{:,.0f}".format(s["profit"].sum()), "{:,.0f}".format(s["cash"].sum()),
            100 * s["profit"].sum() / s["cash"].sum() if len(s) and s["cash"].sum() else 0))
        say("    buy YES on every party (asks add to < 1; loses only if a third candidate wins): %d races, profit %s on %s cash" % (
            len(b_), "{:,.0f}".format(b_["profit"].sum()), "{:,.0f}".format(b_["cash"].sum())))
        table(A, ["race", "parties", "side", "sets", "profit", "cash", "return", "risk_other_wins"], 15,
              {"sets": "{:,.0f}", "profit": "{:,.0f}", "cash": "{:,.0f}", "return": "{:.1%}", "risk_other_wins": "{:.3f}"})
    OUT["links"] = {"relationships": len(rels), "types": types, "violations": cons.get("violationsCount"),
                    "top_violations": [{"amount": f(c.get("violationAmount")), "type": c.get("type"),
                                        "markets": [o.get("marketTitle") for o in (c.get("observedPrices") or [])][:4]} for c in viol[:15]],
                    "races": int(len(g)), "races_buy_all_below_1": int((g["sum_ask"] < 1).sum()),
                    "races_sell_all_above_1": int((g["sum_bid"] > 1).sum()),
                    "arbitrage": A.head(30).to_dict("records") if len(A) else []}


# ----------------------------------------------------------------------------------------------- 7. lead/lag

def lead_lag(ext, sig):
    say("\n" + "=" * 100)
    say("7. DOES SIG FOLLOW OUTSIDE PRICE MOVES?")
    pairs = []
    for xid, df in sig.items():
        e = ext.get(xid)
        if e is None:
            continue
        idx = pd.date_range(max(df.index.min(), e.index.min()), min(df.index.max(), e.index.max()), freq="1h")
        if len(idx) < 24:
            continue
        s = df["close"].reindex(df.index.union(idx)).sort_index().ffill().reindex(idx)
        ee = e.reindex(e.index.union(idx)).sort_index().ffill().reindex(idx)
        pairs.append(pd.DataFrame({"ds": s.diff(), "de": ee.diff()}))
    if not pairs:
        say("  (not enough overlapping data)")
        return
    res = {}
    for lag in range(-2, 7):
        num_ = sum((p["ds"] * p["de"].shift(lag)).sum() for p in pairs)
        den = np.sqrt(sum((p["ds"] ** 2).sum() for p in pairs) * sum((p["de"].shift(lag) ** 2).sum() for p in pairs))
        res[lag] = float(num_ / den) if den else np.nan
    say("  correlation of SIG's hourly change with the outside change k hours earlier:")
    say("    " + "  ".join("k=%+d: %.2f" % (k, v) for k, v in res.items()))
    big = []
    for p in pairs:
        hits = p[p["de"].abs() >= 0.03]
        for t in hits.index:
            nxt = p.loc[t:t + pd.Timedelta(hours=6), "ds"].sum()
            big.append((p.loc[t, "de"], p.loc[t, "ds"], nxt))
    if big:
        b = pd.DataFrame(big, columns=["outside", "sig_same_hour", "sig_next_6h"])
        same = (np.sign(b["outside"]) * b["sig_same_hour"]).mean() / b["outside"].abs().mean()
        six = (np.sign(b["outside"]) * b["sig_next_6h"]).mean() / b["outside"].abs().mean()
        say("  %d outside moves of 3c+ in an hour: SIG moved %.0f%% as much in the same hour, %.0f%% within 6 hours" % (
            len(b), 100 * same, 100 * six))
        res["big_moves"] = {"n": int(len(b)), "same_hour_share": float(same), "six_hours_share": float(six)}
    OUT["lead_lag"] = res


def main():
    say("data: %s" % BASE.resolve())
    meta = load("meta.json", {})
    say("collected %s -> %s, %s trades, errors %s" % (meta.get("startedAt"), meta.get("finishedAt"), meta.get("trades"), meta.get("errorCount")))
    ext, sig = hourly_ext(), hourly_sig()
    say("outside price history for %d markets, SIG candles for %d" % (len(ext), len(sig)))
    only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
    steps = [("leaderboard", leaderboards), ("convergence", lambda: convergence(ext, sig)), ("volume", lambda: volume(sig)),
             ("trades", lambda: trades(ext)), ("books", books), ("links", links), ("leadlag", lambda: lead_lag(ext, sig))]
    for name, step in steps:
        if only and name not in only:
            continue
        try:
            step()
        except Exception as e:  # noqa: BLE001 - one broken section shouldn't hide the rest
            import traceback
            say("  %s section failed: %r\n%s" % (name, e, traceback.format_exc()[-1500:]))
    (BASE / "summary.json").write_text(json.dumps(OUT, default=lambda o: None if (isinstance(o, float) and o != o) else str(o)), encoding="utf-8")
    say("\nsaved %s" % (BASE / "summary.json"))


if __name__ == "__main__":
    main()
