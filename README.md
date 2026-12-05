# SIG Predictions Cup trading bot

I built this Python bot for the 2026 Susquehanna Predictions Cup. It compared US election contracts on the tournament exchange with Kalshi and Polymarket order books, then sized and submitted orders in the tournament. The tournament account ranked **197th of 1,969** with **+27.7% across 847 trades** in the reported standings, with seven positions still awaiting settlement. This was simulated money, not a live investment return.

**Start here:** [one worked trade](https://github.com/ajarne/prediction-market-replay) shows why a 96.2-cent reference price and a 91.5-cent tournament ask were interesting. For the implementation, follow [market matching](matching.py) → [fair values](fair_value.py) → [correlated scenarios and sizing](sizing.py) → [order planning and execution](trader.py).

## Run the offline exchange tests

No tournament account, credentials, or live market data are needed. The tests use fake venues to exercise the actual trading code: what happens when cash runs low, a quote goes stale, or an order submission times out.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tests/test_trader.py
```

The networked tools below document how the bot ran during the competition. The tournament is over; the offline suite is the reproducible entry point. The repository includes the strategy and execution code, not credentials, account snapshots, or the organizer's API notes.

## Repository map

| File | What it does |
| --- | --- |
| `trader.py` | The trading engine: fair values, SIG prices, 10% Kelly sizing, orders, news reaction (on its own thread, so a slow SIG never delays it). **Practice mode unless `--live`.** |
| `monitor.py` | Read-only health report on the server: `python3 monitor.py [minutes]`. |
| `feeds.py` | Live order books: Polymarket WebSocket and Kalshi polling every 3 s, used by `trader.py`. |
| `sizing.py` | Simulated elections (national swing) and the fractional-Kelly optimiser used by `trader.py`. |
| `tests/test_trader.py` | Offline tests (fake venues and a fake SIG exchange): `python3 tests/test_trader.py`. |
| `sig_discover.py` | Read-only snapshot of the SIG tournament (markets, books, account). Also the shared SIG client. |
| `venues.py` | Kalshi and Polymarket clients: market discovery and order books. |
| `matching.py` | Matches each SIG market to its Kalshi / Polymarket market (state, office, district, party). |
| `fair_value.py` | Depth-weighted fair value per matched market. Writes `data/fair_values_<time>.csv` and `data/mapping.json`. |
| `sig_status.py` | Read-only status: balance, smart score, leaderboard, biggest gaps. |
| `net_check.py` | Which data routes work from this machine, and how fast. |
| `research/` | Data collection and analysis behind the strategy (leaders, gaps, Kelly simulations). |
| `server/` | Optional first-boot template, S3 file sync, and systemd service. The bucket must be supplied through `SIGBOT_BUCKET`. |

## Tournament deployment notes

The original deployment loaded its local settings separately. Do not commit `.env` or `sig_config.json`.

On the server (Ubuntu, managed through AWS Systems Manager, no open ports):

```
sigbot pull                         # settings files from S3
sigbot run 'git pull --ff-only'     # latest code from this repo
sigbot run 'python3 fair_value.py'  # refresh data/mapping.json (SIG <-> Kalshi/Polymarket)
sigbot run 'python3 trader.py --once --plan-only'   # one look at what the trader would do
sudo systemctl start sigbot-trader  # practice trader every 20 s (server/sigbot-trader.service)
cat ~/sig-bot/data/trader/status.txt
sigbot push data/<file>             # copy a result to the S3 bucket (out/files/)
```

The trader's mode comes from `/etc/default/sigbot-trader` (`TRADER_ARGS=--live`, `--dry-run`, or empty for practice).
Money: the core portfolio is 80%, the opportunity pot (news + SIG-only dips) 20% (`--reserve`, `--news-reserve`
keeps part of it for election night). The core may spend any cash the pot isn't owed, so money from its own sales
is reused at once.

Swaps: when there is nothing left to buy with, every cycle compares what selling each holding gives up (fair value
over SIG's bid) with what the best bets on offer return (fair value over SIG's price). A holding that gives up at
least 3 points less (`--swap-margin`) two cycles in a row is sold at SIG's bid if the Kelly sizing agrees: selling it
and putting the money into the best bets must add at least 3% of that money in expectation and improve the
risk-adjusted value. The buys follow next cycle; pot money stays in the pot. At most 15k per cycle and 40k a day;
a market sold isn't bought back, and a position bought isn't swapped out, for 6 hours. `--no-swaps` turns it off. The server runs `--swap-margin 0.04` (4 points) since Oct 19 12:49 Madrid: most 3-point swaps were marginal (3.0-3.6% expected) and cost SIG's spread on the leaderboard until the results. `python3 trader.py --cancel-all` cancels every open order; creating `data/trader/STOP` stops the trader
(and cancels open orders when live).

Lending (`--lending off|watch|on`, default `watch`): SIG can link markets at most one of which wins (a race's
parties) and lend back at once the guaranteed payout of a basket of them (NO on every party pays at least n - 1
whoever wins). As of Oct 19 it links nothing in this tournament (`GET /relationships` is empty, advance 0).
- `watch` reads every 10 min whether SIG links markets and lends, logs any change (`LENDING:` lines) and shows in
  the status file how many baskets cost less than they surely pay. It trades nothing and changes nothing the core
  does; only what SIG may have lent on its own (it can, when a buy needs it) comes off the equity.
- `on` acts as soon as SIG links markets: up to 3 small baskets (at most 200 each, `--lending-trial`) show whether
  SIG lends on them; if a filled basket gets nothing lent on it, baskets stop (watching goes on). If SIG lends, it
  completes holdings into baskets first (NO on the other party of a pair where we hold NO) while the leg's fair
  value minus its price plus 5% of the money it frees is positive (`--lending-capital-value`), then buys baskets at
  least 1c a basket below their payout (`--lending-min-margin`), with all-or-none multi-leg orders: up to 4 orders a
  cycle, 20k each, until what SIG has lent reaches the equity (`--lending-max-owed 1.0`). What SIG would still lend
  counts as cash for the core and the pot; what it has lent is owed out of the payouts and comes off the equity. The
  part of a holding in a basket SIG lent on is never sold on its own. An unexpected reply or an error pauses lending
  until a restart; an unanswered order holds all trading 110 s. Limits: completions only for two-party pairs; a
  basket in a race SIG hasn't resolved by Nov 4 17:00 UTC is closed out at its 5-hour average price, which can be a
  little below the payout it was bought for.
- To switch: set `TRADER_ARGS=--live --news-reserve 0 --lending on` in `/etc/default/sigbot-trader` and restart.
