# wbtrader

An algorithmic trading program built on the [Webull OpenAPI](https://developer.webull.co.th/apis/docs/).

It fetches market data, runs strategies, and submits orders — with paper trading,
a backtester, pre-trade risk limits and a kill switch. A local historical data
store, a universe of index constituents and ETFs, protective stops and
risk-based position sizing support strategies that rank many symbols at once.
One sample strategy ships with it; adding your own is one file and one line of
config.

**Paper mode is the default. Real orders require three separate deliberate acts.**

---

## Quick start

```bash
uv venv && source .venv/bin/activate
uv sync

cp .env.example .env        # then fill in your app key and secret
```

Credentials come from your regional Webull API management portal
(`https://www.webull.co.th/open-api-management` for Thailand). Set
`WEBULL_REGION_ID` to match the account that issued them.

```bash
uv run python main.py strategies              # what's registered
uv run python main.py accounts                # read-only: verify auth works
uv run python main.py quote AAPL              # read-only: snapshot + recent bars
uv run python main.py backtest -s sma_crossover --symbols AAPL --count 500    # Webull history
uv run python main.py backtest -s sma_crossover --symbols AAPL -r trades.csv   # + trade report
uv run python main.py run -s sma_crossover --symbols AAPL   # paper trading
```

Backtests can also run entirely from a local data store, with no credentials:

```bash
uv run python main.py universe refresh                    # S&P 500 + the ETFs in config/universe.yaml
uv run python main.py universe symbols --tag etf > etfs.txt
uv run python main.py data update --symbols-file etfs.txt --start 2005-01-01   # bulk download from Yahoo
uv run python main.py backtest -s sma_crossover --symbols SPY,QQQ --source yfinance --start 2015-01-01
```

See [Historical data and the universe](#historical-data-and-the-universe).

Run `accounts` first. It exercises HMAC signing, the 2FA token flow, and response
parsing in one go, and prints the account id to put in `.env`.

> **Note on markets.** The SDK's category list has no `TH_STOCK`. A Webull
> Thailand account reaches the **US, Hong Kong, crypto and futures** markets
> through this API, not the Thai market. The default configuration targets US
> stocks and ETFs.

---

## How it fits together

```
   Feed / data store ──► TradingEngine ──► Strategy ──► sizing ──► RiskManager ──► Broker
   (batches of bars)           │           (signals)    + stops     (limits)     (paper|live)
                               │                                                     │
                               └─────────────── Portfolio ◄───────── fills ──────────┘
```

A **strategy** answers one question — *given these closed bars, what do I want
to happen?* — and returns `Signal` objects expressing intent. It never sizes
positions, generates order ids, checks limits, or builds API payloads. The
engine does all of that. Bars arrive in **batches**: every bar sharing a
timestamp, so a strategy can rank all its symbols against each other.

That separation is what makes the system testable and extensible: a strategy
runs unchanged in a backtest and in live trading, and can be unit-tested against
a list of synthetic bars with no network, no SDK and no account.

| Module | Responsibility |
|---|---|
| [`api/adapters.py`](src/wbtrader/api/adapters.py) | The **only** place that touches raw Webull JSON |
| [`api/client.py`](src/wbtrader/api/client.py) | The only other module importing `webull`; retries, error mapping |
| [`core/`](src/wbtrader/core/) | Enums, errors, models, config, logging; imports nothing else |
| [`data/`](src/wbtrader/data/) | Live feeds (polling, MQTT) and the local historical store (SQLite, Yahoo download, adjusted views, validation) |
| [`reference/`](src/wbtrader/reference/) | The universe: S&P 500 membership over time, ETFs, sectors |
| [`strategy/`](src/wbtrader/strategy/) | The `Strategy` contract, indicators, registry, sample |
| [`broker/`](src/wbtrader/broker/) | Execution: paper simulation and live orders |
| [`trading/engine.py`](src/wbtrader/trading/engine.py) | The trading loop |
| [`trading/risk.py`](src/wbtrader/trading/risk.py) | Pre-trade limits, portfolio-level entry checks, the kill switch |
| [`trading/sizing.py`](src/wbtrader/trading/sizing.py), [`stops.py`](src/wbtrader/trading/stops.py), [`brake.py`](src/wbtrader/trading/brake.py) | Risk-based sizing, protective stops, the drawdown brake |
| [`trading/backtest.py`](src/wbtrader/trading/backtest.py) | Replay through the *same* engine |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full package map, import rules and data flow.

### Trade report

`backtest --report trades.csv` (or `.json`) writes one row per round trip, plus
any position still open at the end (`status=OPEN`, valued at its last price):

| Column | Meaning |
|---|---|
| `symbol`, `direction`, `quantity` | What was traded (`LONG`/`SHORT`) |
| `opened_at`, `closed_at`, `holding_hours` | Timing |
| `entry_price`, `exit_price`, `entry_value` | Prices and cost of the position |
| `gross_pnl`, `dividends`, `total_commission`, `net_pnl`, `return_pct` | Price move, dividends received, costs; `net_pnl` is price move plus dividends minus commission, and `return_pct` is net on entry value |
| `entry_commission`, `exit_commission` | Cost split; a partial close takes its share pro rata (dividends are split the same way) |
| `max_favourable_pct`, `max_adverse_pct` | Best gain and worst drawdown while the trade was open (from bar closes, so intrabar extremes are not captured) |
| `cumulative_net_pnl` | Running net P&L in closing order |
| `entry_reason`, `exit_reason` | The strategy's `Signal.reason` for each leg |

---

## Writing your own strategy

Three steps. No other file changes.

**1. Create `src/wbtrader/strategy/my_strategy.py`:**

```python
"""My strategy: buy when RSI is oversold, exit when it recovers."""

from decimal import ROUND_DOWN, Decimal

from wbtrader.core.enums import SignalAction
from wbtrader.core.models import Bar, Signal
from wbtrader.strategy.base import Strategy, StrategyContext
from wbtrader.strategy.indicators import RSI
from wbtrader.strategy.registry import register


@register('rsi_reversion')
class RsiReversion(Strategy):
    """Buys oversold conditions and exits on recovery."""

    def __init__(self, period: int = 14, oversold: float = 30.0, name: str | None = None) -> None:
        super().__init__(name)
        self._rsi: dict[str, RSI] = {}
        self._period = period
        self._oversold = oversold

    @property
    def required_history(self) -> int:
        return self._period + 1

    def on_bar(self, bar: Bar, ctx: StrategyContext) -> list[Signal]:
        rsi = self._rsi.setdefault(bar.symbol, RSI(self._period))
        value = rsi.update(float(bar.close))
        if value is None:
            return []

        if value < self._oversold and ctx.is_flat(bar.symbol):
            budget = ctx.equity * Decimal('0.1')
            return [
                Signal(
                    symbol=bar.symbol,
                    action=SignalAction.ENTER_LONG,
                    target_quantity=(budget / bar.close).to_integral_value(rounding=ROUND_DOWN),
                    reason=f'RSI {value:.1f} below {self._oversold}',
                )
            ]

        if value > 50.0 and ctx.is_long(bar.symbol):
            return [
                Signal(
                    symbol=bar.symbol, action=SignalAction.EXIT, reason=f'RSI {value:.1f} recovered'
                )
            ]

        return []
```

**2. Add a block to `config/strategies.yaml`:**

```yaml
strategies:
  my_run:
    strategy: rsi_reversion
    symbols: [AAPL, MSFT]
    params:
      period: 14
      oversold: 25
```

**3. Run it:**

```bash
uv run python main.py backtest -s my_run --count 500
uv run python main.py run -s my_run
```

### The contract

| Hook | When | Must |
|---|---|---|
| `on_start(ctx, history)` | Once, before live bars | Prime indicators from `history` |
| `on_bar(bar, ctx)` | Per closed bar of one symbol, in time order | Return signals; no I/O, no sleeping. Override this for per-symbol logic |
| `on_bars(bars, ctx)` | Once per timestamp, with every symbol's bar | Override this instead to rank or compare symbols. The default calls `on_bar` for each bar. A symbol missing from `bars` had no bar then |
| `on_fill(fill, ctx)` | When one of your orders executes (including a stop) | Optional |
| `on_stop(ctx)` | At shutdown | Optional |
| `required_history` | Read at startup | Bars needed before you can signal |

Warm-up bars arrive through `on_start`, **not** `on_bar`. That is deliberate: a
strategy priming a 200-period average must not also fire 200 historical trades.

`ctx` is read-only — `equity`, `cash`, `position(symbol)`, `is_flat`,
`is_long`, `params`, `now`, plus `stop_price(symbol)` (the protective stop
resting on a symbol), `risk_state` (free position slots, open-risk heat, drawdown
brake state) and `reference` (sectors and point-in-time universe membership). A
strategy that could mutate the portfolio would be impossible to reproduce in a
backtest.

Bars carry `adj_close` (and `adj_open`/`adj_high`/`adj_low`): prices adjusted
for later dividends, for indicators that should measure total return. `close`
is what the broker fills against.

Signals express intent, and the engine reconciles them against the current
position:

| Action | Meaning |
|---|---|
| `ENTER_LONG` | Hold `target_quantity` long |
| `ENTER_SHORT` | Hold `target_quantity` short |
| `EXIT` | Go flat |
| `SET_TARGET` | Hold exactly `target_quantity` (signed) |
| `SET_STOP` | Place or raise the protective stop at `stop_price` on a long position |
| `CANCEL_STOP` | Remove the protective stop |

An entry with no `target_quantity` but a `risk_per_share` (the distance to your
intended stop) is **sized by the engine**: `floor(equity x risk% / risk_per_share)`,
capped by the position limit and cash, and skipped if too small. `Signal` also
takes `time_in_force` (`DAY` by default).

Stops are managed by the engine, not the strategy. A stop never moves down,
must sit below the last price, and follows the position: re-sized when it
changes, cancelled when it closes. Stops bypass the generic risk limits, since a
limit that blocked a stop update would leave a position unprotected.

Emitting `ENTER_LONG` for a position you already hold produces **no order** —
the engine sees no change is needed. Strategies can re-confirm their state
freely without churning orders.

Reusable indicators live in [`indicators.py`](src/wbtrader/strategy/indicators.py):
`SMA`, `EMA`, `RSI`, `ATR`, `Highest`, `Lowest`, `Lag`, `ROC`, `RollingStdev`,
`HistoricalVolatility`, `RollingMedian`, `CrossoverDetector`. All stream with
cheap updates and no pandas. `ATR` takes a whole candle (`high, low, close`); the
rest take one value. To test a breakout against the *prior* N bars, read
`Highest.value` before updating it with today's close.

---

## The sample strategy

[`sma_crossover.py`](src/wbtrader/strategy/sma_crossover.py) — long-only moving
average crossover:

- fast SMA crosses **above** slow SMA and flat → enter long
- fast SMA crosses **below** slow SMA and long → exit to flat

| Parameter | Default | Meaning |
|---|---|---|
| `fast_period` | 10 | Bars in the fast average |
| `slow_period` | 30 | Bars in the slow average |
| `position_size_pct` | 0.10 | Fraction of equity per position |

Position size rounds **down** to whole shares — rounding up can request more
than the cash on hand and get the order rejected.

---

## The TFMS strategy

[`tfms.py`](src/wbtrader/strategy/tfms.py) implements the Trend-Filtered Momentum
Swing design in [docs/STRATEGY_TREND_MOMENTUM_SWING.md](docs/STRATEGY_TREND_MOMENTUM_SWING.md)
for daily bars: it ranks a liquid universe by volatility-adjusted momentum, buys
leaders in a clean uptrend on a pullback or breakout, sizes each trade by
volatility, and exits on a stop, a trend break, weekly rank decay or a time stop.
SPY trend and market breadth gate new entries.

```bash
uv run python main.py universe refresh
uv run python main.py universe symbols --tag sp500 --tag etf --tag extra > universe.txt
uv run python main.py data update --symbols-file universe.txt --start 2004-01-01   # ~3 minutes
uv run python main.py backtest -s tfms --config config/tfms.yaml --source yfinance \
    --start 2015-01-01 -r tfms_trades.csv
```

[`config/tfms.yaml`](config/tfms.yaml) is a complete config for it, with the
portfolio-level limits from the design doc. A backtest over the full S&P 500 plus
ETFs takes about a minute and about 2 GB of memory.

**This is version 1, and a first result is a smoke test of the plumbing, not
evidence about the strategy.** Not yet implemented: the earnings rule, parking
idle cash in short Treasuries (so cash earns nothing, which is a large drag when
only a third of equity is invested), rotation into defensive ETFs in a
risk-off regime, T+1 settled-cash tracking, and splitting results by market
regime or by entry setup. Results before the mid-2010s are also flattered
by survivorship bias (see [The universe](#the-universe)). Weekly rank decay runs
on Fridays, so a week whose Friday is a market holiday skips its review.

Parameters are in `TfmsParams` and settable under `params:` in the config; an
unknown name is rejected rather than ignored.

---

## Safety

Four independent layers, all on by default.

### 1. Paper mode

`PaperBroker` simulates fills and never calls the order API. Reaching the live
broker needs **all three** of:

```yaml
execution:
  mode: live        # 1. config
```
```bash
uv run python main.py run -s sma_crossover --live   # 2. explicit flag
# 3. an interactive confirmation prompt (skip with --yes)
```

Any one missing and you get the paper broker, with a warning.

Fill simulation avoids look-ahead bias: an order submitted in response to a
closed bar fills against the **next** bar, never the one that triggered it.
Filling at the triggering bar's close is the most common way a backtest
flatters itself.

Other fill rules: a bar that **opens through a stop** fills at the open, not the
stop price, so gap risk shows up in results; a sell stop never sells more than is
held; `DAY` orders get one bar to fill and then expire, while `GTC` orders (such
as stops) rest; and dividends are paid to whoever held going into the ex-date.

### 2. `preview_order` pre-check

Every live order calls `preview_order` before `place_order`, surfacing
buying-power and margin rejections before anything is submitted. Disable with
`execution.preview: false` if the round trip costs more than the safety is worth.

### 3. Risk limits and kill switch

Every order is checked before it leaves the process. Set any limit to `null` to
disable it.

```yaml
risk:
  max_order_notional: 5000       # value of a single order
  max_position_notional: 10000   # exposure to any one symbol
  max_gross_exposure: 50000      # total exposure
  max_open_orders: 5             # working orders at once
  max_orders_per_day: 100
  max_daily_loss: 1000           # kill switch
  flatten_on_kill: true
  allowed_symbols: []            # empty = any symbol in the run

  # Portfolio-level limits, applied to entries only. Off unless set.
  max_positions: 8               # held plus entries still working
  max_heat_pct: 5                # open risk to stops, percent of equity
  max_per_sector: 2              # needs sector data; a symbol with no sector is blocked
  drawdown_brake:                # steps risk down as equity falls from its peak
    reduce_at: 10                #   drawdown %: smaller risk, fewer positions
    halt_entries_at: 15          #   drawdown %: no new entries
    restore_below: 7             #   drawdown % needed to return to normal
    reduced_risk_pct: 0.40
    reduced_max_positions: 5
    cooldown_bars: 20            #   unlock a halted, flat account after this many bars

sizing:                          # for entries that give risk_per_share
  risk_per_trade_pct: 0.75
  max_position_pct: 20
  min_position_value: 500
```

Exposure limits only block orders that **increase** risk. Reducing or closing a
position is always permitted — otherwise a position that drifted over its cap
could never be unwound.

Breaching `max_daily_loss` trips the kill switch: open orders are cancelled,
positions optionally flattened, and the engine halts. It latches — restarting
the process is the deliberate act required to resume.

Daily counters (`max_daily_loss`, `max_orders_per_day`) reset on the **bar's**
date, so a backtest applies them per simulated day. The defaults above are sized
for small runs: a backtest over a broad universe will hit them quickly, so raise
them or set them to `null` there.

The drawdown brake tracks the equity high-water mark. Past `reduce_at` it cuts
risk per trade and the position cap; past `halt_entries_at` it blocks new
entries. Drawdown must fall below `restore_below` to return to normal, so it does
not flap around one threshold. The strategy doc's rule never lifts a halt on a
flat account, since only trading can recover equity, so `cooldown_bars` steps it
down to the reduced state after a while.

### 4. Backtesting

```bash
uv run python main.py backtest -s sma_crossover --symbols AAPL --timespan D --count 500
uv run python main.py backtest -s sma_crossover --symbols SPY,QQQ --source yfinance --start 2015-01-01
```

| Option | Meaning |
|---|---|
| `--count N` | Latest N bars per symbol (default 500) |
| `--start YYYY-MM-DD` | First date to **trade**; overrides `--count`. Earlier bars are loaded automatically as warm-up for the strategy's lookbacks (its `required_history`), so statistics start on that date |
| `--source webull\|yfinance` | Where to download from when the store does not already cover the request (default `webull`) |
| `--data-dir PATH` | Folder holding `market.db` (default `data`) |
| `--refresh` | Ignore what is stored and download again |
| `--compare` / `--no-compare` | Print the benchmark comparison (default on, needs `--source yfinance`) |
| `--risk-free TICKER` | Risk-free yield series, in percent (default `^IRX`, the 13-week bill) |
| `-r FILE` | Write the trade-by-trade report |

Backtests are **store-first**: if the local store already covers the request,
nothing is downloaded and no credentials are needed. A request counts as covered
once the store has been asked for data from that start date, so a ticker that
listed later is not re-downloaded on every run. Freshness is deliberately not
checked — a backtest should not change because the market moved; use
`data update` to refresh.

A symbol list can use tokens such as `@sp500` or `@etf`, which expand to every
symbol ever in that group. For lists over 12 symbols, symbols that cannot be
loaded are skipped and reported instead of aborting the run.

After the summary, a **comparison report** sets the strategy beside SPY buy-and-hold
and a 60/40 SPY/IEF mix (rebalanced every period): total return, CAGR, volatility,
Sharpe and Sortino on returns in excess of the risk-free rate, maximum drawdown and
its longest duration, Calmar, average exposure, annual turnover, beta to and
correlation with SPY, the doc's sub-periods, and a return for each calendar year.
SPY, IEF and the risk-free series are fetched into the store if missing.

Backtests fill and size on split-adjusted prices and credit dividends as cash, so
income from bond funds shows up. Dividend cash is **not reinvested** unless the
strategy does so.

The report format (figures here are illustrative, not from a real run):

```
Backtest results
──────────────────────────────────────────────
Starting equity                     100,000.00
Ending equity                          ...
Total return                             ...%
Annualised return                        ...%
Max drawdown                             ...%
Sharpe ratio                             ...
──────────────────────────────────────────────
Closed trades                            ...
Wins / losses                          ... / ...
Win rate                                 ...%
Commission paid                          ...
Dividends received                       ...
```

The backtester is **not** a parallel implementation. It builds a feed of
historical bars and hands it to the same `TradingEngine`. Strategy, warm-up,
sizing, risk checks and fill accounting are all the code that runs live, so a
result here is evidence about the real system.

---

## Commands

| Command | Purpose | Touches money |
|---|---|---|
| `strategies` | List registered strategies | No |
| `accounts` | Accounts, balances, positions | No |
| `quote SYMBOLS` | Snapshot and recent bars | No |
| `positions` | Open positions | No |
| `fetch SYMBOLS` | Download bars into the store (Yahoo by default) | No |
| `backtest -s NAME` | Replay history | No |
| `run -s NAME` | Trade (paper by default) | Only with `--live` |
| `flatten` | Cancel orders, close positions | **Yes** |
| `data update` | Bulk or incremental download of bars, splits and dividends | No |
| `data status` | What is stored: coverage, age, events, findings | No |
| `data validate` | Re-check stored series for bad bars, jumps and gaps | No |
| `data export SYMBOL -o FILE` | Write one series to CSV (`--view as_traded\|split_adjusted\|total_return`) | No |
| `universe refresh` | Update S&P 500 membership and apply `config/universe.yaml` | No |
| `universe show`, `symbols`, `status` | Inspect the universe; list tickers; compare with stored data | No |
| `universe import-history FILE` | Import historical membership from CSV | No |

Useful overrides on `run` and `backtest`: `--symbols AAPL,MSFT`, `--feed
streaming`, `--mode live`, `--timespan M5`, `--config path/to.yaml`,
`--log-level DEBUG`.

---

## Historical data and the universe

### The store

Historical bars live in a local SQLite file, `data/market.db` (git-ignored). It
holds **as-traded** prices plus split and dividend events, and never stores
adjusted prices: a new dividend rescales every earlier adjusted price, so
appending fresh bars to an old download would mix two bases. Adjusted views are
derived when read.

| View | Use |
|---|---|
| `as_traded` | What printed that day |
| `split_adjusted` | What backtests fill and size on; bars also carry `adj_close` and the day's `dividend` |
| `total_return` | Split- and dividend-adjusted; for exports and charts. Agrees with Yahoo's adjusted close to within about 0.05% |

```bash
uv run python main.py data update --symbols SPY,NVDA --start 2005-01-01
uv run python main.py data update --symbols-file syms.txt    # one ticker per line, # comments
uv run python main.py data status                            # coverage, age, splits, dividends, findings
uv run python main.py data validate
uv run python main.py data export NVDA --view as_traded -o nvda.csv
```

`data update` downloads in chunks of 50, and fetches only what is new for symbols
already stored. Downloads are validated: bars with non-positive prices or
inconsistent OHLC are dropped, while a move over 50% with no split, or trading
days missing against SPY's calendar, are stored and flagged. Yahoo limits
intraday history (about 7 days at 1m, 60 days at 5m–30m, 730 days at 60m).

To look at the data directly, open the file with `sqlite3 data/market.db`.
Timestamps are epoch seconds (`datetime(ts, 'unixepoch')`), prices are text
(`CAST(close AS REAL)` to sort numerically), and stored prices are as-traded, so
older prices will not match a chart until the splits are applied.

### The universe

```bash
uv run python main.py universe refresh                  # S&P 500 from Wikipedia + config/universe.yaml
uv run python main.py universe show --on 2008-01-01     # members on a date, by sector
uv run python main.py universe symbols --tag sp500 > sp500.txt
uv run python main.py universe status                   # members with no price data yet
```

- **S&P 500** membership is read from Wikipedia. A joiner counts from its "date
  added"; a symbol that has disappeared since the previous refresh has its
  membership closed. Refreshing regularly therefore builds a true point-in-time
  record of removals from the first refresh onward.
- **ETFs, sector labels, extra stocks and exclusions** are in
  [`config/universe.yaml`](config/universe.yaml). Every instrument has a sector;
  broad and international ETFs get pseudo-sectors (`Broad Market`,
  `International`, `Fixed Income`, `Commodities`) so the per-sector cap still
  applies to them. Leveraged and inverse funds are barred. The Nasdaq-100
  extras in that file are a draft to review, since that index could not be read
  automatically.
- **Survivorship bias.** Gating on "date added" removes look-ahead on additions,
  but names removed before your first refresh are absent. Until historical
  membership is imported (`universe import-history FILE`, columns
  `symbol,start,end[,sector,name]`), results from earlier years flatter the
  strategy.

---

## Market data feeds

Both implement the same interface, so switching transport changes no strategy code.

```yaml
data:
  feed: polling          # or: streaming
  timespan: M5
  poll_interval_seconds: 30
  warmup_bars: 200
```

**`polling`** (default) calls the bars endpoint on an interval. Needs no
streaming entitlement and is easy to debug. A bar is withheld until its interval
has elapsed, and the last-emitted timestamp per symbol is tracked, so
overlapping poll windows never re-emit a bar. Each poll round yields one batch
per timestamp, so a strategy using `on_bars` sees a complete cross-section.

**`streaming`** subscribes over MQTT and aggregates ticks into bars locally.
Lower latency, but needs a market data entitlement. Runs the SDK's blocking
client on a daemon thread and hands bars over a queue. It cannot say when a
timestamp is complete, so a cross-sectional strategy on this feed acts on each
timestamp only once the next one arrives (the engine logs a warning).

---

## Development

```bash
ruff check . --fix && ruff format .
mypy . --strict
pytest --cov=src
```

All three must pass. The suite is 506 tests and runs offline in about a second —
no network, no credentials, no SDK calls.

The Webull SDK ships no type stubs, which is why `adapters.py` exists: it takes
`requests.Response` objects and returns frozen dataclasses. Everything above it
is fully typed with no `Any`.

### Known unknowns

Webull does not publish complete response schemas. Field names in `adapters.py`
are best-effort, matched against several candidate spellings each (`camelCase`
and `snake_case`, short aliases, nested and flat layouts). If parsing looks
wrong against your account, run:

```bash
uv run python main.py quote AAPL --log-level DEBUG
```

and correct the key lists in `adapters.py`. Because all parsing is confined to
that one module, it is a one-line fix rather than a refactor.

Two further things have not been checked against a live account: the stop-price
field names Webull returns for open orders (used to re-adopt resting stops after
a restart), and Webull's spelling of class-share tickers such as `BRK-B`. Test
stops with a very small position in paper mode first.

---

## Security

- `.env` and `conf/token.txt` are gitignored. **Never commit them.**
- The app secret never appears in logs; `WebullSettings.redacted()` masks it.
- The 2FA token is cached under `conf/` by default; override with
  `WEBULL_OPENAPI_TOKEN_DIR`.

---

## Disclaimer

This software is provided as-is for educational and research purposes. Automated
trading carries substantial risk of financial loss. Backtested results do not
predict future performance. Test thoroughly in paper mode, start with the
smallest position sizes your account permits, and never trade money you cannot
afford to lose. You are responsible for all orders this program places on your
behalf.
