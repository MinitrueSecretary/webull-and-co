# wbtrader

An algorithmic trading program built on the [Webull OpenAPI](https://developer.webull.co.th/apis/docs/).

It fetches market data, runs strategies, and submits orders — with paper trading,
a backtester, pre-trade risk limits and a kill switch. One sample strategy ships
with it; adding your own is one file and one line of config.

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
uv run python main.py backtest -s sma_crossover --symbols AAPL --count 500
uv run python main.py backtest -s sma_crossover --symbols AAPL -r trades.csv   # + trade report
uv run python main.py run -s sma_crossover --symbols AAPL   # paper trading
```

Run `accounts` first. It exercises HMAC signing, the 2FA token flow, and response
parsing in one go, and prints the account id to put in `.env`.

> **Note on markets.** The SDK's category list has no `TH_STOCK`. A Webull
> Thailand account reaches the **US, Hong Kong, crypto and futures** markets
> through this API, not the Thai market. The default configuration targets US
> stocks and ETFs.

---

## How it fits together

```
   MarketDataFeed ──► TradingEngine ──► Strategy ──► RiskManager ──► Broker
   (polling|MQTT)          │            (signals)     (limits)      (paper|live)
                           │                                            │
                           └──────────── Portfolio ◄────── fills ───────┘
```

A **strategy** answers one question — *given this closed bar, what do I want to
happen?* — and returns `Signal` objects expressing intent. It never sizes
positions, generates order ids, checks limits, or builds API payloads. The
engine does all of that.

That separation is what makes the system testable and extensible: a strategy
runs unchanged in a backtest and in live trading, and can be unit-tested against
a list of synthetic bars with no network, no SDK and no account.

| Module | Responsibility |
|---|---|
| [`api/adapters.py`](src/wbtrader/api/adapters.py) | The **only** place that touches raw Webull JSON |
| [`api/client.py`](src/wbtrader/api/client.py) | The only other module importing `webull`; retries, error mapping |
| [`core/`](src/wbtrader/core/) | Enums, errors, models, config, logging; imports nothing else |
| [`data/`](src/wbtrader/data/) | Feeds: REST polling, MQTT streaming, historical loading |
| [`strategy/`](src/wbtrader/strategy/) | The `Strategy` contract, indicators, registry, sample |
| [`broker/`](src/wbtrader/broker/) | Execution: paper simulation and live orders |
| [`trading/engine.py`](src/wbtrader/trading/engine.py) | The trading loop |
| [`trading/risk.py`](src/wbtrader/trading/risk.py) | Pre-trade limits and the kill switch |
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
| `gross_pnl`, `total_commission`, `net_pnl`, `return_pct` | Result before/after costs; `return_pct` is net on entry value |
| `entry_commission`, `exit_commission` | Cost split; a partial close takes its share pro rata |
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
| `on_bar(bar, ctx)` | Per closed bar, in time order | Return signals; no I/O, no sleeping |
| `on_fill(fill, ctx)` | When one of your orders executes | Optional |
| `on_stop(ctx)` | At shutdown | Optional |
| `required_history` | Read at startup | Bars needed before you can signal |

Warm-up bars arrive through `on_start`, **not** `on_bar`. That is deliberate: a
strategy priming a 200-period average must not also fire 200 historical trades.

`ctx` is read-only — `equity`, `cash`, `position(symbol)`, `is_flat`,
`is_long`, `params`, `now`. A strategy that could mutate the portfolio would be
impossible to reproduce in a backtest.

Signals express intent, and the engine reconciles them against the current
position:

| Action | Meaning |
|---|---|
| `ENTER_LONG` | Hold `target_quantity` long |
| `ENTER_SHORT` | Hold `target_quantity` short |
| `EXIT` | Go flat |
| `SET_TARGET` | Hold exactly `target_quantity` (signed) |

Emitting `ENTER_LONG` for a position you already hold produces **no order** —
the engine sees no change is needed. Strategies can re-confirm their state
freely without churning orders.

Reusable indicators live in [`indicators.py`](src/wbtrader/strategy/indicators.py):
`SMA`, `EMA`, `RSI`, `CrossoverDetector`. All stream in O(1) per update.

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
```

Exposure limits only block orders that **increase** risk. Reducing or closing a
position is always permitted — otherwise a position that drifted over its cap
could never be unwound.

Breaching `max_daily_loss` trips the kill switch: open orders are cancelled,
positions optionally flattened, and the engine halts. It latches — restarting
the process is the deliberate act required to resume.

### 4. Backtesting

```bash
uv run python main.py backtest -s sma_crossover --symbols AAPL --timespan D --count 500
```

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
| `backtest -s NAME` | Replay history | No |
| `run -s NAME` | Trade (paper by default) | Only with `--live` |
| `flatten` | Cancel orders, close positions | **Yes** |

Useful overrides on `run` and `backtest`: `--symbols AAPL,MSFT`, `--feed
streaming`, `--mode live`, `--timespan M5`, `--config path/to.yaml`,
`--log-level DEBUG`.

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
overlapping poll windows never re-emit a bar.

**`streaming`** subscribes over MQTT and aggregates ticks into bars locally.
Lower latency, but needs a market data entitlement. Runs the SDK's blocking
client on a daemon thread and hands bars over a queue.

---

## Development

```bash
ruff check . --fix && ruff format .
mypy . --strict
pytest --cov=src
```

All three must pass. The suite is 226 tests and runs offline in under a second —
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
