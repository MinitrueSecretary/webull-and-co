# wbtrader architecture

How the files under `src/wbtrader/` relate, and what each one does.

## Package layout

```
src/wbtrader/
├── __init__.py            package docstring, __version__
├── cli.py                 Typer CLI: the user-facing entry point
│
├── core/                  foundation: imports nothing else from wbtrader
│   ├── enums.py           Side, OrderType, OrderStatus, SignalAction, Timespan, ...
│   ├── errors.py          exception hierarchy (WbTraderError and subclasses)
│   ├── models.py          typed domain models: Bar, Quote, Order, Position, ...
│   ├── config.py          WebullSettings (.env) and AppConfig (strategies.yaml)
│   └── logging_setup.py   console + rotating file logging
│
├── api/                   the only code that imports the `webull` SDK
│   ├── client.py          WebullClient: lazy SDK clients, retry/backoff, typed methods
│   └── adapters.py        raw Webull JSON -> core.models (parsing and unwrapping)
│
├── data/                  market data feeds (emit closed bars)
│   ├── feed.py            MarketDataFeed protocol + build_feed()
│   ├── polling.py         PollingFeed: REST polling
│   ├── streaming.py       StreamingFeed: MQTT ticks aggregated into bars
│   └── history.py         load_history(): paged historical bars for backtests
│
├── strategy/              what to trade (pure logic, no I/O)
│   ├── base.py            Strategy contract + StrategyContext (read-only view)
│   ├── indicators.py      SMA, EMA, RSI, CrossoverDetector
│   ├── registry.py        @register, auto-discovery, get_strategy()
│   └── sma_crossover.py   sample strategy
│
├── broker/                how orders get executed
│   ├── base.py            Broker protocol + build_broker()
│   ├── paper_broker.py    simulated fills
│   ├── webull_broker.py   live orders via api.client
│   └── serialise.py       OrderRequest -> Webull v3 payload, order ids, price rounding
│
└── trading/               orchestration and accounting
    ├── engine.py          TradingEngine: the per-bar loop
    ├── portfolio.py       positions, cash, realised/unrealised P&L
    ├── risk.py            pre-trade limits and the kill switch
    ├── backtest.py        ReplayFeed + run_backtest() + stats
    └── report.py          trade-by-trade CSV/JSON report from a backtest
```

## Dependency rules

Imports flow strictly downward; nothing imports upward.

```
cli ─► trading ─► strategy ─► (core)
  │       │
  │       ├─► broker ─► api ─► (core)
  │       └─► data   ─► api
  └─► api, core

(strategy and broker import only trading.portfolio, the ledger at the bottom of trading.)
```

| Layer | May import | Must not import |
|---|---|---|
| `core` | stdlib, pydantic | any other `wbtrader` package |
| `api` | `core`, `webull` SDK | `broker`, `data`, `strategy`, `trading` |
| `data` | `core`, `api` | `trading`, `strategy`, `broker` |
| `broker` | `core`, `api`, `trading.portfolio` | `trading.engine`, `strategy`, `data` |
| `strategy` | `core`, `trading.portfolio` (type-checking only) | `api`, `broker`, `data` |
| `trading` | everything below it | `cli` |

Two guarantees follow:

* **SDK isolation.** Only `api/client.py` and `api/adapters.py` import `webull`.
  A change in the vendor SDK touches those two files.
* **Strategy purity.** A strategy sees only `Bar`, `StrategyContext` and
  `Signal`. It runs identically in a backtest, paper trading and live trading.

## Runtime data flow

```
 Webull API ──► api.client ──► api.adapters ──► core.models.Bar
                                                     │
        data.feed (polling | streaming | replay) ◄───┘
                         │ closed bars
                         ▼
                 trading.engine ──► strategy.on_bar() ──► Signal(s)
                         │                                    │
                         │◄───────── sizing, order id ◄───────┘
                         ▼
                 trading.risk.check()   (limits, kill switch)
                         │ approved OrderRequest
                         ▼
                 broker (paper | webull)  ──► Fill(s)
                         │
                         ▼
                 trading.portfolio  ──► marks, P&L, equity ──► back to strategy context
```

Per bar the engine: marks the portfolio and lets the broker fill resting
orders; applies fills and notifies the strategy; re-checks the daily loss
limit; asks the strategy for signals; converts each signal to an order,
risk-checks it, and submits it.

## File reference

### `cli.py`
Commands: `version`, `strategies`, `accounts`, `quote`, `positions`,
`backtest`, `run`, `flatten`. Builds config, client, feed, broker and engine
and wires them together. `main.py` and the `wbtrader` console script both call
into it.

### `core/`
| File | Purpose |
|---|---|
| `enums.py` | Domain enums, decoupled from the SDK's own. |
| `errors.py` | `WbTraderError` root; `ConfigError`, `WebullAPIError`, `ParseError`, `OrderRejectedError`, `RiskLimitError`, `KillSwitchError`, `FeedError`, `StrategyNotFoundError`. |
| `models.py` | Frozen pydantic models shared by all layers; money is `Decimal`. |
| `config.py` | `WebullSettings` (credentials, region, endpoint from `.env`) and `AppConfig` sections (`execution`, `paper`, `data`, `risk`, `strategies`) loaded from `config/strategies.yaml`. |
| `logging_setup.py` | `configure_logging()`; sets up handlers before the SDK can install its own. |

### `api/`
| File | Purpose |
|---|---|
| `client.py` | `WebullClient`: builds SDK `ApiClient`/`TradeClient`/`DataClient` lazily, retries transient failures (408/425/429/5xx, transport errors) with exponential backoff, never retries other 4xx. Handles the 2FA token flow indirectly through the SDK. |
| `adapters.py` | `unwrap()` response envelopes and raise `WebullAPIError`; `parse_*` functions turn tolerant, loosely-shaped JSON into models, raising `ParseError` on schema surprises. |

### `data/`
| File | Purpose |
|---|---|
| `feed.py` | `MarketDataFeed` protocol (iterate closed bars) and `build_feed()` choosing polling vs streaming. |
| `polling.py` | Polls bars over REST on an interval, emitting only newly closed bars. |
| `streaming.py` | Subscribes to MQTT quotes; `_BarAggregator` builds bars from ticks. |
| `history.py` | Pages backwards through history to satisfy a requested bar count. |

### `strategy/`
| File | Purpose |
|---|---|
| `base.py` | `Strategy` ABC (`on_bar` plus optional `on_start`/`on_fill`/`on_stop`) and `StrategyContext` (equity, positions, `is_flat`/`is_long`). |
| `indicators.py` | Incremental indicators: O(1) update per bar. |
| `registry.py` | `@register('name')`; `discover()` imports every module in the package, so a new file is picked up automatically. |
| `sma_crossover.py` | Example long-only moving-average crossover. |

### `broker/`
| File | Purpose |
|---|---|
| `base.py` | `Broker` protocol and `build_broker()` picking paper or live from config and the `--live` flag. |
| `paper_broker.py` | Simulates fills with slippage and commission (percentage of value and/or per share); never touches the order API. |
| `webull_broker.py` | Previews, places, polls and cancels real orders through `WebullClient`. |
| `serialise.py` | Everything the v3 order API wants as strings; client order ids; marketable-limit pricing. |

### `trading/`
| File | Purpose |
|---|---|
| `engine.py` | `TradingEngine`: the loop above, plus signal handling and graceful shutdown. |
| `portfolio.py` | `Portfolio` ledger: fills in, positions/cash/equity/P&L out. |
| `risk.py` | `RiskManager`: position, exposure, order-size and daily-loss limits; kill switch. |
| `report.py` | `build_rows()` / `write_report()`: one row per round trip (plus still-open positions) with times, prices, gross/net P&L, commission, excursions and entry/exit reasons. |
| `backtest.py` | `ReplayFeed` over historical bars, `run_backtest()` using the real engine with `PaperBroker`, Sharpe/drawdown stats. |

## Where to add things

| Task | Where |
|---|---|
| New strategy | New file in `strategy/` using `@register`, plus a block in `config/strategies.yaml`. Nothing else changes. |
| New Webull endpoint | Method on `api/client.py`, parser in `api/adapters.py`, model in `core/models.py`. |
| New data source | New feed in `data/` implementing `MarketDataFeed`; select it in `build_feed()`. |
| New risk rule | `trading/risk.py`, with its limit in `core/config.py` `RiskConfig`. |

## Tests

`tests/` is flat and named after the module under test (for example
`test_risk.py` covers `trading/risk.py`). Shared fixtures are in
`tests/conftest.py`.
