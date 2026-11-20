# wbtrader architecture

How the files under `src/wbtrader/` relate, and what each one does.

## Package layout

```
src/wbtrader/
├── __init__.py            package docstring, __version__
├── cli.py                 Typer CLI: the user-facing entry point
│
├── core/                  foundation: imports nothing else from wbtrader
│   ├── enums.py           Side, OrderType, SignalAction, BrakeState, Timespan, ...
│   ├── errors.py          exception hierarchy (WbTraderError and subclasses)
│   ├── models.py          domain models: Bar, Signal, Order, Position, RiskState, ...
│   ├── config.py          WebullSettings (.env) and AppConfig (strategies.yaml)
│   └── logging_setup.py   console + rotating file logging
│
├── api/                   the only code that imports the `webull` SDK
│   ├── client.py          WebullClient: lazy SDK clients, retry/backoff, typed methods
│   └── adapters.py        raw Webull JSON -> core.models (parsing and unwrapping)
│
├── reference/             the trading universe: what exists, what sector, who was in what, when
│   ├── models.py          SymbolRecord, Membership, InstrumentKind (a leaf: imports only stdlib)
│   ├── symbols.py         canonical() ticker form (Yahoo style, BRK-B)
│   ├── config.py          universe.yaml: ETFs, sector labels, extras, exclusions
│   ├── sources.py         S&P 500 constituents from Wikipedia, with sanity checks
│   ├── refresh.py         reconcile a snapshot into the store; records joiners and leavers
│   ├── history.py         import historical membership from CSV
│   └── view.py            ReferenceData: point-in-time membership, sectors, @tag expansion
│
├── data/                  market data: live feeds, and the local historical store
│   ├── feed.py            MarketDataFeed + BatchingFeed protocols, group_by_timestamp()
│   ├── polling.py         PollingFeed: REST polling, one batch per timestamp
│   ├── streaming.py       StreamingFeed: MQTT ticks aggregated into bars
│   ├── history.py         load_history(): paged Webull bars (by count or since a date)
│   ├── records.py         CorporateEvent, SeriesMeta, Issue
│   ├── db.py              MarketDB: the SQLite store (bars, events, metadata, universe)
│   ├── yfinance_source.py batched Yahoo download, converted to an as-traded basis
│   ├── update.py          bulk + incremental update, freshness gate
│   ├── validate.py        hard failures (dropped) and soft findings (recorded)
│   ├── adjust.py          derive split-adjusted / total-return views from as-traded bars
│   ├── cache.py           store-first loading used by backtests
│   └── store.py           CSV read/write, kept for `data export`
│
├── strategy/              what to trade (pure logic, no I/O)
│   ├── base.py            Strategy contract + StrategyContext (read-only view)
│   ├── indicators.py      SMA, EMA, RSI, ATR, Highest/Lowest, ROC, Lag, RollingStdev, ...
│   ├── registry.py        @register, auto-discovery, get_strategy()
│   ├── sma_crossover.py   sample strategy
│   └── tfms.py            Trend-Filtered Momentum Swing (cross-sectional, daily)
│
├── broker/                how orders get executed
│   ├── base.py            Broker protocol + build_broker()
│   ├── paper_broker.py    simulated fills: gap-aware stops, DAY expiry, dividends
│   ├── webull_broker.py   live orders via api.client
│   └── serialise.py       OrderRequest -> Webull v3 payload, order ids, price rounding
│
└── trading/               orchestration and accounting
    ├── engine.py          TradingEngine: the per-batch loop
    ├── portfolio.py       positions, cash, dividends, realised/unrealised P&L
    ├── risk.py            pre-trade limits, portfolio-level entry checks, kill switch
    ├── sizing.py          risk-based position sizing
    ├── brake.py           drawdown brake (equity high-water-mark state machine)
    ├── stops.py           StopManager: protective stop orders
    ├── backtest.py        ReplayFeed + run_backtest() + stats
    ├── metrics.py         pure performance maths: CAGR, Sharpe, Sortino, drawdown, beta, ...
    ├── comparison.py      strategy vs SPY and 60/40, sub-periods, years: the report
    └── report.py          trade-by-trade CSV/JSON report from a backtest
```

Config files live in `config/`: `strategies.yaml` (execution, paper, data, risk,
sizing, strategies), `universe.yaml` (ETFs, extras, exclusions) and `tfms.yaml`
(a complete config for backtesting TFMS).

## Dependency rules

Imports flow downward; the one deliberate sideways link is described below.

```
cli ─► trading ─► strategy ─► (core)
  │       │
  │       ├─► broker ─► api ─► (core)
  │       ├─► data   ─► api, reference.models
  │       └─► reference.view ─► data.db
  └─► api, core, data, reference

(strategy and broker import only trading.portfolio, the ledger at the bottom of trading.)
```

| Layer | May import | Must not import |
|---|---|---|
| `core` | stdlib, pydantic | any other `wbtrader` package |
| `api` | `core`, `webull` SDK | `broker`, `data`, `strategy`, `trading`, `reference` |
| `reference.models`, `reference.__init__` | stdlib | anything in `wbtrader` (they are a leaf) |
| `data` | `core`, `api`, `reference.models` | `trading`, `strategy`, `broker` |
| `reference` (other modules) | `core`, `data.db`, `reference.models` | `trading`, `strategy`, `broker` |
| `broker` | `core`, `api`, `trading.portfolio` | `trading.engine`, `strategy`, `data` |
| `strategy` | `core`, `reference.models`; `trading.portfolio` and `reference.view` for type-checking only | `api`, `broker`, `data` |
| `trading` | everything below it | `cli` |

`data.db` stores the universe tables, so it imports the record types from
`reference.models`; `reference.view` and `reference.refresh` import `data.db` in
turn. That works because `reference.models` is a leaf with no `wbtrader` imports,
and `reference/__init__.py` is empty on purpose.

Two guarantees follow:

* **SDK isolation.** Only `api/client.py` and `api/adapters.py` import `webull`.
  A change in the vendor SDK touches those two files.
* **Strategy purity.** A strategy sees only `Bar`, `StrategyContext` and
  `Signal`. It runs identically in a backtest, paper trading and live trading.

## Runtime data flow

```
 Webull API ──► api.client ──► api.adapters ──► core.models.Bar ─┐
 Yahoo ──► data.update ──► data.db (SQLite) ──► data.cache ──────┤
                                                                  ▼
        data.feed (polling | streaming | replay) ──► batches: all bars sharing a timestamp
                         │
                         ▼
                 trading.engine.process_batch()
                         │  strategy.on_bars() ──► Signal(s)
                         │            ▲ ctx: equity, positions, stop_price,
                         │            │      risk_state, reference
                         ▼
        stops (SET_STOP/CANCEL_STOP)   entries/exits: sizing ► risk.check ► broker
                         │                                          │
                         ▼                                          ▼
                 trading.stops ─────────────► broker (paper | webull) ──► Fill(s)
                                                                          │
                 trading.portfolio ◄──────────────────────────────────────┘
                 (marks, dividends, P&L, equity ──► back to the strategy context)
```

### Per batch

A *batch* is every bar sharing one timestamp, so a strategy that ranks symbols
sees the whole cross-section at once. A feed that can say where a timestamp
ends yields batches itself (`BatchingFeed`); for any other feed the engine
groups the stream, which releases a timestamp only once the next begins.

For each batch the engine:

1. rolls the risk manager's per-day counters, using the **bar's** timestamp, so a
   backtest resets daily limits on simulated days rather than the wall clock;
2. for each bar: credits any dividend to the position held going into the
   ex-date, marks the portfolio, lets the broker fill resting orders against the
   bar, and applies the resulting fills;
3. reconciles protective stops with the new positions, retires finished entry
   records, and updates the drawdown brake from equity;
4. re-checks the daily loss limit, then calls `strategy.on_bars()` once;
5. handles each signal. `SET_STOP` / `CANCEL_STOP` go to the `StopManager`.
   Anything else is sized (if it carries `risk_per_share`), turned into an order,
   risk-checked (entries also get the portfolio-level checks), and submitted.

Fills are applied before signals are generated, so a strategy always sees the
position its previous order produced. `process_bar()` remains as a one-bar batch.

## Data layer

### What is stored

`data/market.db` (SQLite) holds **immutable facts**: as-traded OHLCV bars, plus
split and dividend events. Adjusted prices are never stored, because they are not
stable: a new dividend rescales every earlier adjusted price, so appending fresh
bars to an old download would silently mix two bases. Updates are append-only.

| Table | Contents |
|---|---|
| `bars` | as-traded OHLCV per `(source, symbol, timespan, ts)`; decimals stored as text |
| `splits`, `dividends` | events in as-traded terms, keyed by effective / ex-date |
| `series_meta` | first/last timestamp, bar count, `requested_from`, `fetched_at` |
| `data_issues` | soft findings from validation (jumps, gaps) |
| `universe_symbols`, `universe_membership`, `universe_snapshots` | the trading universe (schema v2) |

Daily-and-longer bars are keyed to their calendar date at 00:00 UTC, so bars from
different exchanges line up in a cross-section. Yahoo's already-split-adjusted
prices are converted back to as-traded using the splits in the same response.

### Price views (`data/adjust.py`)

| View | Meaning |
|---|---|
| `AS_TRADED` | what printed that day |
| `SPLIT_ADJUSTED` | divided by later splits. **Backtests use this.** Each `Bar` also carries `adj_factor` (total-return signals), `split_scale` (recover the traded price) and `dividend` (credited as cash) |
| `TOTAL_RETURN` | split- and dividend-adjusted into the prices; bars carry no adjustment fields, so dividends are never counted twice. Used for exports |

Backtests fill and size on split-adjusted prices; indicators that should measure
total return read `bar.adj_close` and the other `adj_*` properties. The
total-return view agrees with Yahoo's own adjusted close to within about 0.05%.

### Getting data in

* `data.update.update_symbols()` downloads in chunks of 50, fetching only from a
  few days before the newest stored bar (or from the requested start for a new
  symbol, or an earlier start than ever requested). One failing symbol or chunk
  does not stop the rest.
* Every download is validated first. Non-positive prices, inconsistent OHLC and
  negative volume are **dropped**; moves over 50% with no split, and trading days
  missing against SPY's calendar, are **stored and recorded**.
* `require_fresh()` fails a run if more than a set share of symbols lack the
  latest bar.
* A backtest's `--start` is the first date to *trade*: the CLI loads
  `required_history` bars before it (`warmup_start()`) and passes the date to
  `ReplayFeed` as `replay_start`, so the equity curve and statistics begin there.
* `data.cache.load_bars()` is store-first. A request is *covered* once the store
  has been asked for data from at least that start date (so a late-listed ticker
  is not re-downloaded every run), or holds at least `count` bars. It does not
  check freshness: a backtest should not change because the market moved. Use
  `data update` to refresh. Webull bars are stored under their own `source` and
  carry no events, so every view is identical for them.

### Reference data (`reference/`)

* S&P 500 membership comes from Wikipedia (`sources.py`), which fails loudly if
  the table changes shape. Joiners start on their "date added"; a symbol that has
  vanished since the previous refresh has its membership **closed**, so removals
  accumulate from the first refresh onward. A historical-membership CSV can be
  imported to fill in the past.
* ETFs, sector labels, manual extras and exclusions are in `config/universe.yaml`.
  Every instrument has a sector; broad and international ETFs get pseudo-sectors
  (`Broad Market`, `International`, `Fixed Income`, `Commodities`) so the
  per-sector cap still applies to them. Leveraged and inverse funds are barred.
* `ReferenceData` is read-only and point-in-time: `is_member(symbol, date, tag)`,
  `members(date)`, `symbols_ever(tags)` (what to download, since a backtest needs
  names that have since left), `sector_of()`, and `expand()` for `@sp500`-style
  entries in a strategy's symbol list.
* Date gating removes look-ahead on additions, but not survivorship: names
  removed before the first refresh are absent unless history is imported.

## Execution and risk

### Orders and stops

* `Signal` can carry `stop_price`, `time_in_force` and `risk_per_share`;
  `SignalAction` adds `SET_STOP` and `CANCEL_STOP`.
* `trading/stops.py` keeps at most one GTC sell stop per held symbol, sized to
  the position. It is **validated rather than risk-checked**: the symbol must be
  held long, the price positive and below the last price, and a stop **never moves
  down**. Stops bypass the generic risk limits and do not count toward
  `max_open_orders`, because a limit that blocks a stop update would leave a
  position unprotected.
* Stops follow the position: cancelled when flat, re-sized when it changes, and
  cancelled after an accepted full exit. Resting stops at the broker are adopted
  on start-up. `ctx.stop_price(symbol)` lets a strategy trail.
* `PaperBroker`: a bar that opens through a stop fills at the **open**; a sell stop
  never sells more than is held; `DAY` orders get one bar to fill then expire;
  `GTC` orders rest; dividends are credited before a bar's fills.

### Sizing and portfolio-level risk

* `sizing.py`: an entry with `risk_per_share` and no quantity is sized as
  `floor(equity x risk% / R)`, capped by `max_position_pct` and by cash **less the
  cost of entries submitted but not yet filled** (so several entries in one batch
  cannot each spend the same cash), and skipped below `min_position_value`. An explicit `target_quantity` is used as given.
* `risk.py` still checks notional, order count and daily loss on every order.
  Orders that **open a position** also get an `EntryContext` and are checked
  against: the drawdown brake, a duplicate working entry, `max_positions`,
  `max_per_sector` (a symbol with no sector is blocked), and `max_heat_pct`.
  Heat is open risk from the last price down to the stop, so a trailed stop frees
  capacity. Exits and stop changes are never blocked by these.
* `brake.py`: NORMAL, REDUCED (lower risk per trade, lower position cap) and
  NO_ENTRIES as drawdown from the equity peak deepens, with hysteresis on the way
  back. `cooldown_bars` steps a halted, flat account down to REDUCED so it cannot
  stay locked out forever.
* `ctx.risk_state` exposes free slots, heat and brake state to strategies.

## File reference

### `cli.py`
Commands: `version`, `strategies`, `accounts`, `quote`, `positions`, `fetch`,
`backtest`, `run`, `flatten`; `data` group: `update`, `status`, `validate`,
`export`; `universe` group: `refresh`, `show`, `symbols`, `import-history`,
`status`. Builds config, client, feed, broker and engine and wires them
together. `main.py` and the `wbtrader` console script both call into it.

`backtest` loads the universe if one is stored, expands `@tag` entries in the
symbol list, and for lists over 12 symbols skips (and reports) symbols that
cannot be loaded instead of aborting.

### `core/`
| File | Purpose |
|---|---|
| `enums.py` | Domain enums, decoupled from the SDK's own. |
| `errors.py` | `WbTraderError` root; `ConfigError`, `WebullAPIError`, `ParseError`, `OrderRejectedError`, `RiskLimitError`, `KillSwitchError`, `FeedError`, `StrategyNotFoundError`, `DataQualityError`. |
| `models.py` | Domain models shared by all layers (dataclasses, mostly frozen); money is `Decimal`. `Bar` carries `adj_factor`, `split_scale`, `dividend`. |
| `config.py` | `WebullSettings` (credentials, region, endpoint from `.env`) and `AppConfig` sections (`execution`, `paper`, `data`, `risk`, `sizing`, `strategies`) loaded from `config/strategies.yaml`. |
| `logging_setup.py` | `configure_logging()`; sets up handlers before the SDK can install its own. |

### `api/`
| File | Purpose |
|---|---|
| `client.py` | `WebullClient`: builds SDK `ApiClient`/`TradeClient`/`DataClient` lazily, retries transient failures (408/425/429/5xx, transport errors) with exponential backoff, never retries other 4xx, and converts SDK exceptions into `WebullAPIError`. Handles the 2FA token flow indirectly through the SDK. |
| `adapters.py` | `unwrap()` response envelopes and raise `WebullAPIError`; `parse_*` functions turn tolerant, loosely-shaped JSON into models, raising `ParseError` on schema surprises. |

### `data/`
| File | Purpose |
|---|---|
| `feed.py` | `MarketDataFeed` and `BatchingFeed` protocols, `group_by_timestamp()`, `build_feed()`. |
| `polling.py` | Polls bars over REST on an interval, emitting only newly closed bars, one batch per timestamp. |
| `streaming.py` | Subscribes to MQTT quotes; `_BarAggregator` builds bars from ticks. |
| `history.py` | Pages backwards through Webull history by bar count or back to a date (`end_time` is epoch milliseconds). |
| `records.py` | `CorporateEvent`, `SeriesMeta`, `Issue`. |
| `db.py` | `MarketDB`: schema, upserts and reads for bars, events, metadata, issues and the universe. Refuses a database written by a newer schema. |
| `yfinance_source.py` | `fetch_yahoo_batch()` and `frame_to_series()`: batched download, un-split to as-traded. |
| `update.py` | `update_symbols()`, `stale_symbols()`, `require_fresh()`. |
| `validate.py` | `split_hard_failures()` and `soft_findings()`. |
| `adjust.py` | `PriceView`, `adjustment_factors()`, `apply_view()`. |
| `cache.py` | `load_bars()` / `load_bars_multi()` / `read_series()`: store-first loading, with `DataSource` for the fallback; `warmup_start()` works out how far before a start date to load. |
| `store.py` | CSV read/write, used by `data export`. |

### `reference/`
| File | Purpose |
|---|---|
| `models.py` | `SymbolRecord`, `Membership` (with `covers(day)`), `InstrumentKind`, `UNKNOWN_START`. |
| `symbols.py` | `canonical()`, `venue_symbol()` (Webull's class-share format is not yet verified). |
| `config.py` | `UniverseConfig` and `load_universe_config()`. |
| `sources.py` | `parse_sp500_html()` and `fetch_sp500()`. |
| `refresh.py` | `refresh_universe()`: reconcile a snapshot and the config into the store. |
| `history.py` | `import_membership_csv()`. |
| `view.py` | `ReferenceData`. |

### `strategy/`
| File | Purpose |
|---|---|
| `base.py` | `Strategy` (`on_bar` per symbol, or `on_bars` for the whole cross-section, plus `on_start`/`on_fill`/`on_stop`) and `StrategyContext` (equity, positions, `stop_price`, `risk_state`, `reference`). |
| `indicators.py` | Incremental indicators: O(1) update per bar. `ATR` takes a whole candle; the rest take one value. |
| `registry.py` | `@register('name')`; `discover()` imports every module in the package, so a new file is picked up automatically. |
| `sma_crossover.py` | Example long-only moving-average crossover. |
| `tfms.py` | `TrendMomentumSwing` and `TfmsParams`. Signals use `adj_close`; stops, sizing and limit prices use raw split-adjusted prices. Per-symbol `_State` holds the streaming indicators; `exit_reason()` is a pure function of a position and today's readings. Version 1 omits the earnings rule, cash parking, defensive rotation and T+1 cash. |

### `broker/`
| File | Purpose |
|---|---|
| `base.py` | `Broker` protocol and `build_broker()` picking paper or live from config and the `--live` flag. |
| `paper_broker.py` | Simulates fills with slippage and commission; gap-aware stops, DAY expiry, dividend crediting; never touches the order API. |
| `webull_broker.py` | Previews, places, polls and cancels real orders through `WebullClient`. |
| `serialise.py` | Everything the v3 order API wants as strings; client order ids; marketable-limit pricing. |

### `trading/`
| File | Purpose |
|---|---|
| `engine.py` | `TradingEngine`: the per-batch loop, signal handling, entry tracking and graceful shutdown. |
| `portfolio.py` | `Portfolio` ledger: fills and dividends in, positions/cash/equity/P&L out. |
| `risk.py` | `RiskManager`: order and exposure limits, daily-loss kill switch, and the portfolio-level entry checks via `EntryContext`. |
| `sizing.py` | `size_position()`. |
| `brake.py` | `DrawdownBrake`. |
| `stops.py` | `StopManager`. |
| `report.py` | `build_rows()` / `write_report()`: one row per round trip (plus still-open positions) with times, prices, gross/net P&L, dividends, commission, excursions and entry/exit reasons. |
| `metrics.py` | Pure functions over `(timestamp, value)` series: returns, calendar-span CAGR, risk-free-adjusted Sharpe and Sortino, drawdown depth and duration, Calmar, beta and correlation, constant-mix blending, yearly and windowed slices, exposure and turnover. |
| `comparison.py` | `build_comparison()` / `format_comparison()`: the strategy next to SPY and a 60/40 SPY/IEF mix, with sub-period and per-year tables. The CLI fetches SPY, IEF and `^IRX` through the store. |
| `backtest.py` | `ReplayFeed` (batches by timestamp; warm-up by bar count or, with `replay_start`, by date, so a late-listed symbol simply has none), `run_backtest()` using the real engine with `PaperBroker`; the equity curve is sampled once per timestamp, so annualised stats do not scale with the number of symbols. |

## Where to add things

| Task | Where |
|---|---|
| New strategy | New file in `strategy/` using `@register`, plus a block in `config/strategies.yaml`. Nothing else changes. A cross-sectional strategy overrides `on_bars`. |
| New Webull endpoint | Method on `api/client.py`, parser in `api/adapters.py`, model in `core/models.py`. |
| New live data source | New feed in `data/` implementing `MarketDataFeed` (and `BatchingFeed` if it knows where a timestamp ends); select it in `build_feed()`. |
| New historical data source | A fetcher returning as-traded bars plus events (see `yfinance_source.py`), used by `data/update.py`; store it under its own `source`. |
| New risk rule | `trading/risk.py`, with its limit in `core/config.py` `RiskConfig`. Portfolio-level entry rules go in `RiskManager._check_entry`. |
| New indicator | `strategy/indicators.py`, with a test in `tests/test_indicators.py`. |
| New ETF or sector label | `config/universe.yaml`, then `wbtrader universe refresh`. |
| New universe source | `reference/sources.py` plus a reconcile step in `reference/refresh.py`. |

## Inspecting the data

`wbtrader data status` and `wbtrader universe status` summarise what is stored.
For ad-hoc queries, open `data/market.db` with `sqlite3`. Timestamps are epoch
seconds (`datetime(ts, 'unixepoch')`), prices are text (`CAST(close AS REAL)` to
sort numerically), and the stored prices are **as-traded**, so older prices will
not match a chart until the splits are applied. `wbtrader data export SYMBOL
--view ...` writes any view to CSV.

## Tests

`tests/` is flat and mostly named after the module under test (for example
`test_risk.py` covers `trading/risk.py`); a few files cover a feature that spans
modules (`test_batches.py`, `test_stops.py`, `test_sizing_and_risk.py`,
`test_dividends.py`). Shared fixtures and builders, including `fake_fetcher` for
the Yahoo downloader, are in `tests/conftest.py`. Everything runs offline.
