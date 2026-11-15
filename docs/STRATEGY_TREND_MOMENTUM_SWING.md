# Strategy design: Trend-Filtered Momentum Swing (TFMS)

Status: **design only, not yet backtested.** Every parameter below is a starting
point to validate, not a tuned value. Nothing here is investment advice.

| Constraint | Choice |
|---|---|
| Universe | US stocks and ETFs |
| Direction | Long only (cash or defensive ETFs when not long equities) |
| Horizon | Swing: hold days to weeks; signals on **daily bars** after the close |
| Style | Cross-sectional momentum + absolute trend filter |
| Account | Under $25k, cash or small margin; **no intraday round trips by design** |
| Risk target | Max drawdown ~20%; 5–8 concurrent positions |
| Data | Free EOD data (Yahoo/Stooq/EDGAR/Wikipedia) or the Webull OpenAPI |

---

## 1. Idea in one paragraph

Stocks and ETFs that have outperformed over the last 3–12 months tend to keep
outperforming over the next weeks (cross-sectional momentum), and the effect is
strongest — and its crashes rarest — when the broad market is itself in an
uptrend. TFMS ranks a liquid universe by volatility-adjusted momentum, only buys
the leaders that are in a clean uptrend, enters them on a short pullback or
breakout rather than chasing, sizes every trade by its volatility so each one
risks the same fraction of equity, and gets out on a volatility stop, a trend
break, or when the name stops being a leader. When the market regime turns
down, it stops buying stocks and rotates the idle cash into short Treasuries or
the strongest defensive ETF.

---

## 2. Universe

Rebuilt monthly; filtered daily.

**Candidates (~150–200 symbols)**

- Stocks: S&P 500 ∪ Nasdaq-100 constituents (free lists on Wikipedia).
- ETFs (fixed list): broad (SPY, QQQ, IWM, MDY), the 11 sector SPDRs (XLK, XLF,
  XLV, XLE, XLI, XLY, XLP, XLU, XLB, XLRE, XLC), a few thematic/industry ETFs
  with deep liquidity (SMH, XBI, ITB, KRE), international (EFA, EEM).
- Defensive set, used only by the regime overlay (section 4): SGOV or BIL,
  SHY, IEF, TLT, GLD.

**Daily eligibility filters** (all must pass)

| Filter | Rule | Why |
|---|---|---|
| Price | close ≥ $10 | Avoids penny-stock spreads and gaps |
| Liquidity | 50-day median dollar volume ≥ $25M | Fills at the open with negligible impact for a <$25k account |
| History | ≥ 260 trading days of bars | Needed by the 12-month lookback |
| Instrument | No leveraged/inverse ETFs, ETNs, SPACs, ADRs with OTC primary listing | Path-dependent decay and data quirks |
| Gap screen | No single-day move > 15% in the last 90 days | Momentum from one news gap is unreliable (and gaps through stops) |
| Earnings | No scheduled earnings in the next 3 trading days (stocks only) | Avoid overnight binary events on entry |

---

## 3. Signals

All indicators use **split- and dividend-adjusted** daily closes. Orders use
**unadjusted** current prices.

### 3.1 Momentum score (ranking)

For each eligible symbol on day *t*:

```
r_12_1 = close[t-21] / close[t-252] - 1      # 12-month return, skipping the last month
r_6_1  = close[t-21] / close[t-126] - 1      # 6-month return, skipping the last month
r_3    = close[t]    / close[t-63]  - 1      # 3-month return
vol    = stdev(daily log returns, 63d) * sqrt(252)

raw    = 0.4 * r_12_1 + 0.4 * r_6_1 + 0.2 * r_3
score  = raw / max(vol, 0.10)                # risk-adjusted; floor stops low-vol ETFs dominating
```

Skipping the most recent month avoids the well-documented short-term reversal
effect. Rank all eligible symbols by `score` → percentile `pct_rank`.

### 3.2 Trend qualification (absolute)

A symbol is a **leader** if all hold:

1. `pct_rank ≥ 0.90` (top decile of the universe), and `raw > 0`.
2. `close > SMA(50) > SMA(200)`, and `SMA(200)` is higher than 20 days ago.
3. `close ≥ 0.75 × 252-day high` (within 25% of its 52-week high).

### 3.3 Entry setups

A leader is bought only when one of these fires (checked at the close; order
placed for the next open):

| Setup | Rule | Character |
|---|---|---|
| **A. Pullback** | Close has been ≤ EMA(10) on at least 2 of the last 5 days, close today > EMA(10), and RSI(3) was < 30 within the last 5 days | Buys a rest inside the trend; better reward/risk |
| **B. Breakout** | Close > highest close of the prior 20 days, and today's volume > 1.2 × 50-day average volume | Catches leaders that never pull back |

If more leaders trigger than open slots, take the highest `score` first. Setup A
is the primary; B can be disabled during validation to see whether it adds
value after costs.

### 3.4 Exits (first one to trigger wins)

| Exit | Rule | Order |
|---|---|---|
| Initial stop | `entry − 2.5 × ATR(20)` | GTC stop placed the day **after** entry (see §6) |
| Trailing stop | Once the position is ≥ +1R, trail at `highest close since entry − 3 × ATR(20)`; never lowered | Stop order, re-placed daily after the close |
| Trend break | Close < SMA(50) | Market-on-open next day |
| Rank decay | At the weekly review, `pct_rank < 0.70` (hysteresis vs the 0.90 entry bar) | Market-on-open Monday |
| Time stop | 15 trading days held and still < +0.5R | Market-on-open |
| Pre-earnings | Earnings within the next 2 trading days and the position is < +1R | Exit at the close before; ≥ +1R positions may hold through with the stop in place |

*R* = initial risk per share = `2.5 × ATR(20)` at entry.

---

## 4. Market regime overlay

Momentum's worst losses come in sharp bear-market rebounds (2009, 2020, 2022),
when beaten-down junk rallies and leaders lag. The overlay limits exposure to
those periods.

```
risk_on  = SPY close > SMA(200)  AND  breadth >= 40%
risk_off = SPY close < 0.97 * SMA(200)  OR  breadth < 25%
(between the two: keep the previous state - hysteresis prevents flip-flopping)

breadth  = share of the eligible stock universe closing above its own SMA(50)
```

| State | New stock/ETF entries | Existing positions | Idle cash |
|---|---|---|---|
| Risk-on | Allowed | Normal exits | SGOV/BIL (if held ≥ ~5 days; otherwise cash) |
| Risk-off | **None** | Stops tightened to `2 × ATR` from the latest close; normal exits continue | Strongest of {SHY, IEF, TLT, GLD} by `r_3`, only if `r_3 > 0` and its close > SMA(100); else SGOV/BIL |

---

## 5. Position sizing and portfolio risk

Volatility-based fixed-fractional sizing. With equity *E*:

```
risk_per_trade  = 0.75% of E          (0.40% once the drawdown brake engages)
shares          = floor(risk_per_trade / (2.5 * ATR20))
position_value  = min(shares * price, 20% of E)     # cap: no single name over 20%
```

| Limit | Value | Notes |
|---|---|---|
| Max concurrent positions | 8 (5 when E < $5k) | Keeps each position large enough to matter |
| Min position value | $500 | Below this, skip; costs and rounding dominate |
| Portfolio heat | Σ open risk to stops ≤ 5% of E | Blocks new entries when exceeded |
| Sector cap | ≤ 2 positions per GICS sector (sector ETF counts as its sector) | Momentum leaders cluster (e.g. all semis) |
| Max gross exposure | 100% of E (no margin leverage) | Long only, no borrowing |
| Single ETF overlap | Don't hold a sector ETF and > 1 stock from that sector | Avoids hidden doubling |

**Drawdown brake** (on the equity curve, high-water-mark based):

| Drawdown from peak | Action |
|---|---|
| ≥ 10% | Risk per trade halved to 0.40%; max positions 5 |
| ≥ 15% | No new entries; existing exits only |
| Recovers to < 7% | Restore normal settings |

With 0.75% risk per trade and ~5% heat, a full set of stops hit at once costs
~5%; gaps through stops make it worse in practice, which is why the brake
exists. The 20% max-drawdown target is a validation criterion (§9), not a
guarantee.

Fractional shares: Webull supports them in its apps, but confirm the OpenAPI
order endpoint does before relying on them; the design assumes whole shares.

---

## 6. Small-account mechanics (under $25k)

- **No day trades.** An entry is never exited on the same session. That is why
  the protective stop is placed from day 2: a stop that fills on entry day would
  count as a day trade. An optional day-1 disaster stop at `entry − 4 × ATR` is
  acceptable only in a margin account and only if you are willing to spend one
  of the three allowed day trades per 5 business days. FINRA has been reworking the PDT
  rule and it is a US broker-dealer rule; check what your Webull entity applies
  today.
- **Cash account settlement.** US equities settle T+1. Only buy with settled
  cash to avoid good-faith violations: the order generator must track
  `settled_cash`, not just `cash`. Sale proceeds are usable the next business day.
- **Order timing.** Signals are computed after the close; orders are submitted
  before the next open as **limit orders** at `previous close × 1.005` for
  entries (skip if not filled by 10:00 ET — avoids chasing gap-ups) and market
  orders for exits.
- **Time zone.** Run the job from a scheduler at a fixed ET time (e.g. 17:30 ET
  for signals, 09:20 ET for order submission), not local time; US DST shifts by
  an hour relative to UTC+7.

---

## 7. Data sources

All free, or included with a Webull OpenAPI account.

| Need | Primary | Fallback / note |
|---|---|---|
| Daily OHLCV (live) | Webull OpenAPI bars, `timespan: D` (already wrapped by `wbtrader.api.client`) | yfinance |
| Long history for backtests (2005+) | yfinance (`auto_adjust=True`) or Stooq | Webull history depth per request is limited; verify how far back paging goes |
| Corporate actions / adjusted prices | yfinance adjusted closes | Cross-check large gaps against splits |
| Index constituents | Wikipedia S&P 500 / Nasdaq-100 tables | **Survivorship bias**: current lists only. For backtests, use a historical-membership dataset (e.g. public GitHub datasets of S&P 500 changes) or accept the bias and discount results |
| Sector (GICS) | Wikipedia S&P 500 table | yfinance `info['sector']` |
| Earnings dates | Webull/Yahoo earnings calendar; Nasdaq earnings calendar page | Unofficial endpoints break — fail **closed** (treat unknown as "earnings soon" for entries) |
| Risk-free rate | FRED `DTB3` | For Sharpe ratio and cash yield in backtests |

Data hygiene rules:

1. Store raw downloads in a local cache (Parquet/SQLite) keyed by symbol and
   date; the daily job fetches only the new bar.
2. Reject a day's run if > 5% of symbols are missing the latest bar or if any
   close moves > 50% without a known split.
3. Never let a backtest read a bar dated after the decision time (signals at
   close *t*, fills at open *t+1*).

---

## 8. Daily and weekly schedule

```
Every trading day, ~17:30 ET
  1. Refresh EOD bars for universe + SPY + defensive set
  2. Recompute indicators, eligibility, score, pct_rank, breadth, regime
  3. For each open position: evaluate exits (§3.4); update trailing stop level
  4. If risk_on and slots/heat/sector caps allow: find leaders with a fired setup,
     rank by score, size (§5), respect settled cash (§6)
  5. Write an order plan (JSON/CSV) + human-readable summary; log reasons

Every trading day, ~09:20 ET
  6. Re-check the plan against pre-market quotes (cancel entries gapping > +3%
     above the limit or below the would-be stop)
  7. Submit exits first, then entries; then replace stop orders

Fridays (weekly review, after step 3)
  8. Apply rank-decay exits; rebuild candidate ranking report

First trading day of each month
  9. Refresh constituents and sector map
```

---

## 9. Validation plan

Before any live capital:

1. **Backtest** 2005 → present on daily bars with: fills at next open plus
   10 bps slippage per side, the broker's actual commission schedule, T+1 cash
   settlement, whole shares, starting equity $10k. Benchmarks: SPY buy-and-hold
   and 60/40 SPY/IEF.
2. **Metrics**: CAGR, volatility, Sharpe and Sortino (vs `DTB3`), max drawdown
   and its duration, Calmar, exposure %, turnover, trades/year, win rate,
   average win/loss in R, expectancy per trade, and performance split by regime
   and by setup A vs B.
3. **Acceptance criteria** (in-sample *and* out-of-sample):
   - Max drawdown ≤ 20%; Calmar ≥ 0.5
   - Sharpe ≥ SPY over the same period, or similar Sharpe with materially lower
     drawdown
   - Positive expectancy after costs in each sub-period (2005–09, 2010–14,
     2015–19, 2020–present)
4. **Robustness**: walk-forward (tune on 5 years, test on the next 1, roll);
   perturb each parameter ±20% and require no cliff in results; Monte Carlo
   reshuffle of trade order for a drawdown distribution; rerun on a
   survivorship-bias-free universe if available.
5. **Paper trading** for ≥ 2 months through `wbtrader run` in paper mode,
   comparing realised fills with the plan to measure true slippage.
6. **Go live small**: half the intended risk per trade for the first 30 trades.

---

## 10. Parameters (initial values)

| Parameter | Value | Range to test |
|---|---|---|
| Momentum weights (12-1 / 6-1 / 3) | 0.4 / 0.4 / 0.2 | 6-1 only; 12-1 only |
| Vol lookback | 63d | 42–126 |
| Leader rank threshold | top 10% | 5–20% |
| Rank-decay exit | below 70th pct | 50–80 |
| Trend SMAs | 50 / 200 | 40–60 / 150–250 |
| Pullback EMA / RSI | EMA10, RSI(3) < 30 | EMA 8–21, RSI 20–40 |
| Breakout lookback | 20d | 10–55 |
| ATR period | 20 | 14–20 |
| Initial stop | 2.5 × ATR | 2–3.5 |
| Trailing stop | 3 × ATR from highest close | 2.5–4 |
| Time stop | 15 days / +0.5R | 10–25 |
| Risk per trade | 0.75% | 0.5–1.0% |
| Max positions | 8 | 5–10 |
| Portfolio heat | 5% | 4–8% |
| Regime | SPY vs SMA200, breadth 40/25% | SMA 150–250 |

Keep the number of tuned parameters small; prefer leaving most at their
textbook values and tuning only rank threshold, stop multiple and risk per
trade.

---

## 11. Known risks and failure modes

- **Momentum crashes**: violent rebounds after bear markets punish leaders;
  the regime overlay reduces but does not remove this.
- **Choppy, trendless markets**: frequent small stop-outs; the time stop and
  regime hysteresis help, but expect long flat periods.
- **Gap risk**: stops don't protect against overnight gaps (earnings,
  news). The gap screen, earnings rule and position cap limit the damage.
- **Concentration**: leaders cluster by sector and factor; the sector cap
  is the guard.
- **Small-account granularity**: whole-share rounding on $1–2k positions
  makes high-priced names unbuyable or oversized; skip rather than round up.
- **Data quality**: free sources have outages, bad ticks and silent schema
  changes; the sanity checks in §7 must halt the run, not warn.
- **Overfitting**: many knobs; the walk-forward and sensitivity tests are
  mandatory, not optional.

---

## 12. Fit with the existing `wbtrader` framework

The current engine is per-symbol and bar-driven (`Strategy.on_bar` → `Signal`).
TFMS needs a few additions when it is implemented:

| Need | Current state | Gap |
|---|---|---|
| Daily bars | `Timespan.D` exists; `load_history` pages history | Optional yfinance loader for 20-year backtests |
| Cross-sectional ranking | `on_bar` sees one symbol at a time | Buffer bars per date; rank when all symbols for that date have arrived (or add an `on_bars(date, bars_by_symbol)` hook) |
| ATR sizing | Engine sizes by `position_size_pct`; `SET_TARGET` takes an explicit quantity | Either emit `SET_TARGET` with the computed quantity, or add an ATR/risk-based sizing policy to the engine (cleaner) |
| Stop and trailing orders | `OrderType.STOP_LOSS` and `OrderRequest.stop_price` exist | `Signal` has no `stop_price`; the engine and paper broker need to carry and simulate stops |
| Portfolio heat, sector cap, drawdown brake | `RiskManager` checks notional, order count, daily loss | New portfolio-level checks |
| Settled cash (T+1) | `Portfolio.cash` | Track settlement date per sale |
| Indicators | SMA, EMA, RSI | Add ATR, rolling high, rolling stdev, rate-of-change |
| Earnings calendar, constituents | none | New `data/` reference-data module, cached |

These are listed here so the design and the eventual implementation plan stay
aligned; no code has been written for TFMS yet.
