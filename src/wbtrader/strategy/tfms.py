"""Trend-Filtered Momentum Swing (TFMS), version 1.

Implements ``docs/STRATEGY_TREND_MOMENTUM_SWING.md`` for daily bars. Each day it
ranks a liquid universe by volatility-adjusted momentum, buys the leaders that are
in a clean uptrend on a pullback or breakout, and manages each position with a
volatility stop, a trailing stop, a trend break, weekly rank decay and a time stop.
A market-regime overlay (SPY trend and breadth) blocks new entries and tightens
stops when the market is weak.

Two price bases are in play, deliberately:

* **Signals** (momentum, trend, ranking, volatility) use ``adj_close``, adjusted for
  dividends, so they measure total return.
* **Stops, sizing and limit prices** use the raw split-adjusted prices the broker
  fills against.

Not in this version (see the design doc): the earnings rule, parking idle cash in
short Treasuries, rotation into defensive ETFs in a risk-off regime, and T+1
settled-cash tracking.

Weekly rank decay runs on Fridays; a week whose Friday is a market holiday skips
its review.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal

from wbtrader.core.enums import BrakeState, OrderType, SignalAction, TimeInForce
from wbtrader.core.models import Bar, Signal
from wbtrader.reference.models import InstrumentKind
from wbtrader.strategy.base import Strategy, StrategyContext
from wbtrader.strategy.indicators import (
    ATR,
    EMA,
    ROC,
    RSI,
    SMA,
    Highest,
    HistoricalVolatility,
    Lag,
    RollingMedian,
)
from wbtrader.strategy.registry import register

logger = logging.getLogger(__name__)

_FRIDAY = 4
_PRICE_QUANTUM = Decimal('0.01')


@dataclass(frozen=True, slots=True)
class TfmsParams:
    """Every tunable number, with the design doc's initial values."""

    # Momentum score: 0.4 * r_12_1 + 0.4 * r_6_1 + 0.2 * r_3, divided by volatility.
    lookback_long: int = 252
    lookback_mid: int = 126
    lookback_skip: int = 21
    lookback_short: int = 63
    vol_period: int = 63
    vol_floor: float = 0.10
    weight_long: float = 0.4
    weight_mid: float = 0.4
    weight_short: float = 0.2

    # Leaders.
    rank_threshold: float = 0.90
    sma_fast: int = 50
    sma_slow: int = 200
    slope_days: int = 20
    high_period: int = 252
    near_high: float = 0.75

    # Entry setups.
    ema_period: int = 10
    rsi_period: int = 3
    rsi_oversold: float = 30.0
    pullback_window: int = 5
    pullback_days_below: int = 2
    enable_breakout: bool = True
    breakout_period: int = 20
    breakout_volume_mult: float = 1.2
    volume_avg_period: int = 50
    limit_offset: float = 0.005

    # Exits.
    atr_period: int = 20
    stop_atr: float = 2.5
    trail_atr: float = 3.0
    tighten_atr: float = 2.0
    rank_exit: float = 0.70
    time_stop_days: int = 15
    time_stop_r: float = 0.5

    # Eligibility.
    min_price: float = 10.0
    min_dollar_volume: float = 25_000_000.0
    dollar_volume_period: int = 50
    gap_max: float = 0.15
    gap_days: int = 90
    min_history: int = 260

    # Regime overlay.
    benchmark: str = 'SPY'
    regime_band: float = 0.97
    breadth_on: float = 0.40
    breadth_off: float = 0.25


def _clean(value: float) -> Decimal:
    """Round a price to the cent."""
    return Decimal(f'{value:.2f}')


class _State:
    """Streaming indicator state for one symbol."""

    def __init__(self, p: TfmsParams) -> None:
        """Create empty indicators.

        Args:
            p: Strategy parameters.
        """
        self.p = p
        self.bars = 0
        self.lag_skip = Lag(p.lookback_skip)
        self.lag_long = Lag(p.lookback_long)
        self.lag_mid = Lag(p.lookback_mid)
        self.roc_short = ROC(p.lookback_short)
        self.vol = HistoricalVolatility(p.vol_period)
        self.sma_fast = SMA(p.sma_fast)
        self.sma_slow = SMA(p.sma_slow)
        self.slow_lag = Lag(p.slope_days)
        self.high = Highest(p.high_period)
        self.breakout = Highest(p.breakout_period)
        self.ema = EMA(p.ema_period)
        self.rsi = RSI(p.rsi_period)
        self.atr = ATR(p.atr_period)
        self.volume_avg = SMA(p.volume_avg_period)
        self.dollar = RollingMedian(p.dollar_volume_period)
        self.gap = Highest(p.gap_days)
        self._prev_adj: float | None = None
        self.below_ema: deque[bool] = deque(maxlen=p.pullback_window)
        self.rsi_recent: deque[float] = deque(maxlen=p.pullback_window)
        # Latest bar, as floats.
        self.adj_close = 0.0
        self.close = 0.0
        self.traded_close = 0.0
        self.volume = 0.0
        # Values read *before* today's update, for "prior N bars" tests.
        self.prior_breakout: float | None = None
        self.prior_volume_avg: float | None = None

    def update(self, bar: Bar) -> None:
        """Feed one closed bar.

        Args:
            bar: The bar, with its adjustment fields.
        """
        self.bars += 1
        adj = float(bar.adj_close)
        self.adj_close = adj
        self.close = float(bar.close)
        self.traded_close = float(bar.traded_close)
        self.volume = float(bar.volume)

        self.prior_breakout = self.breakout.value
        self.prior_volume_avg = self.volume_avg.value

        if self._prev_adj:
            self.gap.update(abs(adj / self._prev_adj - 1.0))
        self._prev_adj = adj

        self.lag_skip.update(adj)
        self.lag_long.update(adj)
        self.lag_mid.update(adj)
        self.roc_short.update(adj)
        self.vol.update(adj)
        self.sma_fast.update(adj)
        slow = self.sma_slow.update(adj)
        if slow is not None:
            self.slow_lag.update(slow)
        self.high.update(adj)
        self.breakout.update(adj)
        ema = self.ema.update(adj)
        rsi = self.rsi.update(adj)
        self.below_ema.append(ema is not None and adj <= ema)
        if rsi is not None:
            self.rsi_recent.append(rsi)
        self.atr.update(float(bar.high), float(bar.low), self.close)
        self.volume_avg.update(self.volume)
        self.dollar.update(float(bar.dollar_volume))

    # ----------------------------------------------------------------- #
    # Derived readings
    # ----------------------------------------------------------------- #

    @property
    def ready(self) -> bool:
        """Whether every indicator the ranking and filters need has data."""
        return self.bars >= self.p.min_history and all(
            x.is_ready
            for x in (
                self.lag_skip,
                self.lag_long,
                self.lag_mid,
                self.roc_short,
                self.vol,
                self.sma_fast,
                self.sma_slow,
                self.slow_lag,
                self.high,
                self.ema,
                self.atr,
                self.dollar,
                self.gap,
            )
        )

    def passes_filters(self) -> bool:
        """The daily eligibility screen (price, liquidity, history, gaps)."""
        if not self.ready:
            return False
        p = self.p
        assert self.dollar.value is not None and self.gap.value is not None
        return (
            self.traded_close >= p.min_price
            and self.dollar.value >= p.min_dollar_volume
            and self.gap.value < p.gap_max
        )

    def raw_momentum(self) -> float:
        """The blended momentum return, before volatility adjustment."""
        p = self.p
        assert self.lag_skip.value and self.lag_long.value and self.lag_mid.value
        assert self.roc_short.value is not None
        r_long = self.lag_skip.value / self.lag_long.value - 1.0
        r_mid = self.lag_skip.value / self.lag_mid.value - 1.0
        return p.weight_long * r_long + p.weight_mid * r_mid + p.weight_short * self.roc_short.value

    def score(self) -> float:
        """Volatility-adjusted momentum, with a floor so calm ETFs do not dominate."""
        assert self.vol.value is not None
        return self.raw_momentum() / max(self.vol.value, self.p.vol_floor)

    def in_uptrend(self) -> bool:
        """Close above a rising slow average, with the fast average above the slow."""
        assert self.sma_fast.value is not None and self.sma_slow.value is not None
        assert self.slow_lag.value is not None and self.high.value is not None
        return (
            self.adj_close > self.sma_fast.value > self.sma_slow.value
            and self.sma_slow.value > self.slow_lag.value
            and self.adj_close >= self.p.near_high * self.high.value
        )

    def pullback_setup(self) -> bool:
        """A rest inside the trend: dipped under the EMA, oversold, and back above it."""
        p = self.p
        assert self.ema.value is not None
        return (
            sum(self.below_ema) >= p.pullback_days_below
            and self.adj_close > self.ema.value
            and any(r < p.rsi_oversold for r in self.rsi_recent)
        )

    def breakout_setup(self) -> bool:
        """A close above the prior N closes on heavy volume."""
        if not self.p.enable_breakout:
            return False
        if self.prior_breakout is None or self.prior_volume_avg is None:
            return False
        return (
            self.adj_close > self.prior_breakout
            and self.volume > self.p.breakout_volume_mult * self.prior_volume_avg
        )


@dataclass(slots=True)
class _Pending:
    """An entry submitted but not yet seen filled."""

    risk: float
    age: int = 0


@dataclass(slots=True)
class _Position:
    """What the strategy tracks about a position it holds."""

    entry: float
    risk: float
    highest: float
    days: int = 0
    trailing: bool = False
    tags: frozenset[str] = field(default_factory=frozenset)


def exit_reason(
    p: TfmsParams,
    pos: _Position,
    *,
    close: float,
    adj_close: float,
    sma_fast: float,
    pct_rank: float | None,
    is_review_day: bool,
) -> str | None:
    """Decide whether a position should be closed at market, first rule wins.

    Args:
        p: Strategy parameters.
        pos: The position's tracked state.
        close: Raw close.
        adj_close: Dividend-adjusted close, the basis of the trend test.
        sma_fast: The fast average on the adjusted basis.
        pct_rank: Today's percentile rank, or ``None`` if the symbol is not ranked.
        is_review_day: Whether this is the weekly review day.

    Returns:
        The exit reason, or ``None`` to keep holding.
    """
    if adj_close < sma_fast:
        return f'trend break: close below SMA{p.sma_fast}'
    if is_review_day and pct_rank is not None and pct_rank < p.rank_exit:
        return f'rank decay: percentile {pct_rank:.2f} below {p.rank_exit:.2f}'
    if pos.risk > 0 and pos.days >= p.time_stop_days:
        gain_r = (close - pos.entry) / pos.risk
        if gain_r < p.time_stop_r:
            return f'time stop: {pos.days} days held at {gain_r:+.2f}R'
    return None


@register('tfms')
class TrendMomentumSwing(Strategy):
    """Cross-sectional momentum with a trend filter, volatility stops and a regime overlay."""

    def __init__(self, params: TfmsParams | None = None, name: str | None = None) -> None:
        """Initialise the strategy.

        Args:
            params: Tunable parameters; the design doc's initial values by default.
            name: Optional instance name for logging.
        """
        super().__init__(name)
        self._p = params or TfmsParams()
        self._state: dict[str, _State] = {}
        self._pending: dict[str, _Pending] = {}
        self._pos: dict[str, _Position] = {}
        self._risk_on = False
        self._warned_benchmark = False

    @classmethod
    def from_params(cls, params: Mapping[str, float], name: str | None = None) -> Strategy:
        """Build from a YAML ``params`` block.

        Args:
            params: Parameter mapping; unknown keys are rejected.
            name: Optional instance name.

        Returns:
            A configured strategy.

        Raises:
            ValueError: If a key is not a parameter.
        """
        built = TfmsParams()
        for key, raw in params.items():
            if not hasattr(built, key):
                raise ValueError(f'Unknown TFMS parameter {key!r}')
            current = getattr(built, key)
            if isinstance(current, str):
                raise ValueError(f'{key} is a string and cannot be set from numeric params')
            value: bool | int | float
            if isinstance(current, bool):
                value = bool(raw)
            elif isinstance(current, int):
                value = int(raw)
            else:
                value = float(raw)
            # The dataclass is frozen so strategies cannot mutate it later; this one
            # fresh copy is still being assembled.
            object.__setattr__(built, key, value)
        return cls(built, name=name)

    @property
    def required_history(self) -> int:
        """Bars of warm-up wanted before the first trade."""
        return self._p.min_history

    # ----------------------------------------------------------------- #
    # Lifecycle
    # ----------------------------------------------------------------- #

    def on_start(self, ctx: StrategyContext, history: Mapping[str, Sequence[Bar]]) -> None:
        """Prime every symbol's indicators from warm-up bars without signalling.

        Args:
            ctx: Read-only view of portfolio and parameters.
            history: Warm-up bars per symbol, oldest first.
        """
        for symbol, bars in history.items():
            state = self._state_for(symbol)
            for bar in bars:
                state.update(bar)
        logger.info('%s primed on %d symbols', self.name, len(self._state))

    def on_bars(self, bars: Mapping[str, Bar], ctx: StrategyContext) -> list[Signal]:
        """Run one day: update state, manage positions, then look for entries.

        Args:
            bars: Today's bar for each symbol that has one.
            ctx: Read-only view of portfolio, stops, risk state and universe.

        Returns:
            Signals for exits, stop changes and new entries.
        """
        for symbol, bar in bars.items():
            self._state_for(symbol).update(bar)

        self._sync_positions(bars, ctx)
        ranked = self._rank(bars, ctx)
        risk_on = self._update_regime(bars, ctx, ranked)

        signals = self._manage_positions(bars, ctx, ranked, risk_on)
        if risk_on:
            signals.extend(self._find_entries(bars, ctx, ranked))
        return signals

    # ----------------------------------------------------------------- #
    # State
    # ----------------------------------------------------------------- #

    def _state_for(self, symbol: str) -> _State:
        """Return a symbol's indicator state, creating it on first sight."""
        state = self._state.get(symbol)
        if state is None:
            state = _State(self._p)
            self._state[symbol] = state
        return state

    def _sync_positions(self, bars: Mapping[str, Bar], ctx: StrategyContext) -> None:
        """Promote filled entries to positions and forget closed ones."""
        for symbol in list(self._pos):
            if ctx.quantity_of(symbol) <= 0:
                del self._pos[symbol]

        for symbol, pending in list(self._pending.items()):
            quantity = ctx.quantity_of(symbol)
            if quantity > 0:
                position = ctx.position(symbol)
                close = float(bars[symbol].close) if symbol in bars else float(position.last_price)
                self._pos[symbol] = _Position(
                    entry=float(position.average_price),
                    risk=pending.risk,
                    highest=max(close, float(position.average_price)),
                )
                del self._pending[symbol]
            else:
                pending.age += 1
                if pending.age > 2:  # a DAY limit order that never filled
                    del self._pending[symbol]

    # ----------------------------------------------------------------- #
    # Universe, ranking, regime
    # ----------------------------------------------------------------- #

    def _in_universe(self, symbol: str, ctx: StrategyContext) -> bool:
        """Whether a symbol is rankable today: a current member, and not a defensive fund."""
        ref = ctx.reference
        if ref is None or ctx.now is None:
            return True
        if 'defensive' in ref.tags_of(symbol):
            return False
        return any(ref.is_member(symbol, ctx.now, tag) for tag in ('sp500', 'extra', 'etf'))

    def _rank(
        self, bars: Mapping[str, Bar], ctx: StrategyContext
    ) -> dict[str, tuple[float, float]]:
        """Score every eligible symbol and convert scores to percentile ranks.

        Returns:
            Symbol to ``(score, percentile)``, percentile 1.0 being the best.
        """
        scored: list[tuple[float, str]] = []
        for symbol in bars:
            state = self._state[symbol]
            if self._in_universe(symbol, ctx) and state.passes_filters():
                scored.append((state.score(), symbol))
        if not scored:
            return {}
        scored.sort()
        top = len(scored) - 1
        return {
            symbol: (score, index / top if top else 1.0)
            for index, (score, symbol) in enumerate(scored)
        }

    def _update_regime(
        self,
        bars: Mapping[str, Bar],
        ctx: StrategyContext,
        ranked: Mapping[str, tuple[float, float]],
    ) -> bool:
        """Update and return the risk-on flag, with hysteresis.

        Risk-on needs SPY above its slow average *and* enough of the stock
        universe above its own fast average. Risk-off is SPY more than the band
        below the slow average, or breadth collapsing. In between, the previous
        state stands. With no benchmark data the strategy stays risk-off.
        """
        p = self._p
        spy = self._state.get(p.benchmark)
        if spy is None or not spy.sma_slow.is_ready or p.benchmark not in bars:
            if spy is None and not self._warned_benchmark:
                logger.warning(
                    '%s: benchmark %s has no data; staying risk-off', self.name, p.benchmark
                )
                self._warned_benchmark = True
            return self._risk_on

        above = total = 0
        for symbol in ranked:
            state = self._state[symbol]
            if state.sma_fast.value is None:
                continue
            kind = ctx.reference.kind_of(symbol) if ctx.reference is not None else None
            if kind is not None and kind is not InstrumentKind.STOCK:
                continue
            total += 1
            above += state.adj_close > state.sma_fast.value
        breadth = above / total if total else 0.0

        assert spy.sma_slow.value is not None
        if spy.adj_close > spy.sma_slow.value and breadth >= p.breadth_on:
            self._risk_on = True
        elif spy.adj_close < p.regime_band * spy.sma_slow.value or breadth < p.breadth_off:
            self._risk_on = False
        return self._risk_on

    # ----------------------------------------------------------------- #
    # Position management
    # ----------------------------------------------------------------- #

    def _manage_positions(
        self,
        bars: Mapping[str, Bar],
        ctx: StrategyContext,
        ranked: Mapping[str, tuple[float, float]],
        risk_on: bool,
    ) -> list[Signal]:
        """Evaluate exits, then place or raise each remaining position's stop."""
        p = self._p
        signals: list[Signal] = []
        is_review_day = ctx.now is not None and ctx.now.weekday() == _FRIDAY

        for symbol, pos in self._pos.items():
            bar = bars.get(symbol)
            if bar is None:
                continue
            state = self._state[symbol]
            close = float(bar.close)
            pos.days += 1
            pos.highest = max(pos.highest, close)
            atr = state.atr.value
            if atr is None or state.sma_fast.value is None:
                continue

            ranking = ranked.get(symbol)
            reason = exit_reason(
                p,
                pos,
                close=close,
                adj_close=state.adj_close,
                sma_fast=state.sma_fast.value,
                pct_rank=ranking[1] if ranking else None,
                is_review_day=is_review_day,
            )
            if reason:
                signals.append(Signal(symbol=symbol, action=SignalAction.EXIT, reason=reason))
                continue

            current = ctx.stop_price(symbol)
            wanted: float | None = None
            if current is None:
                # First look after the entry fill: a stop from day two onward, so the
                # entry session never produces a same-day round trip.
                wanted = pos.entry - pos.risk
                if wanted >= close:
                    signals.append(
                        Signal(
                            symbol=symbol,
                            action=SignalAction.EXIT,
                            reason='initial stop is already above the market',
                        )
                    )
                    continue
            else:
                floor = float(current)
                if (close - pos.entry) >= pos.risk:
                    pos.trailing = True
                if pos.trailing:
                    wanted = max(floor, pos.highest - p.trail_atr * atr)
                if not risk_on:
                    tightened = close - p.tighten_atr * atr
                    wanted = max(wanted if wanted is not None else floor, tightened)
                if wanted is not None and wanted <= floor:
                    wanted = None

            if wanted is not None and wanted < close:
                signals.append(
                    Signal(
                        symbol=symbol,
                        action=SignalAction.SET_STOP,
                        stop_price=_clean(wanted),
                        reason='initial stop'
                        if current is None
                        else ('stops tightened: risk-off' if not risk_on else 'trailing stop'),
                    )
                )
        return signals

    # ----------------------------------------------------------------- #
    # Entries
    # ----------------------------------------------------------------- #

    def _find_entries(
        self,
        bars: Mapping[str, Bar],
        ctx: StrategyContext,
        ranked: Mapping[str, tuple[float, float]],
    ) -> list[Signal]:
        """Pick today's entries: leaders with a fired setup, best score first."""
        p = self._p
        risk_state = ctx.risk_state
        if risk_state is not None and risk_state.brake is BrakeState.NO_ENTRIES:
            return []
        slots = (
            risk_state.free_slots
            if risk_state is not None and risk_state.free_slots is not None
            else len(ranked)
        )
        if slots <= 0:
            return []

        candidates: list[tuple[float, str, str]] = []
        for symbol, (score, pct) in ranked.items():
            if pct < p.rank_threshold or symbol in self._pos or symbol in self._pending:
                continue
            state = self._state[symbol]
            if state.raw_momentum() <= 0 or not state.in_uptrend():
                continue
            if state.pullback_setup():
                candidates.append((score, symbol, 'pullback'))
            elif state.breakout_setup():
                candidates.append((score, symbol, 'breakout'))
        candidates.sort(reverse=True)

        signals: list[Signal] = []
        for score, symbol, setup in candidates:
            if len(signals) >= slots:
                break
            if self._sector_overlap(symbol, ctx, [s.symbol for s in signals]):
                continue
            state = self._state[symbol]
            atr = state.atr.value
            if atr is None or atr <= 0:
                continue
            risk = p.stop_atr * atr
            limit = state.close * (1.0 + p.limit_offset)
            self._pending[symbol] = _Pending(risk=risk)
            signals.append(
                Signal(
                    symbol=symbol,
                    action=SignalAction.ENTER_LONG,
                    order_type=OrderType.LIMIT,
                    limit_price=_clean(limit),
                    time_in_force=TimeInForce.DAY,
                    risk_per_share=_clean(risk),
                    reason=f'{setup} on a leader (score {score:.2f})',
                )
            )
        return signals

    def _sector_overlap(self, symbol: str, ctx: StrategyContext, picked_today: list[str]) -> bool:
        """Whether an entry would double up on a sector already held through an ETF.

        A sector ETF counts as its sector, so the rule is: never hold a sector ETF
        together with more than one stock from its sector.
        """
        ref = ctx.reference
        if ref is None:
            return False
        sector = ref.sector_of(symbol)
        if sector is None:
            return False

        held = list(self._pos) + list(self._pending) + picked_today
        same = [s for s in held if s != symbol and ref.sector_of(s) == sector]
        etfs = [s for s in same if 'sector_etf' in ref.tags_of(s)]
        stocks = [s for s in same if 'sector_etf' not in ref.tags_of(s)]
        if 'sector_etf' in ref.tags_of(symbol):
            return len(stocks) > 1
        return bool(etfs) and len(stocks) >= 1

    def __repr__(self) -> str:
        """Return a debug representation naming the strategy."""
        return f'TrendMomentumSwing(name={self.name!r}, risk_on={self._risk_on})'
