"""Sample strategy: simple moving average crossover.

The reference implementation, chosen because it is easy to verify by eye and it
exercises every part of the framework — warm-up, per-symbol indicator state,
entry, exit, and sizing.

The rule, long-only:

* fast SMA crosses **above** slow SMA and we are flat → enter long
* fast SMA crosses **below** slow SMA and we are long → exit to flat

Parameters (all settable per instance in ``config/strategies.yaml``):

===================== ======= ====================================================
``fast_period``       10      Bars in the fast average
``slow_period``       30      Bars in the slow average
``position_size_pct`` 0.10    Fraction of equity to commit per position
===================== ======= ====================================================

**Use this as a template.** Copy the file, change the indicators and the rule in
:meth:`SmaCrossoverStrategy.on_bar`, give it a new ``@register`` name, and add a
YAML block. No other file needs to change.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from decimal import ROUND_DOWN, Decimal

from wbtrader.core.enums import SignalAction
from wbtrader.core.models import Bar, Signal
from wbtrader.strategy.base import Strategy, StrategyContext
from wbtrader.strategy.indicators import SMA, CrossoverDetector
from wbtrader.strategy.registry import register

logger = logging.getLogger(__name__)

DEFAULT_FAST_PERIOD = 10
DEFAULT_SLOW_PERIOD = 30
DEFAULT_POSITION_SIZE_PCT = 0.10


class _SymbolState:
    """Per-symbol indicator state.

    Held per symbol rather than per strategy so one instance can trade a basket
    without the symbols contaminating each other's averages.
    """

    __slots__ = ('crossover', 'fast', 'slow')

    def __init__(self, fast_period: int, slow_period: int) -> None:
        """Initialise indicators for one symbol.

        Args:
            fast_period: Fast SMA window.
            slow_period: Slow SMA window.
        """
        self.fast = SMA(fast_period)
        self.slow = SMA(slow_period)
        self.crossover = CrossoverDetector()

    @property
    def is_ready(self) -> bool:
        """Whether both averages have full windows."""
        return self.fast.is_ready and self.slow.is_ready


@register('sma_crossover')
class SmaCrossoverStrategy(Strategy):
    """Long-only moving-average crossover."""

    def __init__(
        self,
        *,
        fast_period: int = DEFAULT_FAST_PERIOD,
        slow_period: int = DEFAULT_SLOW_PERIOD,
        position_size_pct: float = DEFAULT_POSITION_SIZE_PCT,
        name: str | None = None,
    ) -> None:
        """Initialise the strategy.

        Args:
            fast_period: Bars in the fast average.
            slow_period: Bars in the slow average.
            position_size_pct: Fraction of equity to commit per position.
            name: Optional instance name for logging.

        Raises:
            ValueError: If the fast period is not shorter than the slow period,
                which would make a crossover meaningless.
        """
        super().__init__(name)
        if fast_period >= slow_period:
            raise ValueError(
                f'fast_period ({fast_period}) must be less than slow_period ({slow_period})'
            )
        self._fast_period = fast_period
        self._slow_period = slow_period
        self._position_size_pct = Decimal(str(position_size_pct))
        self._state: dict[str, _SymbolState] = {}

    @classmethod
    def from_params(cls, params: Mapping[str, float], name: str | None = None) -> Strategy:
        """Build an instance from a YAML ``params`` block.

        The engine calls this, so every strategy is constructible from plain
        configuration without the engine knowing its signature.

        Args:
            params: Parameter mapping from configuration.
            name: Optional instance name.

        Returns:
            A configured strategy instance.
        """
        return cls(
            fast_period=int(params.get('fast_period', DEFAULT_FAST_PERIOD)),
            slow_period=int(params.get('slow_period', DEFAULT_SLOW_PERIOD)),
            position_size_pct=float(params.get('position_size_pct', DEFAULT_POSITION_SIZE_PCT)),
            name=name,
        )

    @property
    def required_history(self) -> int:
        """Minimum bars needed before the strategy can produce a signal."""
        return self._slow_period + 1

    def on_start(self, ctx: StrategyContext, history: Mapping[str, Sequence[Bar]]) -> None:
        """Prime the averages from historical bars without emitting signals.

        Args:
            ctx: Read-only view of portfolio and parameters.
            history: Historical bars per symbol, oldest first.
        """
        for symbol, bars in history.items():
            state = self._state_for(symbol)
            for bar in bars:
                close = float(bar.close)
                state.fast.update(close)
                state.slow.update(close)
            # Seed the crossover detector with the current relationship so the
            # first live bar reports a cross only if one genuinely occurs.
            if state.is_ready:
                assert state.fast.value is not None and state.slow.value is not None
                state.crossover.update(state.fast.value, state.slow.value)

            logger.info(
                '%s warmed up on %s with %d bars (fast=%s, slow=%s)',
                self.name,
                symbol,
                len(bars),
                _fmt(state.fast.value),
                _fmt(state.slow.value),
            )

    def on_bar(self, bar: Bar, ctx: StrategyContext) -> list[Signal]:
        """Update the averages and emit a signal when they cross.

        Args:
            bar: The bar that just closed.
            ctx: Read-only view of portfolio and parameters.

        Returns:
            One signal on a crossover that changes the desired position,
            otherwise an empty list.
        """
        state = self._state_for(bar.symbol)
        close = float(bar.close)
        state.fast.update(close)
        state.slow.update(close)

        if not state.is_ready:
            return []

        assert state.fast.value is not None and state.slow.value is not None
        direction = state.crossover.update(state.fast.value, state.slow.value)
        if direction == 0:
            return []

        is_long = ctx.is_long(bar.symbol)

        if direction > 0 and not is_long:
            quantity = self._target_quantity(ctx, bar)
            if quantity <= 0:
                logger.warning(
                    '%s: golden cross on %s but sizing produced %s shares (equity %s)',
                    self.name,
                    bar.symbol,
                    quantity,
                    ctx.equity,
                )
                return []
            return [
                Signal(
                    symbol=bar.symbol,
                    action=SignalAction.ENTER_LONG,
                    target_quantity=quantity,
                    reason=(
                        f'SMA{self._fast_period} ({state.fast.value:.4f}) crossed above '
                        f'SMA{self._slow_period} ({state.slow.value:.4f})'
                    ),
                )
            ]

        if direction < 0 and is_long:
            return [
                Signal(
                    symbol=bar.symbol,
                    action=SignalAction.EXIT,
                    reason=(
                        f'SMA{self._fast_period} ({state.fast.value:.4f}) crossed below '
                        f'SMA{self._slow_period} ({state.slow.value:.4f})'
                    ),
                )
            ]

        return []

    def _target_quantity(self, ctx: StrategyContext, bar: Bar) -> Decimal:
        """Size a new position as a fraction of equity, rounded down to whole shares.

        Rounding down matters: rounding up can request more than the cash on hand
        and get the order rejected.

        Args:
            ctx: Read-only view of portfolio and parameters.
            bar: The bar whose close prices the position.

        Returns:
            Whole shares to buy; zero if equity cannot fund a single share.
        """
        if bar.close <= 0:
            return Decimal('0')
        budget = ctx.equity * self._position_size_pct
        return (budget / bar.close).to_integral_value(rounding=ROUND_DOWN)

    def _state_for(self, symbol: str) -> _SymbolState:
        """Return the indicator state for a symbol, creating it on first sight."""
        state = self._state.get(symbol)
        if state is None:
            state = _SymbolState(self._fast_period, self._slow_period)
            self._state[symbol] = state
        return state


def _fmt(value: float | None) -> str:
    """Format an optional indicator value for logging."""
    return f'{value:.4f}' if value is not None else 'n/a'
