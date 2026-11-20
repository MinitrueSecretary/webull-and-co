"""The strategy contract — the extension point of this program.

A strategy answers one question: *given this closed bar, what do I want to
happen?* It returns :class:`~wbtrader.core.models.Signal` objects, which express
intent. It does not size positions, generate order ids, check risk limits, or
build API payloads; the engine does all of that.

That separation is what makes strategies cheap to add and safe to test:

* the same class runs unchanged in a backtest and in live trading;
* a strategy can be unit-tested with a list of synthetic bars, with no network,
  no SDK, and no account;
* changing sizing or execution policy never touches strategy code.

To add a strategy, subclass :class:`Strategy`, implement :meth:`Strategy.on_bar`,
decorate it with :func:`~wbtrader.strategy.registry.register`, and add a block to
``config/strategies.yaml``. Nothing else in the codebase needs to change.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, cast

from wbtrader.core.models import ZERO, Bar, Fill, Position, RiskState, Signal

if TYPE_CHECKING:
    from wbtrader.reference.view import ReferenceData
    from wbtrader.trading.portfolio import Portfolio

logger = logging.getLogger(__name__)


class StrategyContext:
    """Read-only view of the world, handed to a strategy on every callback.

    Deliberately read-only: a strategy that could mutate the portfolio directly
    would make its behaviour impossible to reproduce in a backtest.
    """

    def __init__(
        self,
        portfolio: Portfolio,
        params: Mapping[str, float],
        *,
        symbols: Sequence[str] = (),
    ) -> None:
        """Initialise the context.

        Args:
            portfolio: Live portfolio state.
            params: Strategy parameters from configuration.
            symbols: Symbols this strategy instance trades.
        """
        self._portfolio = portfolio
        self._params = dict(params)
        self._symbols = tuple(symbols)
        self._now: datetime | None = None
        self._stop_lookup: Callable[[str], Decimal | None] | None = None
        self._risk_state_lookup: Callable[[], RiskState] | None = None
        self._reference: ReferenceData | None = None

    @property
    def params(self) -> Mapping[str, float]:
        """Strategy parameters loaded from configuration."""
        return self._params

    @property
    def symbols(self) -> Sequence[str]:
        """Symbols this strategy instance trades."""
        return self._symbols

    @property
    def now(self) -> datetime | None:
        """Timestamp of the bar currently being processed."""
        return self._now

    @property
    def equity(self) -> Decimal:
        """Total account value: cash plus marked-to-market holdings."""
        return self._portfolio.equity

    @property
    def cash(self) -> Decimal:
        """Uncommitted cash."""
        return self._portfolio.cash

    def position(self, symbol: str) -> Position:
        """Return the current position in a symbol.

        Args:
            symbol: Instrument ticker.

        Returns:
            The position; flat if the symbol has never been traded.
        """
        return self._portfolio.position(symbol)

    def quantity_of(self, symbol: str) -> Decimal:
        """Return the signed quantity held in a symbol.

        Args:
            symbol: Instrument ticker.

        Returns:
            Positive when long, negative when short, zero when flat.
        """
        return self._portfolio.quantity_of(symbol)

    def is_flat(self, symbol: str) -> bool:
        """Whether no position is held in a symbol.

        Args:
            symbol: Instrument ticker.

        Returns:
            ``True`` if the position is zero.
        """
        return self._portfolio.quantity_of(symbol) == ZERO

    def is_long(self, symbol: str) -> bool:
        """Whether a long position is held in a symbol.

        Args:
            symbol: Instrument ticker.

        Returns:
            ``True`` if the position is positive.
        """
        return self._portfolio.quantity_of(symbol) > ZERO

    def param(self, name: str, default: float) -> float:
        """Look up a strategy parameter with a fallback.

        Args:
            name: Parameter name as it appears in the YAML ``params`` block.
            default: Value to use when the parameter is not configured.

        Returns:
            The configured value, or ``default``.
        """
        return self._params.get(name, default)

    def int_param(self, name: str, default: int) -> int:
        """Look up an integer strategy parameter.

        Args:
            name: Parameter name.
            default: Value to use when the parameter is not configured.

        Returns:
            The configured value coerced to ``int``.
        """
        return int(self._params.get(name, default))

    def stop_price(self, symbol: str) -> Decimal | None:
        """Return the protective stop currently resting on a symbol.

        Args:
            symbol: Instrument ticker.

        Returns:
            The stop price, or ``None`` when the symbol has no stop. Trailing logic
            reads this to decide whether a higher stop is worth sending.
        """
        return self._stop_lookup(symbol) if self._stop_lookup else None

    def attach_stop_lookup(self, lookup: Callable[[str], Decimal | None]) -> None:
        """Connect the engine's stop book. Called by the engine, not by strategies.

        Args:
            lookup: Function returning a symbol's stop price or ``None``.
        """
        self._stop_lookup = lookup

    @property
    def risk_state(self) -> RiskState | None:
        """Portfolio-level risk position: free slots, heat and brake state.

        ``None`` when the context is not attached to an engine (unit tests).
        """
        return self._risk_state_lookup() if self._risk_state_lookup else None

    def attach_risk_state_lookup(self, lookup: Callable[[], RiskState]) -> None:
        """Connect the engine's risk state. Called by the engine, not by strategies.

        Args:
            lookup: Function returning the current risk state.
        """
        self._risk_state_lookup = lookup

    @property
    def reference(self) -> ReferenceData | None:
        """Sector, kind and point-in-time membership for the universe.

        ``None`` when no universe has been loaded.
        """
        return self._reference

    def attach_reference(self, reference: ReferenceData | None) -> None:
        """Connect reference data. Called by the engine, not by strategies.

        Args:
            reference: The universe view, or ``None``.
        """
        self._reference = reference

    def set_now(self, timestamp: datetime) -> None:
        """Advance the context clock to the bar being processed.

        Called by the engine before each :meth:`Strategy.on_bar`. Strategies read
        :attr:`now`; they should not call this.

        Args:
            timestamp: Timestamp of the bar about to be processed.
        """
        self._now = timestamp


class Strategy:
    """Base class for trading strategies.

    Override :meth:`on_bar` for per-symbol logic, or :meth:`on_bars` to see every
    symbol at one timestamp together. The other hooks are optional.

    Attributes:
        name: Human-readable identifier, used in logs.
    """

    name: str = 'unnamed'

    def __init__(self, name: str | None = None) -> None:
        """Initialise the strategy.

        Args:
            name: Override for the class-level name, so several instances of one
                strategy over different symbols stay distinguishable in logs.
        """
        if name:
            self.name = name

    @classmethod
    def from_params(cls, params: Mapping[str, float], name: str | None = None) -> Strategy:
        """Build an instance from a configuration ``params`` block.

        The default passes through only those parameters that match a keyword
        argument of ``__init__``, so an unrecognised key in YAML is ignored
        rather than raising. Override this when parameters need coercion — the
        YAML loader produces floats, so an integer period must be cast.

        Args:
            params: Parameter mapping from configuration.
            name: Optional instance name.

        Returns:
            A configured strategy instance.
        """
        parameters = inspect.signature(cls.__init__).parameters
        kwargs: dict[str, object] = {
            key: value for key, value in params.items() if key in parameters
        }
        if 'name' in parameters:
            kwargs['name'] = name

        # Construction is inherently dynamic here: the subclass signature is not
        # known statically, which is exactly what this hook exists to bridge.
        factory = cast('Callable[..., Strategy]', cls)
        return factory(**kwargs)

    @property
    def required_history(self) -> int:
        """Minimum bars of warm-up this strategy needs before it can signal.

        The engine uses this to size its warm-up request. The default of zero
        suits strategies that keep no rolling state.
        """
        return 0

    def on_start(self, ctx: StrategyContext, history: Mapping[str, Sequence[Bar]]) -> None:
        """Prepare state before the first live bar.

        Warm-up bars arrive here rather than through :meth:`on_bar` precisely so
        that priming indicators cannot emit signals. A strategy that seeds a
        200-period average must not also fire 200 historical trades.

        Args:
            ctx: Read-only view of portfolio and parameters.
            history: Historical bars per symbol, oldest first.
        """

    def on_bar(self, bar: Bar, ctx: StrategyContext) -> list[Signal]:
        """React to a closed bar of one symbol.

        Per-symbol strategies override this. It is called by the default
        :meth:`on_bars`, once per closed bar per symbol, in time order.
        Implementations should be pure with respect to everything except their own
        indicator state — no I/O, no order submission, no sleeping.

        A cross-sectional strategy overrides :meth:`on_bars` instead and can leave
        this alone; the default returns no signals.

        Args:
            bar: The bar that just closed.
            ctx: Read-only view of portfolio and parameters.

        Returns:
            Zero or more signals. An empty list means "do nothing".
        """
        return []

    def on_bars(self, bars: Mapping[str, Bar], ctx: StrategyContext) -> list[Signal]:
        """React to every symbol's closed bar for one timestamp at once.

        Override this to rank or compare symbols against each other. The engine
        marks all of the batch's bars and applies all resulting fills before
        calling, so equity and positions are consistent across symbols.

        A symbol missing from ``bars`` had no bar at this timestamp (holiday,
        halt, not yet listed); implementations must tolerate that.

        The default feeds each bar to :meth:`on_bar` and concatenates the
        signals, so per-symbol strategies need not know this hook exists.

        Args:
            bars: The bar for each symbol that has one at this timestamp.
            ctx: Read-only view of portfolio and parameters.

        Returns:
            Zero or more signals.
        """
        return [signal for bar in bars.values() for signal in self.on_bar(bar, ctx)]

    def on_fill(self, fill: Fill, ctx: StrategyContext) -> None:
        """React to one of this strategy's orders executing.

        Args:
            fill: The execution.
            ctx: Read-only view of portfolio and parameters.
        """

    def on_stop(self, ctx: StrategyContext) -> None:
        """Release resources at the end of a session.

        Args:
            ctx: Read-only view of portfolio and parameters.
        """

    def __repr__(self) -> str:
        """Return a debug representation naming the strategy."""
        return f'{type(self).__name__}(name={self.name!r})'
