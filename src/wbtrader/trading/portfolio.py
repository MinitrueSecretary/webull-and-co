"""Position and profit-and-loss accounting.

One implementation serves live trading, paper trading and backtesting, so P&L
reported by a backtest is computed by exactly the code that will report it live.

Cost basis uses a weighted average. Adding to a position blends the price;
reducing one realises profit against the average and leaves the average
unchanged; flipping direction closes the old leg completely and opens the new
one at the fill price, so realised profit is attributed to the leg that earned it.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal

from wbtrader.core.enums import Side
from wbtrader.core.models import ZERO, ClosedTrade, Fill, Position

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Portfolio:
    """Cash, positions and realised profit for one trading session.

    Attributes:
        cash: Uncommitted cash.
        starting_cash: Cash at session start, the baseline for return figures.
        positions: Open positions keyed by symbol.
        closed_trades: Completed round trips, used for win-rate statistics.
        total_commission: Commission paid across the session.
        total_dividends: Dividends received across the session.
    """

    cash: Decimal
    starting_cash: Decimal = ZERO
    positions: dict[str, Position] = field(default_factory=dict)
    closed_trades: list[ClosedTrade] = field(default_factory=list)
    total_commission: Decimal = ZERO
    total_dividends: Decimal = ZERO

    def __post_init__(self) -> None:
        """Default the baseline to the opening cash balance."""
        if self.starting_cash == ZERO:
            self.starting_cash = self.cash

    # ----------------------------------------------------------------- #
    # Queries
    # ----------------------------------------------------------------- #

    def position(self, symbol: str) -> Position:
        """Return the position for a symbol, creating a flat one if absent.

        Args:
            symbol: Instrument ticker.

        Returns:
            The position; flat if the symbol has never been traded.
        """
        existing = self.positions.get(symbol)
        if existing is None:
            existing = Position(symbol=symbol)
            self.positions[symbol] = existing
        return existing

    def quantity_of(self, symbol: str) -> Decimal:
        """Return the signed quantity held in a symbol.

        Args:
            symbol: Instrument ticker.

        Returns:
            Positive when long, negative when short, zero when flat.
        """
        position = self.positions.get(symbol)
        return position.quantity if position else ZERO

    @property
    def open_positions(self) -> list[Position]:
        """Positions with non-zero exposure."""
        return [p for p in self.positions.values() if not p.is_flat]

    @property
    def market_value(self) -> Decimal:
        """Signed mark-to-market value of all holdings."""
        return sum((p.market_value for p in self.positions.values()), ZERO)

    @property
    def gross_exposure(self) -> Decimal:
        """Total absolute exposure, the figure risk limits are applied to."""
        return sum((p.exposure for p in self.positions.values()), ZERO)

    @property
    def equity(self) -> Decimal:
        """Cash plus the mark-to-market value of holdings."""
        return self.cash + self.market_value

    @property
    def realised_pnl(self) -> Decimal:
        """Profit banked by closing positions, net of nothing (commission is separate)."""
        return sum((p.realised_pnl for p in self.positions.values()), ZERO)

    @property
    def unrealised_pnl(self) -> Decimal:
        """Open profit across all positions at their last marked prices."""
        return sum((p.unrealised_pnl for p in self.positions.values()), ZERO)

    @property
    def total_pnl(self) -> Decimal:
        """Equity change since the session started."""
        return self.equity - self.starting_cash

    # ----------------------------------------------------------------- #
    # Mutation
    # ----------------------------------------------------------------- #

    def mark(self, symbol: str, price: Decimal) -> None:
        """Update the last known price for a symbol.

        Args:
            symbol: Instrument ticker.
            price: Latest price to mark against.
        """
        if price <= ZERO:
            return
        position = self.position(symbol)
        position.last_price = price
        self._track_extremes(position, price)

    def mark_all(self, prices: Mapping[str, Decimal]) -> None:
        """Update last known prices for several symbols.

        Args:
            prices: Mapping of symbol to price.
        """
        for symbol, price in prices.items():
            self.mark(symbol, price)

    def credit_dividend(self, symbol: str, per_share: Decimal) -> Decimal:
        """Credit the dividend on a position held going into an ex-date.

        Longs receive cash; shorts pay it. Call this before applying that day's
        fills: holding at the *close before* the ex-date is what earns the
        dividend, so a buy filling at the ex-date open does not.

        Args:
            symbol: Instrument ticker.
            per_share: Dividend per share, in the units positions are held in.

        Returns:
            The cash credited (negative for a short), zero when flat.
        """
        position = self.positions.get(symbol)
        if position is None or position.quantity == ZERO or per_share <= ZERO:
            return ZERO
        amount = position.quantity * per_share
        self.cash += amount
        self.total_dividends += amount
        position.dividends += amount
        return amount

    def apply_fill(self, fill: Fill) -> None:
        """Apply an execution to cash and positions.

        Partial fills need no special handling: each one is applied
        independently, and the weighted average absorbs them in order.

        Args:
            fill: The execution to apply.
        """
        position = self.position(fill.symbol)
        delta = fill.signed_quantity

        self.cash -= delta * fill.price
        self.cash -= fill.commission
        self.total_commission += fill.commission
        position.last_price = fill.price
        self._track_extremes(position, fill.price)

        if position.quantity == ZERO:
            self._open(position, delta, fill, fill.commission)
        elif (position.quantity > ZERO) == (delta > ZERO):
            position.open_commission += fill.commission
            self._increase(position, delta, fill.price)
        else:
            self._reduce_or_flip(position, delta, fill)

        logger.debug(
            'Fill applied: %s %s %s @ %s -> position %s, cash %s',
            fill.side.value,
            fill.quantity,
            fill.symbol,
            fill.price,
            position.quantity,
            self.cash,
        )

    @staticmethod
    def _track_extremes(position: Position, price: Decimal) -> None:
        """Widen the high/low water marks of an open holding."""
        if position.is_flat:
            return
        position.peak_price = max(position.peak_price, price)
        position.trough_price = (
            price if position.trough_price == ZERO else min(position.trough_price, price)
        )

    @staticmethod
    def _open(position: Position, quantity: Decimal, fill: Fill, commission: Decimal) -> None:
        """Start a fresh holding at the fill price."""
        position.quantity = quantity
        position.average_price = fill.price
        position.opened_at = fill.timestamp
        position.open_commission = commission
        position.peak_price = fill.price
        position.trough_price = fill.price
        position.entry_reason = fill.reason

    def _increase(self, position: Position, delta: Decimal, price: Decimal) -> None:
        """Add to a position, blending the cost basis."""
        total_cost = position.average_price * position.quantity + price * delta
        position.quantity += delta
        position.average_price = total_cost / position.quantity

    def _reduce_or_flip(self, position: Position, delta: Decimal, fill: Fill) -> None:
        """Reduce a position, closing it out and possibly opening the other side."""
        held = abs(position.quantity)
        closing = min(abs(delta), held)
        direction = Decimal('1') if position.quantity > ZERO else Decimal('-1')
        profit = (fill.price - position.average_price) * closing * direction

        # Entry commission is attributed pro rata to the quantity being closed, and
        # the fill's commission is split between the closing and any opening leg.
        entry_commission = position.open_commission * closing / held
        dividends = position.dividends * closing / held
        exit_commission = fill.commission * closing / abs(delta)
        entry = position.average_price

        position.realised_pnl += profit
        self.closed_trades.append(
            ClosedTrade(
                symbol=position.symbol,
                quantity=closing,
                entry_price=entry,
                exit_price=fill.price,
                profit=profit,
                closed_at=fill.timestamp,
                side=Side.BUY if direction > ZERO else Side.SELL,
                opened_at=position.opened_at,
                entry_commission=entry_commission,
                exit_commission=exit_commission,
                max_favourable_pct=_excursion_pct(position, entry, favourable=True),
                max_adverse_pct=_excursion_pct(position, entry, favourable=False),
                entry_reason=position.entry_reason,
                exit_reason=fill.reason,
                dividends=dividends,
            )
        )

        remaining = position.quantity + delta
        if remaining == ZERO:
            position.quantity = ZERO
            position.average_price = ZERO
            position.opened_at = None
            position.open_commission = ZERO
            position.peak_price = ZERO
            position.trough_price = ZERO
            position.entry_reason = ''
            position.dividends = ZERO
        elif (remaining > ZERO) == (position.quantity > ZERO):
            # Still on the same side: the average is unchanged by a partial close.
            position.quantity = remaining
            position.open_commission -= entry_commission
            position.dividends -= dividends
        else:
            # Flipped through zero: the new leg starts fresh at the fill price.
            position.dividends = ZERO
            self._open(position, remaining, fill, fill.commission - exit_commission)

    def apply_fills(self, fills: Iterable[Fill]) -> None:
        """Apply several executions in order.

        Args:
            fills: Executions to apply, oldest first.
        """
        for fill in fills:
            self.apply_fill(fill)

    def sync_positions(self, positions: Iterable[Position]) -> None:
        """Replace local positions with the broker's view.

        Used at startup in live mode so the engine begins from the account's
        actual holdings rather than assuming it is flat.

        Args:
            positions: Positions reported by the broker.
        """
        self.positions = {position.symbol: position for position in positions}
        logger.info('Synced %d positions from broker', len(self.positions))

    @property
    def win_count(self) -> int:
        """Number of profitable round trips."""
        return sum(1 for trade in self.closed_trades if trade.is_win)

    @property
    def loss_count(self) -> int:
        """Number of unprofitable round trips."""
        return sum(1 for trade in self.closed_trades if not trade.is_win)


def _excursion_pct(position: Position, entry: Decimal, *, favourable: bool) -> float:
    """Return the best or worst unrealised return of a holding, in percent."""
    if entry <= ZERO:
        return 0.0
    is_long = position.quantity > ZERO
    if favourable:
        move = position.peak_price - entry if is_long else entry - position.trough_price
    else:
        move = entry - position.trough_price if is_long else position.peak_price - entry
    return float(max(move, ZERO) / entry * 100)
