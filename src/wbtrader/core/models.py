"""Typed domain models shared by every layer above the SDK boundary.

Money and quantities are :class:`~decimal.Decimal` throughout. The Webull API
sends and receives prices as strings, so ``Decimal(text)`` is lossless in both
directions, and position accounting never accumulates binary-float error.
Indicator maths converts to ``float`` explicitly at the point of use.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal

from wbtrader.core.enums import (
    BrakeState,
    Category,
    OrderStatus,
    OrderType,
    Side,
    SignalAction,
    TimeInForce,
    Timespan,
)

ZERO = Decimal('0')
ONE = Decimal('1')


@dataclass(frozen=True, slots=True)
class Bar:
    """A single OHLCV candle for one symbol.

    Attributes:
        symbol: Instrument ticker, e.g. ``'AAPL'``.
        timestamp: Bar open time, timezone-aware and normalised to UTC.
        open: Opening trade price.
        high: Highest trade price in the interval.
        low: Lowest trade price in the interval.
        close: Closing trade price.
        volume: Shares or contracts traded in the interval.
        timespan: The interval this bar covers.
        adj_factor: Multiplier turning the price fields into total-return-adjusted
            prices (they fold in every *later* dividend). ``1`` when the source
            gives no dividend data or the bar is already adjusted.
        split_scale: Multiplier turning the price fields into the prices actually
            traded that day: ``traded = price * split_scale``. Greater than ``1``
            on bars before a split, because the price fields are split-adjusted.
        dividend: Cash dividend per share going ex on this bar, in the same
            (split-adjusted) units as the price fields; ``0`` on other bars.

    The price fields are what the broker fills against and the engine sizes with.
    Indicators that should measure total return read the ``adj_*`` properties.
    """

    symbol: str
    timestamp: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    timespan: Timespan
    adj_factor: Decimal = ONE
    split_scale: Decimal = ONE
    dividend: Decimal = ZERO

    def __post_init__(self) -> None:
        """Reject naive timestamps, which silently corrupt bar ordering."""
        if self.timestamp.tzinfo is None:
            raise ValueError(f'Bar timestamp must be timezone-aware: {self.timestamp!r}')

    @property
    def adj_open(self) -> Decimal:
        """Open on a total-return-adjusted basis."""
        return self.open * self.adj_factor

    @property
    def adj_high(self) -> Decimal:
        """High on a total-return-adjusted basis."""
        return self.high * self.adj_factor

    @property
    def adj_low(self) -> Decimal:
        """Low on a total-return-adjusted basis."""
        return self.low * self.adj_factor

    @property
    def adj_close(self) -> Decimal:
        """Close on a total-return-adjusted basis, for signals and indicators."""
        return self.close * self.adj_factor

    @property
    def traded_close(self) -> Decimal:
        """The close as it actually printed that day, before any later split."""
        return self.close * self.split_scale

    @property
    def dollar_volume(self) -> Decimal:
        """Traded value; unchanged by splits, so comparable across history."""
        return self.close * self.volume

    @property
    def typical_price(self) -> Decimal:
        """The ``(high + low + close) / 3`` price, used by VWAP-style indicators."""
        return (self.high + self.low + self.close) / Decimal('3')


@dataclass(frozen=True, slots=True)
class Quote:
    """A point-in-time snapshot of a symbol's market state.

    Bid and ask are optional because delayed or entitlement-limited feeds may
    return a last-trade price only.
    """

    symbol: str
    timestamp: datetime
    last_price: Decimal
    bid_price: Decimal | None = None
    ask_price: Decimal | None = None
    bid_size: Decimal | None = None
    ask_size: Decimal | None = None
    volume: Decimal | None = None
    previous_close: Decimal | None = None

    @property
    def mid_price(self) -> Decimal:
        """Midpoint of the spread, falling back to last price when unquoted."""
        if self.bid_price is not None and self.ask_price is not None:
            return (self.bid_price + self.ask_price) / Decimal('2')
        return self.last_price


@dataclass(frozen=True, slots=True)
class Instrument:
    """Static reference data for a tradable symbol."""

    symbol: str
    instrument_id: str
    category: Category
    name: str = ''
    currency: str = 'USD'
    lot_size: int = 1


@dataclass(frozen=True, slots=True)
class Signal:
    """A strategy's trading intent for one symbol.

    A signal is deliberately *not* an order: it carries no client order id, no
    account, and no sizing decision beyond an optional explicit target. The
    engine resolves it against the portfolio, the sizing policy and the risk
    limits before anything reaches a broker.

    Attributes:
        symbol: Instrument the intent applies to.
        action: What the strategy wants to happen.
        target_quantity: Absolute signed position to hold. Required for
            :attr:`~wbtrader.core.enums.SignalAction.SET_TARGET`, ignored otherwise.
        order_type: How to execute. Defaults to a market order.
        limit_price: Required when ``order_type`` is a limit variety.
        stop_price: Required for :attr:`~wbtrader.core.enums.SignalAction.SET_STOP`,
            ignored otherwise: the level of the protective stop on a long position.
        time_in_force: How long an entry or exit order stays working. Protective
            stops are always good-till-cancelled regardless of this field.
        risk_per_share: Initial risk per share (the distance to the intended stop).
            On an entry with no ``target_quantity`` the engine sizes the position
            from it; it is also what open-risk (heat) is counted from until a
            protective stop is placed.
        reason: Human-readable explanation, logged with the resulting order so
            every trade is traceable back to the rule that caused it.
    """

    symbol: str
    action: SignalAction
    target_quantity: Decimal | None = None
    order_type: OrderType = OrderType.MARKET
    limit_price: Decimal | None = None
    stop_price: Decimal | None = None
    time_in_force: TimeInForce = TimeInForce.DAY
    risk_per_share: Decimal | None = None
    reason: str = ''


@dataclass(frozen=True, slots=True)
class OrderRequest:
    """A fully-specified order, ready to be serialised for the API."""

    client_order_id: str
    symbol: str
    side: Side
    quantity: Decimal
    order_type: OrderType = OrderType.MARKET
    limit_price: Decimal | None = None
    stop_price: Decimal | None = None
    time_in_force: TimeInForce = TimeInForce.DAY
    reason: str = ''

    def __post_init__(self) -> None:
        """Validate the invariants the API would otherwise reject at the network edge."""
        if self.quantity <= ZERO:
            raise ValueError(f'Order quantity must be positive, got {self.quantity}')
        if self.order_type in _LIMIT_ORDER_TYPES and self.limit_price is None:
            raise ValueError(f'{self.order_type.value} order requires a limit_price')
        if self.order_type in _STOP_ORDER_TYPES and self.stop_price is None:
            raise ValueError(f'{self.order_type.value} order requires a stop_price')

    @property
    def notional_at(self) -> Decimal | None:
        """Order value at its own limit price, or ``None`` for market orders."""
        if self.limit_price is None:
            return None
        return self.quantity * self.limit_price


_LIMIT_ORDER_TYPES = frozenset({OrderType.LIMIT, OrderType.STOP_LOSS_LIMIT})
_STOP_ORDER_TYPES = frozenset(
    {OrderType.STOP_LOSS, OrderType.STOP_LOSS_LIMIT, OrderType.TRAILING_STOP_LOSS}
)


@dataclass(frozen=True, slots=True)
class Fill:
    """An execution against an order.

    A single order may produce several fills; the portfolio applies each one
    incrementally, so partial fills need no special handling upstream.
    """

    client_order_id: str
    symbol: str
    side: Side
    quantity: Decimal
    price: Decimal
    timestamp: datetime
    commission: Decimal = ZERO
    reason: str = ''
    """Why the order was placed, copied from the request for trade attribution."""

    @property
    def signed_quantity(self) -> Decimal:
        """Quantity signed by direction: positive to buy, negative to sell."""
        return self.quantity if self.side is Side.BUY else -self.quantity

    @property
    def gross_value(self) -> Decimal:
        """Trade value before commission."""
        return self.quantity * self.price


@dataclass(frozen=True, slots=True)
class RiskState:
    """Portfolio-level risk position, for strategies deciding how many entries to send.

    Attributes:
        brake: Current drawdown-brake state.
        open_positions: Symbols held or with an entry still working.
        max_positions: Effective position cap, or ``None`` when unlimited.
        free_slots: Entries that still fit under the cap, or ``None`` when unlimited.
        heat_pct: Open risk to stops as a percentage of equity.
        risk_per_trade_pct: Risk fraction the engine would size the next entry with.
    """

    brake: BrakeState
    open_positions: int
    max_positions: int | None
    free_slots: int | None
    heat_pct: float
    risk_per_trade_pct: Decimal


@dataclass(frozen=True, slots=True)
class Order:
    """Broker-side state of a submitted order."""

    client_order_id: str
    symbol: str
    side: Side
    quantity: Decimal
    status: OrderStatus
    order_type: OrderType = OrderType.MARKET
    filled_quantity: Decimal = ZERO
    average_fill_price: Decimal | None = None
    limit_price: Decimal | None = None
    broker_order_id: str | None = None
    created_at: datetime | None = None
    message: str = ''
    stop_price: Decimal | None = None

    @property
    def is_open(self) -> bool:
        """Whether the order may still receive fills."""
        return not self.status.is_terminal

    @property
    def remaining_quantity(self) -> Decimal:
        """Quantity not yet executed."""
        return max(ZERO, self.quantity - self.filled_quantity)


@dataclass(slots=True)
class Position:
    """A holding in one symbol, maintained by :class:`~wbtrader.trading.portfolio.Portfolio`.

    ``quantity`` is signed: positive is long, negative is short. ``average_price``
    tracks the cost basis of the currently open quantity only; it is reset when a
    position flips direction so that realised P&L is attributed to the correct leg.
    """

    symbol: str
    quantity: Decimal = ZERO
    average_price: Decimal = ZERO
    realised_pnl: Decimal = ZERO
    last_price: Decimal = ZERO
    opened_at: datetime | None = None
    """When the current holding was first opened; ``None`` while flat."""
    open_commission: Decimal = ZERO
    """Commission paid on fills that built the currently open quantity."""
    peak_price: Decimal = ZERO
    trough_price: Decimal = ZERO
    """Highest and lowest marked price since the holding was opened."""
    entry_reason: str = ''
    dividends: Decimal = ZERO
    """Dividends received while the currently open quantity was held."""

    @property
    def is_flat(self) -> bool:
        """Whether no exposure is held."""
        return self.quantity == ZERO

    @property
    def is_long(self) -> bool:
        """Whether the position is net long."""
        return self.quantity > ZERO

    @property
    def is_short(self) -> bool:
        """Whether the position is net short."""
        return self.quantity < ZERO

    @property
    def market_value(self) -> Decimal:
        """Signed mark-to-market value at the last known price."""
        return self.quantity * self.last_price

    @property
    def exposure(self) -> Decimal:
        """Absolute mark-to-market value, used for risk limits."""
        return abs(self.market_value)

    @property
    def unrealised_pnl(self) -> Decimal:
        """Open profit at the last known price."""
        if self.is_flat or self.last_price == ZERO:
            return ZERO
        return (self.last_price - self.average_price) * self.quantity


@dataclass(frozen=True, slots=True)
class ClosedTrade:
    """A round trip: quantity closed out of a position, with its realised profit.

    ``profit`` is the price move only, gross of commission and dividends;
    :attr:`net_profit` adds the dividends received and subtracts the entry and exit
    commission attributed to the closed quantity. The excursion figures are
    measured on marked prices (bar closes and fill prices), so they are
    approximations of the true intrabar extremes.
    """

    symbol: str
    quantity: Decimal
    entry_price: Decimal
    exit_price: Decimal
    profit: Decimal
    closed_at: datetime
    side: Side = Side.BUY
    """Direction of the position that was closed: ``BUY`` for long, ``SELL`` for short."""
    opened_at: datetime | None = None
    entry_commission: Decimal = ZERO
    exit_commission: Decimal = ZERO
    max_favourable_pct: float = 0.0
    """Best unrealised return reached while the trade was open, in percent."""
    max_adverse_pct: float = 0.0
    """Worst unrealised drawdown reached while the trade was open, in percent."""
    entry_reason: str = ''
    exit_reason: str = ''
    dividends: Decimal = ZERO
    """Dividends received on the closed quantity while it was held."""

    @property
    def is_win(self) -> bool:
        """Whether the round trip finished profitable."""
        return self.profit + self.dividends > ZERO

    @property
    def commission(self) -> Decimal:
        """Total commission paid to open and close this quantity."""
        return self.entry_commission + self.exit_commission

    @property
    def net_profit(self) -> Decimal:
        """Profit after commission."""
        return self.profit + self.dividends - self.commission

    @property
    def entry_value(self) -> Decimal:
        """Cost of the closed quantity at the entry price."""
        return self.quantity * self.entry_price


@dataclass(frozen=True, slots=True)
class AccountBalance:
    """Cash and buying power reported by the broker."""

    account_id: str
    currency: str = 'USD'
    total_value: Decimal = ZERO
    cash_balance: Decimal = ZERO
    buying_power: Decimal = ZERO
    unrealised_pnl: Decimal = ZERO


@dataclass(frozen=True, slots=True)
class AccountInfo:
    """Identity of a trading account returned by ``get_account_list``."""

    account_id: str
    account_type: str = ''
    currency: str = 'USD'
    status: str = ''


@dataclass(frozen=True, slots=True)
class PreviewResult:
    """Outcome of a pre-trade ``preview_order`` call.

    ``ok`` false means the broker would reject the order; ``message`` carries the
    reason so it can be logged without a failed submission.
    """

    ok: bool
    message: str = ''
    estimated_cost: Decimal | None = None
    estimated_commission: Decimal | None = None


@dataclass(slots=True)
class BacktestStats:
    """Summary performance statistics for a completed backtest."""

    starting_equity: Decimal = ZERO
    ending_equity: Decimal = ZERO
    total_return_pct: float = 0.0
    annualised_return_pct: float = 0.0
    max_drawdown_pct: float = 0.0
    sharpe_ratio: float = 0.0
    trade_count: int = 0
    win_count: int = 0
    loss_count: int = 0
    total_commission: Decimal = ZERO
    total_dividends: Decimal = ZERO
    equity_curve: list[tuple[datetime, Decimal]] = field(default_factory=list)
    exposure_curve: list[tuple[datetime, Decimal]] = field(default_factory=list)
    """Gross position value at each equity-curve timestamp."""
    trades: list[ClosedTrade] = field(default_factory=list)
    """Every round trip closed during the replay, in closing order."""
    open_positions: list[Position] = field(default_factory=list)
    """Snapshots of positions still open when the replay ended."""

    @property
    def win_rate_pct(self) -> float:
        """Percentage of closed trades that were profitable."""
        closed = self.win_count + self.loss_count
        if closed == 0:
            return 0.0
        return 100.0 * self.win_count / closed


def utc_now() -> datetime:
    """Return the current time as a timezone-aware UTC datetime.

    Centralised so tests can monkeypatch a single function rather than chasing
    ``datetime.now`` calls across modules.
    """
    return datetime.now(UTC)


__all__ = [
    'ONE',
    'ZERO',
    'AccountBalance',
    'AccountInfo',
    'BacktestStats',
    'Bar',
    'Fill',
    'Instrument',
    'Order',
    'OrderRequest',
    'Position',
    'PreviewResult',
    'Quote',
    'RiskState',
    'Signal',
    'replace',
    'utc_now',
]
