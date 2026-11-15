"""Domain enums, decoupled from the Webull SDK's own enum classes.

Defining our own means strategy and engine code never imports ``webull.*``, and
the wire-format strings live in exactly one place. The ``value`` of each member
is the literal string the Webull OpenAPI expects, so serialisation is just
``member.value``.
"""

from __future__ import annotations

from enum import StrEnum


class Side(StrEnum):
    """Order side as accepted by the Webull order API."""

    BUY = 'BUY'
    SELL = 'SELL'
    SHORT = 'SHORT'


class OrderType(StrEnum):
    """Order type as accepted by the Webull order API."""

    MARKET = 'MARKET'
    LIMIT = 'LIMIT'
    STOP_LOSS = 'STOP_LOSS'
    STOP_LOSS_LIMIT = 'STOP_LOSS_LIMIT'
    TRAILING_STOP_LOSS = 'TRAILING_STOP_LOSS'


class TimeInForce(StrEnum):
    """Order lifetime as accepted by the Webull order API."""

    DAY = 'DAY'
    GTC = 'GTC'
    IOC = 'IOC'


class OrderStatus(StrEnum):
    """Normalised order lifecycle state.

    The API returns a wider vocabulary than this; :func:`wbtrader.api.adapters.parse_order_status`
    maps unknown values to :attr:`UNKNOWN` rather than raising, so a new broker-side
    status never crashes a running engine.
    """

    PENDING = 'PENDING'
    SUBMITTED = 'SUBMITTED'
    PARTIALLY_FILLED = 'PARTIALLY_FILLED'
    FILLED = 'FILLED'
    CANCELLED = 'CANCELLED'
    REJECTED = 'REJECTED'
    EXPIRED = 'EXPIRED'
    UNKNOWN = 'UNKNOWN'

    @property
    def is_terminal(self) -> bool:
        """Whether no further fills can occur for an order in this state."""
        return self in _TERMINAL_STATUSES


_TERMINAL_STATUSES = frozenset(
    {
        OrderStatus.FILLED,
        OrderStatus.CANCELLED,
        OrderStatus.REJECTED,
        OrderStatus.EXPIRED,
    }
)


class SignalAction(StrEnum):
    """What a strategy wants to happen, expressed as intent rather than an order.

    The engine translates these into sized orders. Strategies stay free of
    position arithmetic, account state, and API payload shapes.
    """

    ENTER_LONG = 'ENTER_LONG'
    ENTER_SHORT = 'ENTER_SHORT'
    EXIT = 'EXIT'
    SET_TARGET = 'SET_TARGET'
    SET_STOP = 'SET_STOP'
    CANCEL_STOP = 'CANCEL_STOP'


class BrakeState(StrEnum):
    """Where the drawdown brake currently stands."""

    NORMAL = 'NORMAL'
    REDUCED = 'REDUCED'
    NO_ENTRIES = 'NO_ENTRIES'


class Category(StrEnum):
    """Instrument category, matching ``webull.data.common.category.Category`` names.

    Note there is no ``TH_STOCK``: a Webull Thailand account reaches the US, HK,
    crypto and futures markets through this API, not the Thai market.
    """

    US_STOCK = 'US_STOCK'
    US_ETF = 'US_ETF'
    US_OPTION = 'US_OPTION'
    US_CRYPTO = 'US_CRYPTO'
    US_FUTURES = 'US_FUTURES'
    HK_STOCK = 'HK_STOCK'
    HK_ETF = 'HK_ETF'
    CN_STOCK = 'CN_STOCK'


class Timespan(StrEnum):
    """Bar interval, matching ``webull.data.common.timespan.Timespan`` names."""

    S5 = 'S5'
    S15 = 'S15'
    M1 = 'M1'
    M5 = 'M5'
    M15 = 'M15'
    M30 = 'M30'
    M60 = 'M60'
    M120 = 'M120'
    M240 = 'M240'
    D = 'D'
    W = 'W'
    M = 'M'
    Y = 'Y'

    @property
    def seconds(self) -> int:
        """Nominal length of the bar in seconds.

        Used to pace the polling feed and to annualise backtest statistics.
        Calendar spans use conventional trading-period approximations.
        """
        return _TIMESPAN_SECONDS[self]

    @property
    def bars_per_year(self) -> float:
        """Approximate number of bars in a trading year, for annualisation."""
        if self in _CALENDAR_BARS_PER_YEAR:
            return _CALENDAR_BARS_PER_YEAR[self]
        # 252 trading days x 6.5 hours of core session.
        return 252.0 * 6.5 * 3600.0 / self.seconds


_TIMESPAN_SECONDS: dict[Timespan, int] = {
    Timespan.S5: 5,
    Timespan.S15: 15,
    Timespan.M1: 60,
    Timespan.M5: 300,
    Timespan.M15: 900,
    Timespan.M30: 1800,
    Timespan.M60: 3600,
    Timespan.M120: 7200,
    Timespan.M240: 14400,
    Timespan.D: 86400,
    Timespan.W: 604800,
    Timespan.M: 2592000,
    Timespan.Y: 31536000,
}

_CALENDAR_BARS_PER_YEAR: dict[Timespan, float] = {
    Timespan.D: 252.0,
    Timespan.W: 52.0,
    Timespan.M: 12.0,
    Timespan.Y: 1.0,
}


class InstrumentType(StrEnum):
    """Instrument type field on the order payload."""

    EQUITY = 'EQUITY'
    OPTION = 'OPTION'
    CRYPTO = 'CRYPTO'
    FUTURES = 'FUTURES'


class Market(StrEnum):
    """Market field on the order payload."""

    US = 'US'
    HK = 'HK'


class TradingSession(StrEnum):
    """Which sessions an order may execute in."""

    CORE = 'CORE'
    ALL = 'ALL'
