"""The single boundary between raw Webull JSON and typed domain models.

Nothing else in the package touches a ``requests.Response`` or an untyped dict.
That matters because Webull does not publish complete response schemas: field
names have to be discovered against a live account. Keeping every parse in one
module means correcting a field name is a one-line change here, not a refactor.

The parsers are deliberately permissive. Each value is looked up through a list
of candidate keys covering the camelCase and snake_case spellings the API is
known to mix, and unknown enum values degrade to ``UNKNOWN`` rather than raising,
so an unrecognised order status never takes down a running engine.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import TypeVar

from wbtrader.core.enums import Category, OrderStatus, OrderType, Side, Timespan
from wbtrader.core.errors import ParseError, WebullAPIError
from wbtrader.core.models import (
    ZERO,
    AccountBalance,
    AccountInfo,
    Bar,
    Instrument,
    Order,
    Position,
    PreviewResult,
    Quote,
)

EnumT = TypeVar('EnumT', bound=Enum)

_MAX_BODY_CHARS = 500
_MILLIS_THRESHOLD = 100_000_000_000
"""Epoch values above this are milliseconds, not seconds (year 5138 in seconds)."""


# --------------------------------------------------------------------------- #
# Primitive coercion
# --------------------------------------------------------------------------- #


def as_mapping(value: object) -> Mapping[str, object] | None:
    """Return ``value`` as a string-keyed mapping, or ``None`` if it is not one."""
    if isinstance(value, Mapping):
        return {str(k): v for k, v in value.items()}
    return None


def as_sequence(value: object) -> Sequence[object]:
    """Return ``value`` as a list, wrapping a lone mapping and ignoring ``None``.

    Endpoints are inconsistent about returning a bare object versus a
    single-element list, so callers get a uniform sequence either way.
    """
    if value is None:
        return []
    if isinstance(value, Mapping):
        return [value]
    if isinstance(value, str | bytes):
        return []
    if isinstance(value, Sequence):
        return list(value)
    return []


def pick(data: Mapping[str, object], *keys: str) -> object | None:
    """Return the first present, non-empty value among ``keys``.

    Args:
        data: Mapping to search.
        *keys: Candidate key spellings, in preference order.

    Returns:
        The first usable value, or ``None`` if none of the keys yield one.
    """
    for key in keys:
        if key in data:
            value = data[key]
            if value is not None and value != '':
                return value
    return None


def to_decimal(value: object, default: Decimal | None = None) -> Decimal | None:
    """Convert an API value to :class:`~decimal.Decimal`.

    Prices arrive as strings, so ``Decimal(str(value))`` preserves them exactly.
    Unparseable values yield ``default`` instead of raising, because a single bad
    optional field should not discard an otherwise usable record.

    Args:
        value: Raw value from the payload.
        default: Result when the value is missing or unparseable.

    Returns:
        The parsed decimal, or ``default``.
    """
    if value is None or value == '':
        return default
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        return default
    if isinstance(value, int | float | str):
        try:
            return Decimal(str(value).strip())
        except (InvalidOperation, ValueError):
            return default
    return default


def require_decimal(data: Mapping[str, object], *keys: str) -> Decimal:
    """Return a mandatory decimal field.

    Args:
        data: Mapping to search.
        *keys: Candidate key spellings.

    Returns:
        The parsed decimal.

    Raises:
        ParseError: If no candidate key holds a parseable number.
    """
    result = to_decimal(pick(data, *keys))
    if result is None:
        raise ParseError(
            f'Missing required numeric field (tried {keys}) in payload keys={sorted(data)}'
        )
    return result


def decimal_or_zero(data: Mapping[str, object], *keys: str) -> Decimal:
    """Return a decimal field, defaulting to zero when absent or unparseable.

    Args:
        data: Mapping to search.
        *keys: Candidate key spellings, in preference order.

    Returns:
        The parsed decimal, or zero.
    """
    return to_decimal(pick(data, *keys), ZERO) or ZERO


def to_str(value: object, default: str = '') -> str:
    """Convert an API value to a string, mapping ``None`` to ``default``."""
    if value is None:
        return default
    if isinstance(value, str):
        return value
    return str(value)


def to_int(value: object, default: int = 0) -> int:
    """Convert an API value to an int, falling back to ``default`` on failure."""
    parsed = to_decimal(value)
    if parsed is None:
        return default
    try:
        return int(parsed)
    except (InvalidOperation, ValueError, OverflowError):
        return default


def to_datetime(value: object, default: datetime | None = None) -> datetime | None:
    """Parse a timestamp in any of the forms Webull returns.

    Handles epoch seconds, epoch milliseconds, and ISO-8601 strings with or
    without an offset. Naive results are assumed UTC; aware results are converted
    to UTC so all bar comparisons happen on one clock.

    Args:
        value: Raw timestamp value.
        default: Result when the value cannot be parsed.

    Returns:
        A timezone-aware UTC datetime, or ``default``.
    """
    if value is None or value == '':
        return default

    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)

    if isinstance(value, int | float) and not isinstance(value, bool):
        return _from_epoch(float(value))

    if isinstance(value, str):
        text = value.strip()
        # A bare digit string is an epoch, not an ISO date.
        if text.lstrip('-').isdigit():
            return _from_epoch(float(text))
        try:
            parsed = datetime.fromisoformat(text.replace('Z', '+00:00'))
        except ValueError:
            return default
        return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)

    return default


def _from_epoch(raw: float) -> datetime | None:
    """Build a UTC datetime from an epoch value in seconds or milliseconds."""
    seconds = raw / 1000.0 if abs(raw) >= _MILLIS_THRESHOLD else raw
    try:
        return datetime.fromtimestamp(seconds, tz=UTC)
    except (OverflowError, OSError, ValueError):
        return None


def _to_enum(enum_cls: type[EnumT], value: object, default: EnumT) -> EnumT:
    """Map a raw string onto an enum member, falling back to ``default``.

    Matching is case-insensitive and ignores spaces and hyphens, which absorbs the
    formatting differences between endpoints.
    """
    text = to_str(value).strip().upper().replace(' ', '_').replace('-', '_')
    if not text:
        return default
    try:
        return enum_cls[text]
    except KeyError:
        return default


# --------------------------------------------------------------------------- #
# Response envelope
# --------------------------------------------------------------------------- #


def unwrap(response: object, *, context: str) -> object:
    """Validate an SDK response and return its decoded body.

    The SDK hands back a raw ``requests.Response`` for every call and never
    raises on an error status, so this check is what turns a silent failure into
    a typed exception.

    Args:
        response: The object returned by an SDK method.
        context: Short description of the call, used in error messages.

    Returns:
        The decoded JSON body.

    Raises:
        WebullAPIError: If the status is not 200 or the body is not valid JSON.
    """
    status = getattr(response, 'status_code', None)
    text = to_str(getattr(response, 'text', ''))[:_MAX_BODY_CHARS]

    if status != 200:
        code, message = _extract_error(response)
        raise WebullAPIError(
            f'{context} failed: {message or "non-200 response"}',
            status_code=status if isinstance(status, int) else None,
            code=code,
            body=text,
        )

    json_method = getattr(response, 'json', None)
    if not callable(json_method):
        raise WebullAPIError(f'{context}: response object has no json()', body=text)

    try:
        body: object = json_method()
    except ValueError as exc:
        raise WebullAPIError(f'{context}: response body was not JSON', body=text) from exc

    # Some endpoints return 200 with an error envelope rather than an error status.
    envelope = as_mapping(body)
    if envelope is not None:
        code = to_str(pick(envelope, 'code', 'errorCode', 'error_code'))
        if code and code not in {'0', '200', 'OK', 'SUCCESS'}:
            message = to_str(pick(envelope, 'msg', 'message', 'errorMsg', 'error_msg'))
            raise WebullAPIError(f'{context} failed: {message}', status_code=200, code=code)
        # Unwrap a `data` envelope when one is present.
        if 'data' in envelope and _looks_like_envelope(envelope):
            return envelope['data']

    return body


def _looks_like_envelope(payload: Mapping[str, object]) -> bool:
    """Whether a mapping is a ``{code, msg, data}`` wrapper rather than the record itself."""
    return bool({'code', 'msg', 'message', 'success'} & set(payload))


def _extract_error(response: object) -> tuple[str, str]:
    """Best-effort extraction of ``(code, message)`` from a failed response."""
    json_method = getattr(response, 'json', None)
    if not callable(json_method):
        return '', ''
    try:
        body = as_mapping(json_method())
    except ValueError:
        return '', ''
    if body is None:
        return '', ''
    code = to_str(pick(body, 'code', 'errorCode', 'error_code'))
    message = to_str(pick(body, 'msg', 'message', 'errorMsg', 'error_msg', 'detail'))
    return code, message


# --------------------------------------------------------------------------- #
# Market data
# --------------------------------------------------------------------------- #

_TIMESTAMP_KEYS = ('tradeTime', 'trade_time', 'timestamp', 'timeStamp', 'time', 'date')


def parse_bars(payload: object, *, symbol: str, timespan: Timespan) -> list[Bar]:
    """Parse a historical-bars response into ascending-time :class:`~wbtrader.core.models.Bar`s.

    Accepts every layout observed from the bars endpoints: a bare list of bars, a
    ``{symbol, data: [...]}`` record, or a list of such records (the batch call).
    Bars that lack a usable timestamp or close price are skipped rather than
    aborting the whole fetch.

    Args:
        payload: Decoded body from :func:`unwrap`.
        symbol: Symbol to stamp on the bars when the payload omits it.
        timespan: Interval the bars represent.

    Returns:
        Bars sorted oldest-first and de-duplicated by timestamp.
    """
    bars: list[Bar] = []
    for record in _iter_bar_records(payload, symbol):
        raw_bar, record_symbol = record
        parsed = _parse_bar(raw_bar, symbol=record_symbol, timespan=timespan)
        if parsed is not None:
            bars.append(parsed)

    by_timestamp = {bar.timestamp: bar for bar in bars}
    return [by_timestamp[key] for key in sorted(by_timestamp)]


def _iter_bar_records(
    payload: object, default_symbol: str
) -> Iterable[tuple[Mapping[str, object], str]]:
    """Yield ``(bar_mapping, symbol)`` pairs from any bars payload layout."""
    for item in as_sequence(payload):
        mapping = as_mapping(item)
        if mapping is None:
            continue

        nested = pick(mapping, 'data', 'bars', 'candles', 'klines', 'list')
        if nested is not None:
            record_symbol = to_str(pick(mapping, 'symbol', 'ticker'), default_symbol)
            for inner in as_sequence(nested):
                inner_mapping = as_mapping(inner)
                if inner_mapping is not None:
                    yield inner_mapping, record_symbol
            continue

        # No nesting: the mapping is a bar itself.
        yield mapping, to_str(pick(mapping, 'symbol', 'ticker'), default_symbol)


def _parse_bar(data: Mapping[str, object], *, symbol: str, timespan: Timespan) -> Bar | None:
    """Parse one bar mapping, returning ``None`` when it is unusable."""
    timestamp = to_datetime(pick(data, *_TIMESTAMP_KEYS))
    close = to_decimal(pick(data, 'close', 'c', 'closePrice', 'close_price'))
    if timestamp is None or close is None:
        return None

    open_ = to_decimal(pick(data, 'open', 'o', 'openPrice', 'open_price'), close)
    high = to_decimal(pick(data, 'high', 'h', 'highPrice', 'high_price'), close)
    low = to_decimal(pick(data, 'low', 'l', 'lowPrice', 'low_price'), close)
    volume = to_decimal(pick(data, 'volume', 'v', 'vol'), ZERO)

    # `to_decimal` only returns None when its default is None; these all have one.
    assert open_ is not None and high is not None and low is not None and volume is not None
    return Bar(
        symbol=symbol,
        timestamp=timestamp,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        timespan=timespan,
    )


def parse_quote(payload: object, *, symbol: str) -> Quote:
    """Parse a snapshot or quote response into a :class:`~wbtrader.core.models.Quote`.

    Args:
        payload: Decoded body from :func:`unwrap`.
        symbol: Symbol to stamp on the quote when the payload omits it.

    Returns:
        The parsed quote.

    Raises:
        ParseError: If no record or no usable price is present.
    """
    records = as_sequence(payload)
    data = as_mapping(records[0]) if records else as_mapping(payload)
    if data is None:
        raise ParseError(f'Snapshot payload for {symbol} contained no record: {payload!r:.200}')

    last_price = to_decimal(
        pick(data, 'price', 'lastPrice', 'last_price', 'close', 'tradePrice', 'trade_price')
    )
    bid = _first_level(data, ('bidList', 'bid_list', 'bids'), ('bidPrice', 'bid_price', 'bid'))
    ask = _first_level(data, ('askList', 'ask_list', 'asks'), ('askPrice', 'ask_price', 'ask'))

    if last_price is None:
        last_price = _mid_or_none(bid[0], ask[0])
    if last_price is None:
        raise ParseError(f'Snapshot for {symbol} has no usable price; keys={sorted(data)}')

    timestamp = to_datetime(pick(data, *_TIMESTAMP_KEYS)) or datetime.now(UTC)
    return Quote(
        symbol=to_str(pick(data, 'symbol', 'ticker'), symbol),
        timestamp=timestamp,
        last_price=last_price,
        bid_price=bid[0],
        ask_price=ask[0],
        bid_size=bid[1],
        ask_size=ask[1],
        volume=to_decimal(pick(data, 'volume', 'vol')),
        previous_close=to_decimal(pick(data, 'preClose', 'pre_close', 'previousClose')),
    )


def _first_level(
    data: Mapping[str, object],
    list_keys: tuple[str, ...],
    flat_keys: tuple[str, ...],
) -> tuple[Decimal | None, Decimal | None]:
    """Extract top-of-book ``(price, size)`` from either a depth list or flat fields."""
    levels = as_sequence(pick(data, *list_keys))
    if levels:
        level = as_mapping(levels[0])
        if level is not None:
            return (
                to_decimal(pick(level, 'price', 'p')),
                to_decimal(pick(level, 'size', 'volume', 'quantity', 'qty')),
            )
    return to_decimal(pick(data, *flat_keys)), None


def _mid_or_none(bid: Decimal | None, ask: Decimal | None) -> Decimal | None:
    """Midpoint of a two-sided quote, or ``None`` if either side is missing."""
    if bid is None or ask is None:
        return None
    return (bid + ask) / Decimal('2')


def parse_instrument(payload: object, *, symbol: str, category: Category) -> Instrument:
    """Parse an instrument-lookup response.

    Args:
        payload: Decoded body from :func:`unwrap`.
        symbol: Symbol that was requested.
        category: Category that was requested.

    Returns:
        The parsed instrument.

    Raises:
        ParseError: If the payload holds no instrument record.
    """
    records = as_sequence(payload)
    data = as_mapping(records[0]) if records else as_mapping(payload)
    if data is None:
        raise ParseError(f'No instrument record for {symbol}')

    return Instrument(
        symbol=to_str(pick(data, 'symbol', 'ticker'), symbol),
        instrument_id=to_str(pick(data, 'instrument_id', 'instrumentId', 'tickerId', 'id')),
        category=category,
        name=to_str(pick(data, 'name', 'shortName', 'short_name', 'tickerName')),
        currency=to_str(pick(data, 'currency', 'currencyCode'), 'USD'),
        lot_size=to_int(pick(data, 'lotSize', 'lot_size', 'minTradeUnit'), 1),
    )


# --------------------------------------------------------------------------- #
# Account
# --------------------------------------------------------------------------- #


def parse_accounts(payload: object) -> list[AccountInfo]:
    """Parse ``get_account_list`` into account identities.

    Args:
        payload: Decoded body from :func:`unwrap`.

    Returns:
        Every account found, possibly empty.
    """
    source = payload
    envelope = as_mapping(payload)
    if envelope is not None:
        nested = pick(envelope, 'accounts', 'account_list', 'accountList', 'data', 'list')
        if nested is not None:
            source = nested

    accounts: list[AccountInfo] = []
    for item in as_sequence(source):
        data = as_mapping(item)
        if data is None:
            continue
        account_id = to_str(pick(data, 'account_id', 'accountId', 'id', 'secAccountId'))
        if not account_id:
            continue
        accounts.append(
            AccountInfo(
                account_id=account_id,
                account_type=to_str(pick(data, 'account_type', 'accountType', 'type')),
                currency=to_str(pick(data, 'currency', 'currencyCode'), 'USD'),
                status=to_str(pick(data, 'status', 'accountStatus', 'state')),
            )
        )
    return accounts


def parse_balance(payload: object, *, account_id: str) -> AccountBalance:
    """Parse ``get_account_balance`` into an :class:`~wbtrader.core.models.AccountBalance`.

    Args:
        payload: Decoded body from :func:`unwrap`.
        account_id: Account the balance belongs to.

    Returns:
        The parsed balance, with zeros for fields the payload omits.
    """
    data = as_mapping(payload)
    if data is None:
        records = as_sequence(payload)
        data = as_mapping(records[0]) if records else None
    if data is None:
        return AccountBalance(account_id=account_id)

    # Some regions nest the numbers under a per-currency list.
    nested = as_sequence(pick(data, 'account_currency_assets', 'accountCurrencyAssets', 'assets'))
    if nested:
        first = as_mapping(nested[0])
        if first is not None:
            data = {**data, **first}

    return AccountBalance(
        account_id=to_str(pick(data, 'account_id', 'accountId'), account_id),
        currency=to_str(pick(data, 'currency', 'currencyCode'), 'USD'),
        total_value=decimal_or_zero(data, 'total_asset', 'totalAsset', 'netLiquidation'),
        cash_balance=decimal_or_zero(data, 'cash_balance', 'cashBalance', 'totalCash'),
        buying_power=decimal_or_zero(data, 'buying_power', 'buyingPower', 'dayBuyingPower'),
        unrealised_pnl=decimal_or_zero(data, 'unrealized_profit_loss', 'unrealizedProfitLoss'),
    )


def parse_positions(payload: object) -> list[Position]:
    """Parse ``get_account_position`` into positions.

    Short holdings are reported by some endpoints as a positive quantity with a
    ``SHORT``/``SELL`` direction field, so the sign is reconstructed here.

    Args:
        payload: Decoded body from :func:`unwrap`.

    Returns:
        Every non-empty position found.
    """
    source = payload
    envelope = as_mapping(payload)
    if envelope is not None:
        nested = pick(envelope, 'positions', 'holdings', 'items', 'data', 'list')
        if nested is not None:
            source = nested

    positions: list[Position] = []
    for item in as_sequence(source):
        data = as_mapping(item)
        if data is None:
            continue
        symbol = to_str(pick(data, 'symbol', 'ticker'))
        quantity = decimal_or_zero(data, 'quantity', 'qty', 'position', 'holdings')
        if not symbol or quantity == ZERO:
            continue

        direction = to_str(pick(data, 'position_side', 'positionSide', 'direction', 'side')).upper()
        if direction in {'SHORT', 'SELL'} and quantity > ZERO:
            quantity = -quantity

        positions.append(
            Position(
                symbol=symbol,
                quantity=quantity,
                average_price=decimal_or_zero(data, 'cost_price', 'costPrice', 'avgCost'),
                realised_pnl=decimal_or_zero(data, 'realized_profit_loss', 'realizedPnl'),
                last_price=decimal_or_zero(data, 'last_price', 'lastPrice', 'marketPrice'),
            )
        )
    return positions


# --------------------------------------------------------------------------- #
# Orders
# --------------------------------------------------------------------------- #

_STATUS_ALIASES: dict[str, OrderStatus] = {
    'PENDING': OrderStatus.PENDING,
    'PENDING_SUBMIT': OrderStatus.PENDING,
    'PENDINGSUBMIT': OrderStatus.PENDING,
    'SUBMITTED': OrderStatus.SUBMITTED,
    'WORKING': OrderStatus.SUBMITTED,
    'QUEUED': OrderStatus.SUBMITTED,
    'LIVE': OrderStatus.SUBMITTED,
    'PARTIAL_FILLED': OrderStatus.PARTIALLY_FILLED,
    'PARTIALLY_FILLED': OrderStatus.PARTIALLY_FILLED,
    'PARTIAL': OrderStatus.PARTIALLY_FILLED,
    'FILLED': OrderStatus.FILLED,
    'COMPLETED': OrderStatus.FILLED,
    'CANCELLED': OrderStatus.CANCELLED,
    'CANCELED': OrderStatus.CANCELLED,
    'CANCELLING': OrderStatus.CANCELLED,
    'REJECTED': OrderStatus.REJECTED,
    'FAILED': OrderStatus.REJECTED,
    'EXPIRED': OrderStatus.EXPIRED,
}


def parse_order_status(value: object) -> OrderStatus:
    """Map a broker status string onto :class:`~wbtrader.core.enums.OrderStatus`.

    Unknown values become :attr:`~wbtrader.core.enums.OrderStatus.UNKNOWN` so that a
    vocabulary change on the broker side degrades gracefully.

    Args:
        value: Raw status field.

    Returns:
        The normalised status.
    """
    text = to_str(value).strip().upper().replace(' ', '_').replace('-', '_')
    return _STATUS_ALIASES.get(text, OrderStatus.UNKNOWN)


def parse_order(payload: object) -> Order:
    """Parse a single order record.

    Args:
        payload: Decoded body from :func:`unwrap`, or one element of a list.

    Returns:
        The parsed order.

    Raises:
        ParseError: If the payload is not an order record.
    """
    data = as_mapping(payload)
    if data is None:
        records = as_sequence(payload)
        data = as_mapping(records[0]) if records else None
    if data is None:
        raise ParseError(f'Not an order record: {payload!r:.200}')

    # A place_order response nests the order under `orders` on some regions.
    nested = as_sequence(pick(data, 'orders', 'order_list', 'items'))
    if nested:
        inner = as_mapping(nested[0])
        if inner is not None:
            data = {**data, **inner}

    quantity = decimal_or_zero(data, 'quantity', 'qty', 'total_quantity', 'totalQuantity')
    filled = decimal_or_zero(data, 'filled_quantity', 'filledQuantity', 'filledQty')

    return Order(
        client_order_id=to_str(pick(data, 'client_order_id', 'clientOrderId')),
        symbol=to_str(pick(data, 'symbol', 'ticker')),
        side=_to_enum(Side, pick(data, 'side', 'orderSide', 'action'), Side.BUY),
        quantity=quantity,
        status=parse_order_status(pick(data, 'order_status', 'orderStatus', 'status')),
        order_type=_to_enum(OrderType, pick(data, 'order_type', 'orderType'), OrderType.MARKET),
        filled_quantity=filled,
        average_fill_price=to_decimal(pick(data, 'avg_filled_price', 'avgFilledPrice', 'avgPrice')),
        limit_price=to_decimal(pick(data, 'limit_price', 'limitPrice', 'lmtPrice')),
        broker_order_id=to_str(pick(data, 'order_id', 'orderId')) or None,
        created_at=to_datetime(pick(data, 'create_time', 'createTime', 'placedTime')),
        message=to_str(pick(data, 'failure_reason', 'failureReason', 'msg', 'message')),
        stop_price=to_decimal(pick(data, 'stop_price', 'stopPrice', 'auxPrice')),
    )


def parse_orders(payload: object) -> list[Order]:
    """Parse an order-list response.

    Args:
        payload: Decoded body from :func:`unwrap`.

    Returns:
        Every order record found; malformed entries are skipped.
    """
    source = payload
    envelope = as_mapping(payload)
    if envelope is not None:
        nested = pick(envelope, 'orders', 'order_list', 'orderList', 'items', 'data', 'list')
        if nested is not None:
            source = nested

    orders: list[Order] = []
    for item in as_sequence(source):
        try:
            orders.append(parse_order(item))
        except ParseError:
            continue
    return orders


def parse_preview(payload: object) -> PreviewResult:
    """Parse a ``preview_order`` response into a pass/fail verdict.

    Webull signals a failed preview through a message or error field rather than
    an error status, so absence of an error is treated as approval.

    Args:
        payload: Decoded body from :func:`unwrap`.

    Returns:
        The preview verdict, with cost estimates when the payload provides them.
    """
    data = as_mapping(payload)
    if data is None:
        records = as_sequence(payload)
        data = as_mapping(records[0]) if records else None
    if data is None:
        return PreviewResult(ok=True)

    error_message = to_str(
        pick(data, 'error_msg', 'errorMsg', 'failure_reason', 'failureReason', 'msg', 'message')
    )
    code = to_str(pick(data, 'code', 'errorCode', 'error_code'))
    ok = not error_message and code in {'', '0', '200', 'OK', 'SUCCESS'}

    return PreviewResult(
        ok=ok,
        message=error_message or code,
        estimated_cost=to_decimal(pick(data, 'estimated_cost', 'estimatedCost', 'cost', 'amount')),
        estimated_commission=to_decimal(
            pick(data, 'estimated_commission', 'estimatedCommission', 'commission', 'fee')
        ),
    )
