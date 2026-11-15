"""Order serialisation for the Webull v3 order API.

Isolated in its own module because it encodes vendor-specific quirks that would
otherwise leak into the broker:

* every value is a string, including prices and quantities;
* ``client_order_id`` is both the idempotency key and the handle used to cancel
  or replace the order;
* ``combo_type`` and ``entrust_type`` are mandatory even for a plain single-leg
  equity order.
"""

from __future__ import annotations

import uuid
from decimal import ROUND_HALF_UP, Decimal

from wbtrader.core.enums import (
    InstrumentType,
    Market,
    OrderType,
    TradingSession,
)
from wbtrader.core.models import OrderRequest

PRICE_EXPONENT = Decimal('0.0001')
"""Prices are rounded to four decimals; the API rejects longer mantissas."""


def new_client_order_id() -> str:
    """Generate a unique client order id.

    Returns:
        A 32-character hex string, matching the format Webull's samples use.
    """
    return uuid.uuid4().hex


def format_price(value: Decimal) -> str:
    """Render a price for the API.

    Args:
        value: The price.

    Returns:
        A plain decimal string with no exponent and no trailing noise.
    """
    quantised = value.quantize(PRICE_EXPONENT, rounding=ROUND_HALF_UP).normalize()
    return f'{quantised:f}'


def format_quantity(value: Decimal) -> str:
    """Render a quantity for the API.

    Args:
        value: The quantity.

    Returns:
        A plain decimal string, integral where the value is whole.
    """
    normalised = value.normalize()
    if normalised == normalised.to_integral_value():
        return f'{normalised.to_integral_value():f}'
    return f'{normalised:f}'


def to_payload(
    request: OrderRequest,
    *,
    instrument_type: InstrumentType = InstrumentType.EQUITY,
    market: Market = Market.US,
    extended_hours: bool = False,
) -> dict[str, str]:
    """Serialise an order into the dict the v3 order API expects.

    Args:
        request: The order to serialise.
        instrument_type: Asset class of the instrument.
        market: Market the instrument trades on.
        extended_hours: Allow execution outside the core session.

    Returns:
        A string-valued payload ready for ``place_order`` or ``preview_order``.
    """
    session = TradingSession.ALL if extended_hours else TradingSession.CORE

    payload: dict[str, str] = {
        'combo_type': 'NORMAL',
        'client_order_id': request.client_order_id,
        'symbol': request.symbol,
        'instrument_type': instrument_type.value,
        'market': market.value,
        'order_type': request.order_type.value,
        'quantity': format_quantity(request.quantity),
        'support_trading_session': session.value,
        'side': request.side.value,
        'time_in_force': request.time_in_force.value,
        'entrust_type': 'QTY',
    }

    if request.limit_price is not None:
        payload['limit_price'] = format_price(request.limit_price)
    if request.stop_price is not None:
        payload['stop_price'] = format_price(request.stop_price)

    return payload


def limit_price_for(
    reference_price: Decimal,
    *,
    is_buy: bool,
    offset_bps: int,
) -> Decimal:
    """Price a marketable limit order relative to a reference price.

    Prices *through* the reference by ``offset_bps`` so the order is marketable,
    while still capping the worst fill. This is how the engine converts a
    strategy's market-order intent into a limit order when configured to.

    Args:
        reference_price: Current price to work from, typically the last close.
        is_buy: Whether the order buys, which decides the offset's direction.
        offset_bps: How far through the reference to price, in basis points.

    Returns:
        The limit price.
    """
    offset = reference_price * Decimal(offset_bps) / Decimal('10000')
    price = reference_price + offset if is_buy else reference_price - offset
    return max(price, PRICE_EXPONENT)


def resolve_order_type(configured: str) -> OrderType:
    """Map the ``execution.default_order_type`` config value to an enum member.

    Args:
        configured: The configured value, ``'MARKET'`` or ``'LIMIT'``.

    Returns:
        The matching order type, defaulting to market.
    """
    return OrderType.LIMIT if configured.upper() == 'LIMIT' else OrderType.MARKET
