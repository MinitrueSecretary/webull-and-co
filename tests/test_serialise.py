"""Order serialisation for the Webull v3 order API."""

from __future__ import annotations

from decimal import Decimal

import pytest

from wbtrader.broker.serialise import (
    format_price,
    format_quantity,
    limit_price_for,
    new_client_order_id,
    resolve_order_type,
    to_payload,
)
from wbtrader.core.enums import OrderType, Side, TimeInForce
from wbtrader.core.models import OrderRequest


def request(**overrides: object) -> OrderRequest:
    """Build an order request with sensible defaults."""
    base: dict[str, object] = {
        'client_order_id': 'abc123',
        'symbol': 'AAPL',
        'side': Side.BUY,
        'quantity': Decimal('10'),
    }
    base.update(overrides)
    return OrderRequest(**base)  # type: ignore[arg-type]


class TestClientOrderId:
    def test_is_a_32_character_hex_string(self) -> None:
        generated = new_client_order_id()
        assert len(generated) == 32
        assert all(c in '0123456789abcdef' for c in generated)

    def test_is_unique_across_calls(self) -> None:
        assert len({new_client_order_id() for _ in range(1000)}) == 1000


class TestFormatting:
    @pytest.mark.parametrize(
        ('raw', 'expected'),
        [('188.5', '188.5'), ('188.50', '188.5'), ('188', '188'), ('0.123456', '0.1235')],
    )
    def test_prices_are_plain_decimals_without_exponents(self, raw: str, expected: str) -> None:
        assert format_price(Decimal(raw)) == expected

    def test_a_tiny_price_does_not_become_scientific_notation(self) -> None:
        # `normalize()` alone would render 0.0001 as 1E-4, which the API rejects.
        assert format_price(Decimal('0.0001')) == '0.0001'

    @pytest.mark.parametrize(
        ('raw', 'expected'), [('10', '10'), ('10.0', '10'), ('0.5', '0.5'), ('100', '100')]
    )
    def test_whole_quantities_render_without_a_decimal_point(self, raw: str, expected: str) -> None:
        assert format_quantity(Decimal(raw)) == expected

    def test_a_large_quantity_does_not_become_scientific_notation(self) -> None:
        assert format_quantity(Decimal('1000000')) == '1000000'


class TestPayload:
    def test_contains_every_mandatory_field(self) -> None:
        payload = to_payload(request())
        for field in (
            'combo_type',
            'client_order_id',
            'symbol',
            'instrument_type',
            'market',
            'order_type',
            'quantity',
            'support_trading_session',
            'side',
            'time_in_force',
            'entrust_type',
        ):
            assert field in payload

    def test_every_value_is_a_string(self) -> None:
        # The API rejects numeric JSON types for prices and quantities.
        payload = to_payload(request(order_type=OrderType.LIMIT, limit_price=Decimal('188.5')))
        assert all(isinstance(value, str) for value in payload.values())

    def test_a_market_order_carries_no_limit_price(self) -> None:
        assert 'limit_price' not in to_payload(request())

    def test_a_limit_order_carries_its_price(self) -> None:
        payload = to_payload(request(order_type=OrderType.LIMIT, limit_price=Decimal('188.5')))
        assert payload['limit_price'] == '188.5'
        assert payload['order_type'] == 'LIMIT'

    def test_extended_hours_widens_the_trading_session(self) -> None:
        assert to_payload(request())['support_trading_session'] == 'CORE'
        assert to_payload(request(), extended_hours=True)['support_trading_session'] == 'ALL'

    def test_time_in_force_is_carried_through(self) -> None:
        payload = to_payload(request(time_in_force=TimeInForce.GTC))
        assert payload['time_in_force'] == 'GTC'

    def test_a_stop_order_carries_its_stop_price(self) -> None:
        payload = to_payload(request(order_type=OrderType.STOP_LOSS, stop_price=Decimal('180')))
        assert payload['stop_price'] == '180'


class TestLimitPricing:
    def test_a_buy_prices_above_the_reference(self) -> None:
        assert limit_price_for(Decimal('100'), is_buy=True, offset_bps=100) == Decimal('101')

    def test_a_sell_prices_below_the_reference(self) -> None:
        assert limit_price_for(Decimal('100'), is_buy=False, offset_bps=100) == Decimal('99')

    def test_a_zero_offset_prices_at_the_reference(self) -> None:
        assert limit_price_for(Decimal('100'), is_buy=True, offset_bps=0) == Decimal('100')

    def test_the_price_never_goes_non_positive(self) -> None:
        result = limit_price_for(Decimal('1'), is_buy=False, offset_bps=100000)
        assert result > Decimal('0')


class TestResolveOrderType:
    @pytest.mark.parametrize(
        ('configured', 'expected'),
        [
            ('LIMIT', OrderType.LIMIT),
            ('limit', OrderType.LIMIT),
            ('MARKET', OrderType.MARKET),
            ('anything else', OrderType.MARKET),
        ],
    )
    def test_maps_config_strings(self, configured: str, expected: OrderType) -> None:
        assert resolve_order_type(configured) is expected
