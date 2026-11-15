"""Parsing of raw Webull JSON.

The response schemas are not fully published, so these tests pin the behaviour
that matters regardless of exact field names: alias tolerance, timestamp format
tolerance, and graceful degradation on unexpected input.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from wbtrader.api import adapters
from wbtrader.core.enums import Category, OrderStatus, Timespan
from wbtrader.core.errors import ParseError, WebullAPIError


class FakeResponse:
    """Stands in for a ``requests.Response`` without any HTTP machinery."""

    def __init__(self, status_code: int, payload: object, text: str = '') -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text or str(payload)

    def json(self) -> object:
        if isinstance(self._payload, ValueError):
            raise self._payload
        return self._payload


class TestUnwrap:
    def test_returns_the_body_on_success(self) -> None:
        assert adapters.unwrap(FakeResponse(200, {'a': 1}), context='x') == {'a': 1}

    def test_raises_on_a_non_200_status(self) -> None:
        with pytest.raises(WebullAPIError) as exc:
            adapters.unwrap(FakeResponse(400, {'msg': 'bad symbol'}), context='get_bars')
        assert exc.value.status_code == 400

    def test_raises_on_an_error_envelope_returned_with_status_200(self) -> None:
        # A 200 with an error code is the failure mode that silently corrupts
        # data if it is not caught here.
        payload = {'code': 'INVALID_PARAM', 'msg': 'bad request', 'data': None}
        with pytest.raises(WebullAPIError, match='bad request'):
            adapters.unwrap(FakeResponse(200, payload), context='x')

    def test_unwraps_a_data_envelope(self) -> None:
        payload = {'code': '0', 'msg': 'ok', 'data': [{'symbol': 'AAPL'}]}
        assert adapters.unwrap(FakeResponse(200, payload), context='x') == [{'symbol': 'AAPL'}]

    def test_leaves_a_bare_record_with_a_data_key_alone(self) -> None:
        payload = {'symbol': 'AAPL', 'data': [1, 2]}
        assert adapters.unwrap(FakeResponse(200, payload), context='x') == payload

    def test_raises_when_the_body_is_not_json(self) -> None:
        with pytest.raises(WebullAPIError, match='not JSON'):
            adapters.unwrap(FakeResponse(200, ValueError('nope')), context='x')


class TestToDatetime:
    def test_parses_epoch_seconds(self) -> None:
        assert adapters.to_datetime(1704067200) == datetime(2024, 1, 1, tzinfo=UTC)

    def test_parses_epoch_milliseconds(self) -> None:
        assert adapters.to_datetime(1704067200000) == datetime(2024, 1, 1, tzinfo=UTC)

    def test_parses_an_iso_string_with_a_zulu_suffix(self) -> None:
        assert adapters.to_datetime('2024-01-01T00:00:00Z') == datetime(2024, 1, 1, tzinfo=UTC)

    def test_converts_an_offset_to_utc(self) -> None:
        assert adapters.to_datetime('2024-01-01T08:00:00+08:00') == datetime(2024, 1, 1, tzinfo=UTC)

    def test_assumes_utc_for_a_naive_string(self) -> None:
        assert adapters.to_datetime('2024-01-01T00:00:00') == datetime(2024, 1, 1, tzinfo=UTC)

    def test_treats_a_digit_string_as_an_epoch(self) -> None:
        assert adapters.to_datetime('1704067200') == datetime(2024, 1, 1, tzinfo=UTC)

    def test_returns_the_default_on_junk(self) -> None:
        assert adapters.to_datetime('not a date') is None


class TestToDecimal:
    @pytest.mark.parametrize(
        ('raw', 'expected'),
        [('188.55', Decimal('188.55')), (42, Decimal('42')), ('  7 ', Decimal('7'))],
    )
    def test_parses_usable_values(self, raw: object, expected: Decimal) -> None:
        assert adapters.to_decimal(raw) == expected

    @pytest.mark.parametrize('raw', ['', None, 'abc', True, [1]])
    def test_returns_the_default_for_unusable_values(self, raw: object) -> None:
        assert adapters.to_decimal(raw, Decimal('-1')) == Decimal('-1')

    def test_preserves_precision_from_a_string(self) -> None:
        # The reason money is Decimal: 0.1 + 0.2 must be exactly 0.3.
        total = adapters.to_decimal('0.1') + adapters.to_decimal('0.2')  # type: ignore[operator]
        assert total == Decimal('0.3')


class TestParseBars:
    def test_parses_a_bare_list_of_bars(self) -> None:
        payload = [
            {
                'tradeTime': '2024-01-01T00:00:00Z',
                'open': '10',
                'high': '12',
                'low': '9',
                'close': '11',
                'volume': '1000',
            },
        ]
        bars = adapters.parse_bars(payload, symbol='AAPL', timespan=Timespan.D)

        assert len(bars) == 1
        assert bars[0].symbol == 'AAPL'
        assert bars[0].close == Decimal('11')
        assert bars[0].volume == Decimal('1000')

    def test_parses_a_nested_per_symbol_record(self) -> None:
        payload = [
            {
                'symbol': 'AAPL',
                'data': [
                    {
                        'timestamp': 1704067200,
                        'open': '1',
                        'high': '2',
                        'low': '0.5',
                        'close': '1.5',
                        'volume': '10',
                    },
                ],
            }
        ]
        bars = adapters.parse_bars(payload, symbol='AAPL', timespan=Timespan.M5)
        assert len(bars) == 1
        assert bars[0].symbol == 'AAPL'

    def test_accepts_short_field_aliases(self) -> None:
        payload = [{'t': 0, 'time': 1704067200, 'o': '1', 'h': '2', 'l': '1', 'c': '2', 'v': '5'}]
        bars = adapters.parse_bars(payload, symbol='X', timespan=Timespan.D)
        assert bars[0].open == Decimal('1')
        assert bars[0].close == Decimal('2')

    def test_sorts_ascending_and_removes_duplicates(self) -> None:
        payload = [
            {'timestamp': 1704153600, 'close': '2'},
            {'timestamp': 1704067200, 'close': '1'},
            {'timestamp': 1704067200, 'close': '1'},
        ]
        bars = adapters.parse_bars(payload, symbol='X', timespan=Timespan.D)
        assert [bar.close for bar in bars] == [Decimal('1'), Decimal('2')]

    def test_skips_records_missing_a_timestamp_or_close(self) -> None:
        payload = [
            {'timestamp': 1704067200, 'close': '1'},
            {'close': '2'},
            {'timestamp': 1704153600},
        ]
        assert len(adapters.parse_bars(payload, symbol='X', timespan=Timespan.D)) == 1

    def test_defaults_missing_ohlc_to_the_close(self) -> None:
        bars = adapters.parse_bars(
            [{'timestamp': 1704067200, 'close': '5'}], symbol='X', timespan=Timespan.D
        )
        assert bars[0].open == bars[0].high == bars[0].low == Decimal('5')

    def test_returns_an_empty_list_for_an_empty_payload(self) -> None:
        assert adapters.parse_bars([], symbol='X', timespan=Timespan.D) == []


class TestParseQuote:
    def test_parses_a_flat_snapshot(self) -> None:
        payload = {'symbol': 'AAPL', 'price': '188.5', 'volume': '1000', 'preClose': '187'}
        quote = adapters.parse_quote(payload, symbol='AAPL')

        assert quote.last_price == Decimal('188.5')
        assert quote.previous_close == Decimal('187')

    def test_reads_top_of_book_from_depth_lists(self) -> None:
        payload = {
            'symbol': 'AAPL',
            'price': '100',
            'bidList': [{'price': '99.5', 'size': '200'}],
            'askList': [{'price': '100.5', 'size': '300'}],
        }
        quote = adapters.parse_quote(payload, symbol='AAPL')

        assert quote.bid_price == Decimal('99.5')
        assert quote.ask_size == Decimal('300')
        assert quote.mid_price == Decimal('100')

    def test_falls_back_to_the_midpoint_when_no_last_price_is_given(self) -> None:
        payload = {'symbol': 'AAPL', 'bidPrice': '99', 'askPrice': '101'}
        assert adapters.parse_quote(payload, symbol='AAPL').last_price == Decimal('100')

    def test_raises_when_no_price_is_available(self) -> None:
        with pytest.raises(ParseError, match='no usable price'):
            adapters.parse_quote({'symbol': 'AAPL'}, symbol='AAPL')


class TestParseOrder:
    def test_parses_a_filled_order(self) -> None:
        payload = {
            'client_order_id': 'abc123',
            'symbol': 'AAPL',
            'side': 'BUY',
            'quantity': '10',
            'filled_quantity': '10',
            'avg_filled_price': '188.5',
            'order_status': 'FILLED',
            'order_type': 'LIMIT',
        }
        order = adapters.parse_order(payload)

        assert order.status is OrderStatus.FILLED
        assert order.status.is_terminal
        assert order.average_fill_price == Decimal('188.5')
        assert order.remaining_quantity == Decimal('0')

    def test_reports_remaining_quantity_on_a_partial_fill(self) -> None:
        payload = {
            'clientOrderId': 'abc',
            'symbol': 'AAPL',
            'quantity': '10',
            'filledQuantity': '4',
            'orderStatus': 'PARTIAL_FILLED',
        }
        order = adapters.parse_order(payload)

        assert order.status is OrderStatus.PARTIALLY_FILLED
        assert order.is_open
        assert order.remaining_quantity == Decimal('6')

    def test_maps_an_unknown_status_without_raising(self) -> None:
        # A new broker-side status must not take down a running engine.
        order = adapters.parse_order({'symbol': 'X', 'order_status': 'SOMETHING_NEW'})
        assert order.status is OrderStatus.UNKNOWN

    @pytest.mark.parametrize(
        ('raw', 'expected'),
        [
            ('Filled', OrderStatus.FILLED),
            ('partial-filled', OrderStatus.PARTIALLY_FILLED),
            ('CANCELED', OrderStatus.CANCELLED),
            ('pending submit', OrderStatus.PENDING),
            ('', OrderStatus.UNKNOWN),
        ],
    )
    def test_status_matching_ignores_case_and_separators(
        self, raw: str, expected: OrderStatus
    ) -> None:
        assert adapters.parse_order_status(raw) is expected

    def test_skips_malformed_entries_in_a_list(self) -> None:
        assert len(adapters.parse_orders([{'symbol': 'A'}, 'junk', 42])) == 1


class TestParseAccount:
    def test_parses_accounts_from_a_nested_envelope(self) -> None:
        payload = {'accounts': [{'account_id': '123', 'account_type': 'MARGIN'}]}
        accounts = adapters.parse_accounts(payload)

        assert len(accounts) == 1
        assert accounts[0].account_id == '123'

    def test_skips_records_without_an_id(self) -> None:
        assert adapters.parse_accounts([{'account_type': 'CASH'}]) == []

    def test_parses_a_balance_with_camel_case_fields(self) -> None:
        payload = {'totalAsset': '10000.50', 'cashBalance': '5000', 'buyingPower': '10000'}
        balance = adapters.parse_balance(payload, account_id='123')

        assert balance.total_value == Decimal('10000.50')
        assert balance.buying_power == Decimal('10000')

    def test_defaults_a_missing_balance_to_zeros(self) -> None:
        balance = adapters.parse_balance(None, account_id='123')
        assert balance.account_id == '123'
        assert balance.total_value == Decimal('0')

    def test_signs_a_short_position_negative(self) -> None:
        payload = [{'symbol': 'AAPL', 'quantity': '10', 'positionSide': 'SHORT'}]
        positions = adapters.parse_positions(payload)

        assert positions[0].quantity == Decimal('-10')
        assert positions[0].is_short

    def test_omits_flat_positions(self) -> None:
        payload = [{'symbol': 'AAPL', 'quantity': '0'}]
        assert adapters.parse_positions(payload) == []


class TestParsePreview:
    def test_an_empty_body_counts_as_approval(self) -> None:
        assert adapters.parse_preview({}).ok

    def test_an_error_message_counts_as_rejection(self) -> None:
        result = adapters.parse_preview({'errorMsg': 'insufficient buying power'})
        assert not result.ok
        assert 'insufficient' in result.message

    def test_extracts_cost_estimates_when_present(self) -> None:
        result = adapters.parse_preview({'estimatedCost': '1885.50', 'commission': '0.99'})
        assert result.ok
        assert result.estimated_cost == Decimal('1885.50')
        assert result.estimated_commission == Decimal('0.99')


class TestParseInstrument:
    def test_parses_reference_data(self) -> None:
        payload = {'symbol': 'AAPL', 'instrument_id': '913256135', 'name': 'Apple Inc'}
        instrument = adapters.parse_instrument(payload, symbol='AAPL', category=Category.US_STOCK)

        assert instrument.instrument_id == '913256135'
        assert instrument.category is Category.US_STOCK

    def test_raises_when_nothing_is_returned(self) -> None:
        with pytest.raises(ParseError):
            adapters.parse_instrument(None, symbol='AAPL', category=Category.US_STOCK)
