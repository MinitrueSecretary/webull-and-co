"""Simulated execution."""

from __future__ import annotations

from decimal import Decimal

import pytest

from conftest import make_bar
from wbtrader.broker.paper_broker import PaperBroker
from wbtrader.core.config import PaperConfig
from wbtrader.core.enums import OrderStatus, OrderType, Side
from wbtrader.core.models import OrderRequest


def order(
    side: Side = Side.BUY,
    quantity: str = '10',
    order_type: OrderType = OrderType.MARKET,
    limit_price: str | None = None,
    stop_price: str | None = None,
) -> OrderRequest:
    """Build an order request with sensible defaults."""
    return OrderRequest(
        client_order_id='oid-1',
        symbol='TEST',
        side=side,
        quantity=Decimal(quantity),
        order_type=order_type,
        limit_price=Decimal(limit_price) if limit_price else None,
        stop_price=Decimal(stop_price) if stop_price else None,
    )


class TestFillTiming:
    def test_an_order_does_not_fill_before_a_bar_arrives(self, paper_config: PaperConfig) -> None:
        broker = PaperBroker(paper_config)
        broker.submit(order())
        assert broker.poll_fills() == []
        assert len(broker.open_orders()) == 1

    def test_market_order_fills_at_the_next_bar_open(self, paper_config: PaperConfig) -> None:
        # Filling at the triggering bar's close would be look-ahead bias.
        broker = PaperBroker(paper_config)
        broker.submit(order())
        broker.on_bar(make_bar(110, open_=105))

        fills = broker.poll_fills()
        assert len(fills) == 1
        assert fills[0].price == Decimal('105')

    def test_fills_are_returned_only_once(self, paper_config: PaperConfig) -> None:
        broker = PaperBroker(paper_config)
        broker.submit(order())
        broker.on_bar(make_bar(100))

        assert len(broker.poll_fills()) == 1
        assert broker.poll_fills() == []

    def test_an_order_for_another_symbol_is_untouched(self, paper_config: PaperConfig) -> None:
        broker = PaperBroker(paper_config)
        broker.submit(order())
        broker.on_bar(make_bar(100, symbol='OTHER'))
        assert broker.poll_fills() == []
        assert len(broker.open_orders()) == 1


class TestLimitOrders:
    def test_buy_limit_fills_when_the_low_touches_it(self, paper_config: PaperConfig) -> None:
        broker = PaperBroker(paper_config)
        broker.submit(order(order_type=OrderType.LIMIT, limit_price='100'))
        broker.on_bar(make_bar(105, open_=104, high=106, low=99))

        fills = broker.poll_fills()
        assert len(fills) == 1
        assert fills[0].price == Decimal('100')

    def test_buy_limit_does_not_fill_above_the_limit(self, paper_config: PaperConfig) -> None:
        broker = PaperBroker(paper_config)
        broker.submit(order(order_type=OrderType.LIMIT, limit_price='100'))
        broker.on_bar(make_bar(105, open_=104, high=106, low=103))
        assert broker.poll_fills() == []

    def test_a_gap_through_the_limit_fills_at_the_better_open(
        self, paper_config: PaperConfig
    ) -> None:
        broker = PaperBroker(paper_config)
        broker.submit(order(order_type=OrderType.LIMIT, limit_price='100'))
        broker.on_bar(make_bar(96, open_=95, high=97, low=94))

        fills = broker.poll_fills()
        assert fills[0].price == Decimal('95')

    def test_sell_limit_fills_when_the_high_touches_it(self, paper_config: PaperConfig) -> None:
        broker = PaperBroker(paper_config)
        broker.submit(order(side=Side.SELL, order_type=OrderType.LIMIT, limit_price='110'))
        broker.on_bar(make_bar(108, open_=105, high=112, low=104))

        fills = broker.poll_fills()
        assert fills[0].price == Decimal('110')


class TestSlippageAndCommission:
    def test_slippage_moves_a_buy_against_the_trader(self) -> None:
        broker = PaperBroker(PaperConfig(slippage_bps=Decimal('100')))  # 1%
        broker.submit(order())
        broker.on_bar(make_bar(100, open_=100))
        assert broker.poll_fills()[0].price == Decimal('101')

    def test_slippage_moves_a_sell_against_the_trader(self) -> None:
        broker = PaperBroker(PaperConfig(slippage_bps=Decimal('100')))
        broker.submit(order(side=Side.SELL))
        broker.on_bar(make_bar(100, open_=100))
        assert broker.poll_fills()[0].price == Decimal('99')

    def test_commission_applies_the_configured_minimum(self) -> None:
        broker = PaperBroker(
            PaperConfig(commission_per_share=Decimal('0.001'), commission_minimum=Decimal('1'))
        )
        broker.submit(order(quantity='10'))
        broker.on_bar(make_bar(100))
        # 10 * 0.001 = 0.01, floored at the 1.00 minimum.
        assert broker.poll_fills()[0].commission == Decimal('1')

    def test_percentage_commission_is_charged_on_trade_value(self) -> None:
        broker = PaperBroker(PaperConfig(slippage_bps=Decimal('0'), commission_pct=Decimal('0.10')))
        broker.submit(order(quantity='10'))
        broker.on_bar(make_bar(100))
        # 10 shares * 100 = 1000 traded, 0.10% = 1.00.
        assert broker.poll_fills()[0].commission == Decimal('1')


class TestBookkeeping:
    def test_the_portfolio_reflects_a_completed_round_trip(self, paper_config: PaperConfig) -> None:
        broker = PaperBroker(paper_config)
        broker.submit(order())
        broker.on_bar(make_bar(100, open_=100, index=0))

        broker.submit(
            OrderRequest(
                client_order_id='oid-2',
                symbol='TEST',
                side=Side.SELL,
                quantity=Decimal('10'),
            )
        )
        broker.on_bar(make_bar(110, open_=110, index=1))

        assert broker.portfolio.position('TEST').is_flat
        assert broker.portfolio.position('TEST').realised_pnl == Decimal('100')

    def test_cancel_removes_a_resting_order(self, paper_config: PaperConfig) -> None:
        broker = PaperBroker(paper_config)
        submitted = broker.submit(order())

        assert broker.cancel(submitted.client_order_id) is True
        assert broker.open_orders() == []

        broker.on_bar(make_bar(100))
        assert broker.poll_fills() == []

    def test_cancelling_an_unknown_order_reports_failure(self, paper_config: PaperConfig) -> None:
        broker = PaperBroker(paper_config)
        assert broker.cancel('nope') is False

    def test_a_filled_order_reaches_terminal_state(self, paper_config: PaperConfig) -> None:
        broker = PaperBroker(paper_config)
        broker.submit(order())
        broker.on_bar(make_bar(100))

        history = {o.client_order_id: o for o in broker.order_history()}
        assert history['oid-1'].status is OrderStatus.FILLED
        assert history['oid-1'].filled_quantity == Decimal('10')

    def test_is_live_is_false(self, paper_config: PaperConfig) -> None:
        assert PaperBroker(paper_config).is_live is False


class TestValidation:
    def test_a_limit_order_without_a_price_is_rejected_at_construction(self) -> None:
        with pytest.raises(ValueError, match='requires a limit_price'):
            order(order_type=OrderType.LIMIT)

    def test_a_non_positive_quantity_is_rejected(self) -> None:
        with pytest.raises(ValueError, match='must be positive'):
            order(quantity='0')
