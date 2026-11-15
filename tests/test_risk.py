"""Pre-trade limits and the kill switch."""

from __future__ import annotations

from decimal import Decimal

from wbtrader.core.config import RiskConfig
from wbtrader.core.enums import Side
from wbtrader.core.models import OrderRequest
from wbtrader.trading.portfolio import Portfolio
from wbtrader.trading.risk import RiskManager


def order(
    side: Side = Side.BUY,
    quantity: str = '10',
    symbol: str = 'TEST',
) -> OrderRequest:
    """Build a market order request."""
    return OrderRequest(
        client_order_id='oid',
        symbol=symbol,
        side=side,
        quantity=Decimal(quantity),
    )


def manager(config: RiskConfig, portfolio: Portfolio | None = None) -> RiskManager:
    """Build a risk manager over a funded portfolio."""
    return RiskManager(config, portfolio or Portfolio(cash=Decimal('100000')))


class TestOrderNotional:
    def test_allows_an_order_within_the_cap(self) -> None:
        risk = manager(RiskConfig(max_order_notional=Decimal('5000')))
        assert risk.check(order(quantity='10'), Decimal('100')).approved

    def test_blocks_an_order_over_the_cap(self) -> None:
        risk = manager(RiskConfig(max_order_notional=Decimal('500')))
        decision = risk.check(order(quantity='10'), Decimal('100'))
        assert not decision.approved
        assert decision.limit_name == 'max_order_notional'

    def test_a_null_limit_disables_the_check(self) -> None:
        risk = manager(
            RiskConfig(
                max_order_notional=None,
                max_position_notional=None,
                max_gross_exposure=None,
            )
        )
        assert risk.check(order(quantity='100000'), Decimal('1000')).approved


class TestPositionAndExposure:
    def test_blocks_growing_a_position_past_its_cap(self) -> None:
        portfolio = Portfolio(cash=Decimal('100000'))
        portfolio.position('TEST').quantity = Decimal('50')
        portfolio.mark('TEST', Decimal('100'))

        risk = manager(
            RiskConfig(max_order_notional=None, max_position_notional=Decimal('6000')),
            portfolio,
        )
        decision = risk.check(order(quantity='20'), Decimal('100'))
        assert not decision.approved
        assert decision.limit_name == 'max_position_notional'

    def test_always_allows_reducing_an_over_limit_position(self) -> None:
        # Otherwise a position that breached its cap could never be unwound.
        portfolio = Portfolio(cash=Decimal('100000'))
        portfolio.position('TEST').quantity = Decimal('500')
        portfolio.mark('TEST', Decimal('100'))

        risk = manager(
            RiskConfig(max_order_notional=None, max_position_notional=Decimal('1000')),
            portfolio,
        )
        assert risk.check(order(side=Side.SELL, quantity='500'), Decimal('100')).approved

    def test_always_allows_closing_an_over_limit_position(self) -> None:
        # The gross-exposure cap must not trap a position either.
        portfolio = Portfolio(cash=Decimal('100000'))
        portfolio.position('TEST').quantity = Decimal('500')
        portfolio.mark('TEST', Decimal('100'))

        risk = manager(
            RiskConfig(
                max_order_notional=None,
                max_position_notional=Decimal('1000'),
                max_gross_exposure=Decimal('1000'),
            ),
            portfolio,
        )
        assert risk.check(order(side=Side.SELL, quantity='500'), Decimal('100')).approved

    def test_allows_a_partial_reduction_of_an_over_limit_position(self) -> None:
        portfolio = Portfolio(cash=Decimal('100000'))
        portfolio.position('TEST').quantity = Decimal('500')
        portfolio.mark('TEST', Decimal('100'))

        risk = manager(
            RiskConfig(max_order_notional=None, max_position_notional=Decimal('1000')),
            portfolio,
        )
        assert risk.check(order(side=Side.SELL, quantity='100'), Decimal('100')).approved

    def test_blocks_a_sell_that_opens_an_over_limit_short(self) -> None:
        # Selling is not automatically safe: from flat it grows exposure.
        risk = manager(RiskConfig(max_order_notional=None, max_position_notional=Decimal('1000')))
        decision = risk.check(order(side=Side.SELL, quantity='50'), Decimal('100'))
        assert not decision.approved
        assert decision.limit_name == 'max_position_notional'

    def test_blocks_an_order_that_breaches_gross_exposure(self) -> None:
        portfolio = Portfolio(cash=Decimal('100000'))
        portfolio.position('AAA').quantity = Decimal('100')
        portfolio.mark('AAA', Decimal('100'))

        risk = manager(
            RiskConfig(
                max_order_notional=None,
                max_position_notional=None,
                max_gross_exposure=Decimal('12000'),
            ),
            portfolio,
        )
        decision = risk.check(order(quantity='50', symbol='BBB'), Decimal('100'))
        assert not decision.approved
        assert decision.limit_name == 'max_gross_exposure'


class TestAllowList:
    def test_blocks_a_symbol_outside_the_list(self) -> None:
        risk = manager(RiskConfig(allowed_symbols=['AAPL']))
        decision = risk.check(order(symbol='TSLA'), Decimal('10'))
        assert not decision.approved
        assert decision.limit_name == 'allowed_symbols'

    def test_an_empty_list_permits_everything(self) -> None:
        risk = manager(RiskConfig(allowed_symbols=[]))
        assert risk.check(order(symbol='TSLA'), Decimal('10')).approved

    def test_matching_is_case_insensitive(self) -> None:
        risk = manager(RiskConfig(allowed_symbols=['aapl']))
        assert risk.check(order(symbol='AAPL'), Decimal('10')).approved


class TestCounters:
    def test_blocks_once_the_daily_order_budget_is_spent(self) -> None:
        risk = manager(RiskConfig(max_orders_per_day=2))
        for _ in range(2):
            assert risk.check(order(), Decimal('10')).approved
            risk.record_submission()

        decision = risk.check(order(), Decimal('10'))
        assert not decision.approved
        assert decision.limit_name == 'max_orders_per_day'

    def test_blocks_when_too_many_orders_are_working(self) -> None:
        risk = manager(RiskConfig(max_open_orders=2))
        risk.set_open_order_count(2)
        decision = risk.check(order(), Decimal('10'))
        assert not decision.approved
        assert decision.limit_name == 'max_open_orders'


class TestKillSwitch:
    def test_trips_when_the_daily_loss_limit_is_breached(self) -> None:
        portfolio = Portfolio(cash=Decimal('100000'))
        risk = manager(
            RiskConfig(
                max_order_notional=None,
                max_position_notional=None,
                max_gross_exposure=None,
                max_daily_loss=Decimal('1000'),
            ),
            portfolio,
        )

        portfolio.cash = Decimal('98500')
        decision = risk.check(order(), Decimal('10'))

        assert not decision.approved
        assert decision.limit_name == 'max_daily_loss'
        assert risk.is_halted

    def test_stays_tripped_once_it_fires(self) -> None:
        portfolio = Portfolio(cash=Decimal('100000'))
        risk = manager(RiskConfig(max_daily_loss=Decimal('1000')), portfolio)

        portfolio.cash = Decimal('98500')
        risk.check(order(), Decimal('10'))
        portfolio.cash = Decimal('100000')  # recovery

        decision = risk.check(order(), Decimal('10'))
        assert not decision.approved
        assert decision.limit_name == 'kill_switch'

    def test_can_trip_on_a_mark_without_an_order(self) -> None:
        portfolio = Portfolio(cash=Decimal('100000'))
        risk = manager(RiskConfig(max_daily_loss=Decimal('500')), portfolio)

        assert risk.check_daily_loss() is True
        portfolio.cash = Decimal('99000')
        assert risk.check_daily_loss() is False
        assert risk.is_halted

    def test_daily_pnl_tracks_equity_change(self) -> None:
        portfolio = Portfolio(cash=Decimal('100000'))
        risk = manager(RiskConfig(), portfolio)
        portfolio.cash = Decimal('100250')
        assert risk.daily_pnl == Decimal('250')
