"""Position and P&L accounting."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from wbtrader.core.enums import Side
from wbtrader.core.models import Fill
from wbtrader.trading.portfolio import Portfolio


def fill(
    side: Side,
    quantity: str,
    price: str,
    *,
    symbol: str = 'TEST',
    commission: str = '0',
) -> Fill:
    """Build a fill with sensible defaults."""
    return Fill(
        client_order_id='oid',
        symbol=symbol,
        side=side,
        quantity=Decimal(quantity),
        price=Decimal(price),
        timestamp=datetime(2024, 1, 1, tzinfo=UTC),
        commission=Decimal(commission),
    )


class TestOpeningAndClosing:
    def test_buy_opens_a_long_and_debits_cash(self) -> None:
        portfolio = Portfolio(cash=Decimal('10000'))
        portfolio.apply_fill(fill(Side.BUY, '10', '100'))

        position = portfolio.position('TEST')
        assert position.quantity == Decimal('10')
        assert position.average_price == Decimal('100')
        assert portfolio.cash == Decimal('9000')

    def test_sell_closes_the_long_and_realises_profit(self) -> None:
        portfolio = Portfolio(cash=Decimal('10000'))
        portfolio.apply_fill(fill(Side.BUY, '10', '100'))
        portfolio.apply_fill(fill(Side.SELL, '10', '110'))

        position = portfolio.position('TEST')
        assert position.is_flat
        assert position.realised_pnl == Decimal('100')
        assert portfolio.cash == Decimal('10100')

    def test_equity_is_unchanged_by_opening_a_position(self) -> None:
        portfolio = Portfolio(cash=Decimal('10000'))
        portfolio.apply_fill(fill(Side.BUY, '10', '100'))
        # Cash fell by 1000, holdings are worth 1000 at the fill price.
        assert portfolio.equity == Decimal('10000')

    def test_commission_reduces_cash_and_is_accumulated(self) -> None:
        portfolio = Portfolio(cash=Decimal('10000'))
        portfolio.apply_fill(fill(Side.BUY, '10', '100', commission='5'))
        assert portfolio.cash == Decimal('8995')
        assert portfolio.total_commission == Decimal('5')


class TestAveragePrice:
    def test_adding_blends_the_cost_basis(self) -> None:
        portfolio = Portfolio(cash=Decimal('10000'))
        portfolio.apply_fill(fill(Side.BUY, '10', '100'))
        portfolio.apply_fill(fill(Side.BUY, '10', '120'))

        position = portfolio.position('TEST')
        assert position.quantity == Decimal('20')
        assert position.average_price == Decimal('110')

    def test_partial_close_leaves_the_average_unchanged(self) -> None:
        portfolio = Portfolio(cash=Decimal('10000'))
        portfolio.apply_fill(fill(Side.BUY, '10', '100'))
        portfolio.apply_fill(fill(Side.SELL, '4', '120'))

        position = portfolio.position('TEST')
        assert position.quantity == Decimal('6')
        assert position.average_price == Decimal('100')
        assert position.realised_pnl == Decimal('80')

    def test_flipping_through_zero_rebases_on_the_fill_price(self) -> None:
        # Profit on the long leg must not be blended into the short leg's basis.
        portfolio = Portfolio(cash=Decimal('10000'))
        portfolio.apply_fill(fill(Side.BUY, '10', '100'))
        portfolio.apply_fill(fill(Side.SELL, '15', '120'))

        position = portfolio.position('TEST')
        assert position.quantity == Decimal('-5')
        assert position.average_price == Decimal('120')
        assert position.realised_pnl == Decimal('200')


class TestShorts:
    def test_short_profits_when_price_falls(self) -> None:
        portfolio = Portfolio(cash=Decimal('10000'))
        portfolio.apply_fill(fill(Side.SELL, '10', '100'))
        portfolio.apply_fill(fill(Side.BUY, '10', '90'))

        position = portfolio.position('TEST')
        assert position.is_flat
        assert position.realised_pnl == Decimal('100')
        assert portfolio.cash == Decimal('10100')

    def test_unrealised_pnl_is_signed_correctly_for_a_short(self) -> None:
        portfolio = Portfolio(cash=Decimal('10000'))
        portfolio.apply_fill(fill(Side.SELL, '10', '100'))
        portfolio.mark('TEST', Decimal('90'))
        assert portfolio.position('TEST').unrealised_pnl == Decimal('100')


class TestAggregates:
    def test_gross_exposure_sums_absolute_values(self) -> None:
        portfolio = Portfolio(cash=Decimal('100000'))
        portfolio.apply_fill(fill(Side.BUY, '10', '100', symbol='AAA'))
        portfolio.apply_fill(fill(Side.SELL, '5', '200', symbol='BBB'))
        portfolio.mark('AAA', Decimal('100'))
        portfolio.mark('BBB', Decimal('200'))
        assert portfolio.gross_exposure == Decimal('2000')

    def test_closed_trades_are_recorded_with_their_outcome(self) -> None:
        portfolio = Portfolio(cash=Decimal('10000'))
        portfolio.apply_fill(fill(Side.BUY, '10', '100'))
        portfolio.apply_fill(fill(Side.SELL, '10', '110'))
        portfolio.apply_fill(fill(Side.BUY, '10', '100'))
        portfolio.apply_fill(fill(Side.SELL, '10', '90'))

        assert len(portfolio.closed_trades) == 2
        assert portfolio.win_count == 1
        assert portfolio.loss_count == 1

    def test_partial_fills_accumulate_identically_to_one_large_fill(self) -> None:
        incremental = Portfolio(cash=Decimal('10000'))
        for _ in range(4):
            incremental.apply_fill(fill(Side.BUY, '5', '100'))

        single = Portfolio(cash=Decimal('10000'))
        single.apply_fill(fill(Side.BUY, '20', '100'))

        assert incremental.position('TEST').quantity == single.position('TEST').quantity
        assert incremental.position('TEST').average_price == single.position('TEST').average_price
        assert incremental.cash == single.cash

    def test_total_pnl_tracks_equity_against_the_starting_balance(self) -> None:
        portfolio = Portfolio(cash=Decimal('10000'))
        portfolio.apply_fill(fill(Side.BUY, '10', '100'))
        portfolio.mark('TEST', Decimal('115'))
        assert portfolio.total_pnl == Decimal('150')


def timed_fill(
    side: Side,
    quantity: str,
    price: str,
    day: int,
    *,
    commission: str = '0',
    reason: str = '',
) -> Fill:
    """Build a fill on a given day of January 2024."""
    return Fill(
        client_order_id='oid',
        symbol='TEST',
        side=side,
        quantity=Decimal(quantity),
        price=Decimal(price),
        timestamp=datetime(2024, 1, day, tzinfo=UTC),
        commission=Decimal(commission),
        reason=reason,
    )


class TestTradeAttribution:
    def test_closed_trade_records_times_commission_and_reasons(self) -> None:
        portfolio = Portfolio(cash=Decimal('10000'))
        portfolio.apply_fill(timed_fill(Side.BUY, '10', '100', 1, commission='1', reason='entry'))
        portfolio.apply_fill(timed_fill(Side.SELL, '10', '110', 3, commission='2', reason='exit'))

        trade = portfolio.closed_trades[0]
        assert trade.opened_at == datetime(2024, 1, 1, tzinfo=UTC)
        assert trade.closed_at == datetime(2024, 1, 3, tzinfo=UTC)
        assert trade.side is Side.BUY
        assert trade.profit == Decimal('100')
        assert trade.entry_commission == Decimal('1')
        assert trade.exit_commission == Decimal('2')
        assert trade.net_profit == Decimal('97')
        assert (trade.entry_reason, trade.exit_reason) == ('entry', 'exit')

    def test_partial_close_splits_entry_commission_pro_rata(self) -> None:
        portfolio = Portfolio(cash=Decimal('10000'))
        portfolio.apply_fill(timed_fill(Side.BUY, '10', '100', 1, commission='4'))
        portfolio.apply_fill(timed_fill(Side.SELL, '4', '100', 2))

        assert portfolio.closed_trades[0].entry_commission == Decimal('1.6')
        assert portfolio.position('TEST').open_commission == Decimal('2.4')

    def test_commission_is_conserved_across_a_flip(self) -> None:
        portfolio = Portfolio(cash=Decimal('10000'))
        portfolio.apply_fill(timed_fill(Side.BUY, '10', '100', 1, commission='1'))
        portfolio.apply_fill(timed_fill(Side.SELL, '15', '100', 2, commission='3'))

        closed = portfolio.closed_trades[0]
        leg = portfolio.position('TEST')
        assert closed.exit_commission == Decimal('2')
        assert leg.open_commission == Decimal('1')
        paid = closed.commission + leg.open_commission
        assert paid == portfolio.total_commission

    def test_excursions_track_the_best_and_worst_marks(self) -> None:
        portfolio = Portfolio(cash=Decimal('10000'))
        portfolio.apply_fill(timed_fill(Side.BUY, '10', '100', 1))
        portfolio.mark('TEST', Decimal('120'))
        portfolio.mark('TEST', Decimal('95'))
        portfolio.apply_fill(timed_fill(Side.SELL, '10', '105', 4))

        trade = portfolio.closed_trades[0]
        assert trade.max_favourable_pct == pytest.approx(20.0)
        assert trade.max_adverse_pct == pytest.approx(5.0)
