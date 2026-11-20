"""Adjusted price views and data-quality checks."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from wbtrader.core.enums import Timespan
from wbtrader.core.models import Bar
from wbtrader.data.adjust import PriceView, adjustment_factors, apply_view
from wbtrader.data.records import CorporateEvent
from wbtrader.data.validate import soft_findings, split_hard_failures

BASE = datetime(2024, 1, 1, tzinfo=UTC)


def day(i: int) -> datetime:
    return BASE + timedelta(days=i)


def bar(i: int, close: str, *, volume: str = '1000', symbol: str = 'AAA') -> Bar:
    price = Decimal(close)
    return Bar(
        symbol=symbol,
        timestamp=day(i),
        open=price,
        high=price,
        low=price,
        close=price,
        volume=Decimal(volume),
        timespan=Timespan.D,
    )


def event(i: int, value: str) -> CorporateEvent:
    return CorporateEvent(day(i), Decimal(value))


# As traded: 100, 100, then a 2-for-1 split effective day 2 (52, 50), and a $1
# dividend going ex on day 3.
TRADED = [bar(0, '100'), bar(1, '100'), bar(2, '52'), bar(3, '50')]
SPLITS = [event(2, '2')]
DIVIDENDS = [event(3, '1')]


def closes(bars: list[Bar]) -> list[Decimal]:
    return [b.close for b in bars]


class TestViews:
    def test_as_traded_is_untouched(self) -> None:
        assert apply_view(TRADED, SPLITS, DIVIDENDS, PriceView.AS_TRADED) == TRADED

    def test_split_adjusted_removes_the_split_cliff(self) -> None:
        got = apply_view(TRADED, SPLITS, DIVIDENDS, PriceView.SPLIT_ADJUSTED)
        assert closes(got) == [Decimal('50'), Decimal('50'), Decimal('52'), Decimal('50')]
        # Volume scales the opposite way.
        assert [b.volume for b in got] == [
            Decimal(2000),
            Decimal(2000),
            Decimal(1000),
            Decimal(1000),
        ]

    def test_total_return_also_folds_in_the_dividend(self) -> None:
        got = apply_view(TRADED, SPLITS, DIVIDENDS, PriceView.TOTAL_RETURN)
        factor = Decimal(51) / Decimal(52)  # (prev close 52 - dividend 1) / 52
        assert got[2].close == Decimal('51')
        assert abs(got[0].close - Decimal('50') * factor) < Decimal('0.000001')
        assert got[3].close == Decimal('50')  # on and after the ex-date: unadjusted
        # The ex-date return reflects the dividend: 50 against 51 the day before.
        assert float(got[3].close / got[2].close - 1) == pytest.approx(-0.0196, abs=1e-3)

    def test_a_split_and_dividend_on_the_same_day_use_post_split_units(self) -> None:
        traded = [bar(0, '100'), bar(1, '50')]
        got = apply_view(traded, [event(1, '2')], [event(1, '0.5')], PriceView.TOTAL_RETURN)
        # Prior close 100 is 50 in post-split units; factor (50 - 0.5) / 50 = 0.99.
        assert got[0].close == Decimal('50') * Decimal('0.99')
        assert got[1].close == Decimal('50')

    def test_reverse_split(self) -> None:
        traded = [bar(0, '2'), bar(1, '20')]  # 1-for-10
        got = apply_view(traded, [event(1, '0.1')], [], PriceView.SPLIT_ADJUSTED)
        assert closes(got) == [Decimal('20'), Decimal('20')]

    def test_dividend_with_no_earlier_bar_is_ignored(self) -> None:
        got = apply_view([bar(5, '10')], [], [event(5, '1')], PriceView.TOTAL_RETURN)
        assert got[0].close == Decimal('10')

    def test_absurd_dividend_is_ignored_rather_than_zeroing_history(self) -> None:
        got = apply_view([bar(0, '10'), bar(1, '10')], [], [event(1, '15')], PriceView.TOTAL_RETURN)
        assert got[0].close == Decimal('10')

    def test_no_events_returns_equal_bars(self) -> None:
        assert apply_view(TRADED, [], [], PriceView.TOTAL_RETURN) == TRADED

    def test_empty_input(self) -> None:
        assert apply_view([], SPLITS, DIVIDENDS, PriceView.TOTAL_RETURN) == []
        assert adjustment_factors([], SPLITS, DIVIDENDS) == []

    def test_does_not_mutate_the_input(self) -> None:
        before = list(TRADED)
        apply_view(TRADED, SPLITS, DIVIDENDS, PriceView.TOTAL_RETURN)
        assert before == TRADED


class TestHardFailures:
    def test_good_bar_passes(self) -> None:
        good, issues = split_hard_failures([bar(0, '10')])
        assert len(good) == 1 and issues == []

    def test_non_positive_price_is_dropped(self) -> None:
        good, issues = split_hard_failures([bar(0, '0')])
        assert good == [] and issues[0].kind == 'non_positive'

    def test_inconsistent_ohlc_is_dropped(self) -> None:
        broken = Bar(
            'AAA', day(0), Decimal(10), Decimal(9), Decimal(11), Decimal(10), Decimal(1), Timespan.D
        )
        good, issues = split_hard_failures([broken])
        assert good == [] and issues[0].kind == 'ohlc'

    def test_negative_volume_is_dropped(self) -> None:
        good, issues = split_hard_failures([bar(0, '10', volume='-5')])
        assert good == [] and issues[0].kind == 'ohlc'


class TestSoftFindings:
    def test_unexplained_jump_is_reported(self) -> None:
        found = soft_findings([bar(0, '100'), bar(1, '30')], [])
        assert [f.kind for f in found] == ['jump']

    def test_a_known_split_explains_the_jump(self) -> None:
        assert soft_findings([bar(0, '100'), bar(1, '25')], [event(1, '4')]) == []

    def test_missing_trading_days_are_reported_once_with_a_count(self) -> None:
        bars = [bar(0, '10'), bar(3, '10')]
        calendar = {day(i) for i in range(4)}
        found = soft_findings(bars, [], reference_stamps=calendar)
        assert len(found) == 1 and found[0].kind == 'gap' and '2 trading days' in found[0].detail

    def test_days_outside_the_series_range_are_not_gaps(self) -> None:
        bars = [bar(2, '10'), bar(3, '10')]
        calendar = {day(i) for i in range(10)}
        assert soft_findings(bars, [], reference_stamps=calendar) == []

    def test_clean_series(self) -> None:
        bars = [bar(i, str(100 + i)) for i in range(5)]
        assert soft_findings(bars, []) == []
