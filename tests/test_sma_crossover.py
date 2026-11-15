"""The sample strategy's signal logic."""

from __future__ import annotations

from decimal import Decimal

import pytest

from conftest import make_series
from wbtrader.core.enums import SignalAction
from wbtrader.core.models import Signal
from wbtrader.strategy.base import StrategyContext
from wbtrader.strategy.sma_crossover import SmaCrossoverStrategy
from wbtrader.trading.portfolio import Portfolio

# A series engineered for fast=2, slow=4:
#   a golden cross at index 6 (close 105), then a death cross at index 9.
CROSS_UP_THEN_DOWN = [110.0, 105.0, 100.0, 95.0, 90.0, 92.0, 105.0, 120.0, 118.0, 100.0]
GOLDEN_CROSS_CLOSE = Decimal('105')
"""Close of the bar on which the golden cross fires, which is what sizing uses."""


def run(
    strategy: SmaCrossoverStrategy,
    closes: list[float],
    *,
    portfolio: Portfolio | None = None,
) -> list[Signal]:
    """Feed a close series through the strategy and collect every signal."""
    book = portfolio or Portfolio(cash=Decimal('100000'))
    ctx = StrategyContext(book, {}, symbols=['TEST'])
    signals: list[Signal] = []
    for bar in make_series(closes):
        signals.extend(strategy.on_bar(bar, ctx))
    return signals


class TestConstruction:
    def test_rejects_a_fast_period_that_is_not_faster(self) -> None:
        with pytest.raises(ValueError, match='must be less than slow_period'):
            SmaCrossoverStrategy(fast_period=30, slow_period=10)

    def test_from_params_coerces_yaml_floats_to_int_periods(self) -> None:
        strategy = SmaCrossoverStrategy.from_params(
            {'fast_period': 5.0, 'slow_period': 20.0, 'position_size_pct': 0.25}
        )
        assert isinstance(strategy, SmaCrossoverStrategy)
        assert strategy.required_history == 21

    def test_required_history_covers_the_slow_window(self) -> None:
        assert SmaCrossoverStrategy(fast_period=3, slow_period=10).required_history == 11


class TestSignals:
    def test_emits_nothing_while_warming_up(self) -> None:
        strategy = SmaCrossoverStrategy(fast_period=3, slow_period=5)
        assert run(strategy, [100.0, 101.0, 102.0]) == []

    def test_does_not_signal_on_the_first_ready_bar(self) -> None:
        # A steady uptrend has the fast average above the slow one from the
        # moment both are ready; that is a state, not a crossing.
        strategy = SmaCrossoverStrategy(fast_period=2, slow_period=4)
        rising = [100.0, 101.0, 102.0, 103.0, 104.0]
        assert run(strategy, rising) == []

    def test_golden_cross_enters_long(self) -> None:
        strategy = SmaCrossoverStrategy(fast_period=2, slow_period=4)
        signals = run(strategy, CROSS_UP_THEN_DOWN)

        assert signals[0].action is SignalAction.ENTER_LONG
        assert signals[0].symbol == 'TEST'
        assert signals[0].target_quantity is not None
        assert signals[0].target_quantity > 0

    def test_death_cross_exits_an_open_long(self) -> None:
        strategy = SmaCrossoverStrategy(fast_period=2, slow_period=4)
        portfolio = Portfolio(cash=Decimal('100000'))
        ctx = StrategyContext(portfolio, {}, symbols=['TEST'])

        collected: list[Signal] = []
        for bar in make_series(CROSS_UP_THEN_DOWN):
            for produced in strategy.on_bar(bar, ctx):
                collected.append(produced)
                # Stand in for the engine acting on the entry, so the later
                # death cross has a position to close.
                if produced.action is SignalAction.ENTER_LONG:
                    position = portfolio.position('TEST')
                    position.quantity = Decimal('10')
                    position.average_price = bar.close

        assert [s.action for s in collected] == [SignalAction.ENTER_LONG, SignalAction.EXIT]

    def test_does_not_exit_when_already_flat(self) -> None:
        # Same series, but the entry is never acted on, so the death cross has
        # nothing to close and must stay silent.
        strategy = SmaCrossoverStrategy(fast_period=2, slow_period=4)
        signals = run(strategy, CROSS_UP_THEN_DOWN)
        assert all(s.action is not SignalAction.EXIT for s in signals)

    def test_every_signal_explains_itself(self) -> None:
        strategy = SmaCrossoverStrategy(fast_period=2, slow_period=4)
        signals = run(strategy, CROSS_UP_THEN_DOWN)
        assert signals
        for produced in signals:
            assert 'SMA2' in produced.reason
            assert 'SMA4' in produced.reason


class TestSizing:
    def test_sizes_to_the_configured_fraction_of_equity(self) -> None:
        strategy = SmaCrossoverStrategy(fast_period=2, slow_period=4, position_size_pct=0.10)
        portfolio = Portfolio(cash=Decimal('100000'))
        signals = run(strategy, CROSS_UP_THEN_DOWN, portfolio=portfolio)
        # 10% of 100_000 = 10_000, at the crossing close of 105 -> 95 whole shares.
        assert signals[0].target_quantity == Decimal('95')

    def test_rounds_down_so_the_order_stays_affordable(self) -> None:
        strategy = SmaCrossoverStrategy(fast_period=2, slow_period=4, position_size_pct=1.0)
        portfolio = Portfolio(cash=Decimal('1000'))
        signals = run(strategy, CROSS_UP_THEN_DOWN, portfolio=portfolio)

        quantity = signals[0].target_quantity
        assert quantity is not None
        assert quantity * GOLDEN_CROSS_CLOSE <= Decimal('1000')

    def test_emits_no_signal_when_equity_cannot_fund_one_share(self) -> None:
        strategy = SmaCrossoverStrategy(fast_period=2, slow_period=4, position_size_pct=0.01)
        portfolio = Portfolio(cash=Decimal('100'))
        signals = run(strategy, CROSS_UP_THEN_DOWN, portfolio=portfolio)
        assert signals == []


class TestWarmup:
    def test_history_primes_indicators_without_producing_signals(self) -> None:
        strategy = SmaCrossoverStrategy(fast_period=2, slow_period=4)
        portfolio = Portfolio(cash=Decimal('100000'))
        ctx = StrategyContext(portfolio, {}, symbols=['TEST'])

        history = make_series([110.0, 105.0, 100.0, 95.0, 90.0])
        strategy.on_start(ctx, {'TEST': history})

        # Already warm: the very next rally bar can produce a cross immediately.
        rest = make_series([92.0, 105.0, 120.0])
        signals = [s for bar in rest for s in strategy.on_bar(bar, ctx)]
        assert any(s.action is SignalAction.ENTER_LONG for s in signals)


class TestMultiSymbol:
    def test_symbols_keep_independent_indicator_state(self) -> None:
        strategy = SmaCrossoverStrategy(fast_period=2, slow_period=4)
        portfolio = Portfolio(cash=Decimal('100000'))
        ctx = StrategyContext(portfolio, {}, symbols=['AAA', 'BBB'])

        crossing = CROSS_UP_THEN_DOWN
        flat = [50.0] * len(crossing)

        signals: list[Signal] = []
        for a_bar, b_bar in zip(
            make_series(crossing, symbol='AAA'),
            make_series(flat, symbol='BBB'),
            strict=True,
        ):
            signals.extend(strategy.on_bar(a_bar, ctx))
            signals.extend(strategy.on_bar(b_bar, ctx))

        assert {s.symbol for s in signals} == {'AAA'}
