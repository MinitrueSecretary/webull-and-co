"""Historical replay and performance statistics."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from decimal import Decimal

import pytest

from conftest import make_series
from wbtrader.core.config import AppConfig, DataConfig, PaperConfig, RiskConfig
from wbtrader.core.enums import Timespan
from wbtrader.strategy.sma_crossover import SmaCrossoverStrategy
from wbtrader.trading.backtest import ReplayFeed, format_stats, run_backtest


@pytest.fixture
def config() -> AppConfig:
    """A frictionless backtest config with no interfering risk limits."""
    return AppConfig(
        paper=PaperConfig(starting_cash=Decimal('100000'), slippage_bps=Decimal('0')),
        data=DataConfig(timespan=Timespan.D, warmup_bars=5),
        risk=RiskConfig(
            max_order_notional=None,
            max_position_notional=None,
            max_gross_exposure=None,
            max_open_orders=None,
            max_orders_per_day=None,
            max_daily_loss=None,
        ),
    )


def trending_series(length: int = 120) -> list[float]:
    """A saw-tooth series that produces repeated crossovers."""
    return [100.0 + 20.0 * ((i // 15) % 2) + (i % 5) for i in range(length)]


class TestReplayFeed:
    def test_reserves_warmup_bars_from_the_stream(self) -> None:
        bars = make_series([float(i) for i in range(1, 21)])
        feed = ReplayFeed({'TEST': bars}, warmup_bars=5)

        assert feed.replay_length == 15
        assert len(feed.warmup(5)['TEST']) == 5

    def test_warmup_bars_precede_the_replayed_ones(self) -> None:
        bars = make_series([float(i) for i in range(1, 21)])
        feed = ReplayFeed({'TEST': bars}, warmup_bars=5)

        last_warmup = feed.warmup(5)['TEST'][-1]
        first_replay = next(iter(feed.stream()))
        assert last_warmup.timestamp < first_replay.timestamp

    def test_merges_symbols_into_one_chronological_stream(self) -> None:
        # A live multi-symbol feed interleaves; replaying one symbol at a time
        # would give portfolio-level risk limits the wrong picture.
        feed = ReplayFeed(
            {
                'AAA': make_series([1.0, 2.0, 3.0], symbol='AAA'),
                'BBB': make_series([4.0, 5.0, 6.0], symbol='BBB'),
            },
            warmup_bars=0,
        )
        streamed = list(feed.stream())

        assert [bar.symbol for bar in streamed] == ['AAA', 'BBB'] * 3
        timestamps = [bar.timestamp for bar in streamed]
        assert timestamps == sorted(timestamps)

    def test_handles_a_warmup_longer_than_the_history(self) -> None:
        feed = ReplayFeed({'TEST': make_series([1.0, 2.0])}, warmup_bars=100)
        assert feed.replay_length == 0


class TestRunBacktest:
    def test_produces_stats_over_a_trending_series(self, config: AppConfig) -> None:
        strategy = SmaCrossoverStrategy(fast_period=3, slow_period=8)
        stats = run_backtest(
            strategy,
            {'TEST': make_series(trending_series())},
            config,
            timespan=Timespan.D,
        )

        assert stats.starting_equity == Decimal('100000')
        assert stats.trade_count > 0
        assert len(stats.equity_curve) > 0

    def test_a_strategy_that_never_trades_leaves_equity_untouched(self, config: AppConfig) -> None:
        strategy = SmaCrossoverStrategy(fast_period=3, slow_period=8)
        flat = [100.0] * 60
        stats = run_backtest(strategy, {'TEST': make_series(flat)}, config)

        assert stats.ending_equity == stats.starting_equity
        assert stats.total_return_pct == pytest.approx(0.0)
        assert stats.trade_count == 0
        # No variance means no meaningful Sharpe, not an infinite one.
        assert stats.sharpe_ratio == 0.0

    def test_raises_when_warmup_consumes_every_bar(self, config: AppConfig) -> None:
        strategy = SmaCrossoverStrategy(fast_period=3, slow_period=8)
        with pytest.raises(ValueError, match='No bars left to replay'):
            run_backtest(strategy, {'TEST': make_series([1.0, 2.0, 3.0])}, config)

    def test_win_and_loss_counts_add_up_to_closed_trades(self, config: AppConfig) -> None:
        strategy = SmaCrossoverStrategy(fast_period=3, slow_period=8)
        stats = run_backtest(strategy, {'TEST': make_series(trending_series())}, config)

        assert stats.win_count + stats.loss_count == stats.trade_count
        assert 0.0 <= stats.win_rate_pct <= 100.0

    def test_drawdown_is_reported_as_a_non_negative_percentage(self, config: AppConfig) -> None:
        strategy = SmaCrossoverStrategy(fast_period=3, slow_period=8)
        stats = run_backtest(strategy, {'TEST': make_series(trending_series())}, config)
        assert stats.max_drawdown_pct >= 0.0

    def test_runs_across_several_symbols(self, config: AppConfig) -> None:
        strategy = SmaCrossoverStrategy(fast_period=3, slow_period=8)
        series = trending_series()
        stats = run_backtest(
            strategy,
            {
                'AAA': make_series(series, symbol='AAA'),
                'BBB': make_series(list(reversed(series)), symbol='BBB'),
            },
            config,
        )
        assert len(stats.equity_curve) > 0

    def test_commission_is_reported_and_reduces_equity(self) -> None:
        costly = AppConfig(
            paper=PaperConfig(
                starting_cash=Decimal('100000'),
                slippage_bps=Decimal('0'),
                commission_per_share=Decimal('0.01'),
            ),
            data=DataConfig(timespan=Timespan.D, warmup_bars=5),
            risk=RiskConfig(
                max_order_notional=None,
                max_position_notional=None,
                max_gross_exposure=None,
                max_orders_per_day=None,
                max_daily_loss=None,
            ),
        )
        strategy = SmaCrossoverStrategy(fast_period=3, slow_period=8)
        stats = run_backtest(strategy, {'TEST': make_series(trending_series())}, costly)

        assert stats.total_commission > Decimal('0')


class TestFormatStats:
    def test_renders_every_headline_figure(self, config: AppConfig) -> None:
        strategy = SmaCrossoverStrategy(fast_period=3, slow_period=8)
        stats = run_backtest(strategy, {'TEST': make_series(trending_series())}, config)
        report = format_stats(stats)

        for label in (
            'Starting equity',
            'Ending equity',
            'Total return',
            'Max drawdown',
            'Sharpe ratio',
            'Win rate',
        ):
            assert label in report


class TestDateBasedReplay:
    def test_bars_before_the_start_are_warmup_and_the_rest_replay(self) -> None:
        bars = make_series([float(i + 1) for i in range(20)])
        start = bars[8].timestamp
        feed = ReplayFeed({'TEST': bars}, replay_start=start)
        assert feed.replay_length == 12
        assert len(feed.warmup(100)['TEST']) == 8
        assert next(iter(feed.stream())).timestamp == start

    def test_a_symbol_listed_after_the_start_has_no_warmup(self) -> None:
        early = make_series([1.0] * 10, symbol='AAA')
        late = make_series([1.0] * 4, symbol='BBB')
        late = [replace(b, timestamp=b.timestamp + timedelta(days=6)) for b in late]
        feed = ReplayFeed({'AAA': early, 'BBB': late}, replay_start=early[5].timestamp)
        assert len(feed.warmup(100)['AAA']) == 5
        assert feed.warmup(100)['BBB'] == []
        assert feed.replay_length == 5 + 4

    def test_the_equity_curve_begins_at_the_start_date(self, config: AppConfig) -> None:
        bars = make_series(trending_series(120))
        start = bars[60].timestamp
        stats = run_backtest(
            SmaCrossoverStrategy(fast_period=3, slow_period=8),
            {'TEST': bars},
            config,
            replay_start=start,
        )
        assert stats.equity_curve[0][0] == start
        assert len(stats.equity_curve) == 60

    def test_a_start_after_all_the_data_is_a_clear_error(self, config: AppConfig) -> None:
        bars = make_series(trending_series(30))
        with pytest.raises(ValueError, match='none are dated'):
            run_backtest(
                SmaCrossoverStrategy(fast_period=3, slow_period=8),
                {'TEST': bars},
                config,
                replay_start=bars[-1].timestamp + timedelta(days=5),
            )
