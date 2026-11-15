"""Cross-sectional batching: grouped replay, the on_bars hook and per-timestamp equity."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from decimal import Decimal

import pytest

from conftest import make_series
from wbtrader.core.config import AppConfig, DataConfig, PaperConfig, RiskConfig
from wbtrader.core.enums import SignalAction, Timespan
from wbtrader.core.models import Bar, Signal
from wbtrader.data.feed import BatchingFeed, group_by_timestamp
from wbtrader.strategy.base import Strategy, StrategyContext
from wbtrader.strategy.sma_crossover import SmaCrossoverStrategy
from wbtrader.trading.backtest import ReplayFeed, run_backtest
from wbtrader.trading.engine import TradingEngine
from wbtrader.trading.portfolio import Portfolio


@pytest.fixture
def config() -> AppConfig:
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


def saw(length: int = 120) -> list[float]:
    return [100.0 + 20.0 * ((i // 15) % 2) + (i % 5) for i in range(length)]


class TestReplayBatches:
    def test_groups_symbols_by_timestamp(self) -> None:
        feed = ReplayFeed(
            {
                'AAA': make_series([1.0, 2.0, 3.0], symbol='AAA'),
                'BBB': make_series([4.0, 5.0, 6.0], symbol='BBB'),
            },
            warmup_bars=0,
        )
        batches = list(feed.stream_batches())
        assert [len(b) for b in batches] == [2, 2, 2]
        assert all(len({bar.timestamp for bar in batch}) == 1 for batch in batches)
        assert isinstance(feed, BatchingFeed)

    def test_a_symbol_missing_a_day_gives_a_smaller_batch(self) -> None:
        aaa = make_series([1.0, 2.0, 3.0], symbol='AAA')
        bbb = make_series([4.0, 5.0, 6.0], symbol='BBB')
        del bbb[1]
        feed = ReplayFeed({'AAA': aaa, 'BBB': bbb}, warmup_bars=0)
        assert sorted(len(b) for b in feed.stream_batches()) == [1, 2, 2]

    def test_group_by_timestamp_flushes_on_change_and_at_end(self) -> None:
        a = make_series([1.0, 2.0], symbol='AAA')
        b = make_series([3.0, 4.0], symbol='BBB')
        stream = [a[0], b[0], a[1], b[1]]
        assert [len(g) for g in group_by_timestamp(stream)] == [2, 2]


class CrossSection(Strategy):
    """Records every batch it is shown and the equity it sees."""

    name = 'xsec'

    def __init__(self) -> None:
        super().__init__()
        self.batches: list[dict[str, Bar]] = []
        self.equity_seen: list[Decimal] = []
        self.on_bar_calls = 0

    def on_bar(self, bar: Bar, ctx: StrategyContext) -> list[Signal]:
        self.on_bar_calls += 1
        return []

    def on_bars(self, bars: Mapping[str, Bar], ctx: StrategyContext) -> list[Signal]:
        self.batches.append(dict(bars))
        self.equity_seen.append(ctx.equity)
        return []


class TestEngineBatches:
    def test_strategy_sees_one_call_per_timestamp_with_every_symbol(
        self, config: AppConfig
    ) -> None:
        strategy = CrossSection()
        run_backtest(
            strategy,
            {
                'AAA': make_series([float(i + 1) for i in range(20)], symbol='AAA'),
                'BBB': make_series([float(i + 2) for i in range(20)], symbol='BBB'),
            },
            config,
        )
        assert len(strategy.batches) == 15
        assert all(set(batch) == {'AAA', 'BBB'} for batch in strategy.batches)
        assert strategy.on_bar_calls == 0  # an overriding on_bars bypasses on_bar

    def test_strategy_never_sees_a_later_timestamp(self, config: AppConfig) -> None:
        strategy = CrossSection()
        run_backtest(
            strategy,
            {'AAA': make_series([float(i + 1) for i in range(20)], symbol='AAA')},
            config,
        )
        stamps = [next(iter(b.values())).timestamp for b in strategy.batches]
        assert stamps == sorted(stamps)
        assert len(set(stamps)) == len(stamps)

    def test_equity_curve_has_one_point_per_timestamp(self, config: AppConfig) -> None:
        symbols = {
            name: make_series([float(i + 1) for i in range(30)], symbol=name)
            for name in ('AAA', 'BBB', 'CCC')
        }
        stats = run_backtest(CrossSection(), symbols, config)
        assert len(stats.equity_curve) == 25  # 30 bars minus 5 warm-up, not 75

    def test_default_on_bars_matches_per_bar_processing(self, config: AppConfig) -> None:
        # Regression: a per-symbol strategy trades the same through the batch path.
        series = {'TEST': make_series(saw())}
        batched = run_backtest(SmaCrossoverStrategy(fast_period=3, slow_period=8), series, config)

        # Drive the same bars one at a time through the legacy single-bar entry.
        feed = ReplayFeed(series, warmup_bars=8 + 1)
        from wbtrader.broker.paper_broker import PaperBroker

        broker = PaperBroker(config.paper)
        portfolio = Portfolio(cash=config.paper.starting_cash)
        engine = TradingEngine(
            strategy=SmaCrossoverStrategy(fast_period=3, slow_period=8),
            feed=feed,
            broker=broker,
            portfolio=portfolio,
            config=config,
        )
        engine.set_context(StrategyContext(portfolio, {}, symbols=feed.symbols))
        engine._warm_up()
        for bar in feed.stream():
            engine.process_bar(bar)

        assert len(portfolio.closed_trades) == batched.trade_count
        assert portfolio.equity == batched.ending_equity


class _PlainFeed:
    """A feed with only the base contract: no stream_batches."""

    def __init__(self, bars: list[Bar]) -> None:
        self._bars = bars
        self.symbols = sorted({bar.symbol for bar in bars})

    def warmup(self, count: int) -> dict[str, list[Bar]]:
        return {}

    def stream(self) -> Iterator[Bar]:
        yield from self._bars

    def stop(self) -> None:
        return None


def _engine(strategy: Strategy, feed: _PlainFeed, config: AppConfig) -> TradingEngine:
    from wbtrader.broker.paper_broker import PaperBroker

    portfolio = Portfolio(cash=config.paper.starting_cash)
    engine = TradingEngine(
        strategy=strategy,
        feed=feed,
        broker=PaperBroker(config.paper),
        portfolio=portfolio,
        config=config,
    )
    engine.set_context(StrategyContext(portfolio, {}, symbols=feed.symbols))
    return engine


class TestFallbackFeed:
    def test_plain_feed_is_grouped_by_timestamp_and_warns(
        self, config: AppConfig, caplog: pytest.LogCaptureFixture
    ) -> None:
        a = make_series([1.0, 2.0], symbol='AAA')
        b = make_series([3.0, 4.0], symbol='BBB')
        strategy = CrossSection()
        engine = _engine(strategy, _PlainFeed([a[0], b[0], a[1], b[1]]), config)
        with caplog.at_level(logging.WARNING):
            engine.run(install_signal_handlers=False)
        assert [set(batch) for batch in strategy.batches] == [{'AAA', 'BBB'}, {'AAA', 'BBB'}]
        assert any(
            'cannot signal when a timestamp is complete' in r.message for r in caplog.records
        )

    def test_per_symbol_strategy_on_plain_feed_does_not_warn(
        self, config: AppConfig, caplog: pytest.LogCaptureFixture
    ) -> None:
        class PerSymbol(Strategy):
            def on_bar(self, bar: Bar, ctx: StrategyContext) -> list[Signal]:
                return [Signal(symbol=bar.symbol, action=SignalAction.EXIT)]

        engine = _engine(PerSymbol(), _PlainFeed(make_series([1.0, 2.0])), config)
        with caplog.at_level(logging.WARNING):
            engine.run(install_signal_handlers=False)
        assert not any('cannot signal' in r.message for r in caplog.records)
