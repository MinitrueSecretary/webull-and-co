"""The trading loop, end to end, with a paper broker and a scripted feed."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from decimal import Decimal

from conftest import make_series
from wbtrader.broker.paper_broker import PaperBroker
from wbtrader.core.config import AppConfig, PaperConfig, RiskConfig
from wbtrader.core.enums import Side, SignalAction, Timespan
from wbtrader.core.models import Bar, Signal
from wbtrader.strategy.base import Strategy, StrategyContext
from wbtrader.trading.engine import TradingEngine
from wbtrader.trading.portfolio import Portfolio


class ScriptedFeed:
    """A feed that replays a fixed bar list. Satisfies ``MarketDataFeed``."""

    def __init__(self, bars: Sequence[Bar], warmup: Sequence[Bar] = ()) -> None:
        self._bars = list(bars)
        self._warmup = list(warmup)
        self.stopped = False

    @property
    def symbols(self) -> Sequence[str]:
        return tuple({bar.symbol for bar in self._bars})

    def warmup(self, count: int) -> dict[str, list[Bar]]:
        if not self._warmup:
            return {}
        return {self._warmup[0].symbol: self._warmup[-count:]}

    def stream(self) -> Iterator[Bar]:
        yield from self._bars

    def stop(self) -> None:
        self.stopped = True


class ScriptedStrategy(Strategy):
    """Emits signals from a per-bar-index script, so tests control timing exactly."""

    name = 'scripted'

    def __init__(self, script: dict[int, Signal] | None = None) -> None:
        super().__init__()
        self._script = script or {}
        self._index = -1
        self.fills: list[str] = []
        self.started_with: dict[str, int] = {}

    def on_start(self, ctx: StrategyContext, history: object) -> None:
        if isinstance(history, dict):
            self.started_with = {k: len(v) for k, v in history.items()}

    def on_bar(self, bar: Bar, ctx: StrategyContext) -> list[Signal]:
        self._index += 1
        produced = self._script.get(self._index)
        return [produced] if produced else []

    def on_fill(self, fill: object, ctx: StrategyContext) -> None:
        self.fills.append(getattr(fill, 'symbol', '?'))


def build(
    bars: Sequence[Bar],
    script: dict[int, Signal] | None = None,
    *,
    config: AppConfig | None = None,
    warmup: Sequence[Bar] = (),
) -> tuple[TradingEngine, PaperBroker, ScriptedStrategy, ScriptedFeed]:
    """Wire an engine over a paper broker and a scripted feed."""
    app_config = config or AppConfig(
        paper=PaperConfig(slippage_bps=Decimal('0')),
        risk=RiskConfig(
            max_order_notional=None,
            max_position_notional=None,
            max_gross_exposure=None,
            max_open_orders=None,
            max_orders_per_day=None,
            max_daily_loss=None,
        ),
    )
    broker = PaperBroker(app_config.paper)
    strategy = ScriptedStrategy(script)
    feed = ScriptedFeed(bars, warmup)
    engine = TradingEngine(
        strategy=strategy,
        feed=feed,
        broker=broker,
        # The engine keeps its own books, as it does in live trading.
        portfolio=Portfolio(cash=app_config.paper.starting_cash),
        config=app_config,
    )
    return engine, broker, strategy, feed


def enter_long(quantity: str, symbol: str = 'TEST') -> Signal:
    """Build an entry signal."""
    return Signal(
        symbol=symbol,
        action=SignalAction.ENTER_LONG,
        target_quantity=Decimal(quantity),
        reason='test entry',
    )


class TestSignalToOrder:
    def test_an_entry_signal_becomes_a_buy_that_fills_on_the_next_bar(self) -> None:
        bars = make_series([100.0, 101.0, 102.0])
        engine, _, _, _ = build(bars, {0: enter_long('10')})

        engine.run(install_signal_handlers=False)

        assert engine.portfolio.quantity_of('TEST') == Decimal('10')

    def test_an_exit_signal_closes_the_position(self) -> None:
        bars = make_series([100.0, 110.0, 120.0, 130.0])
        script = {
            0: enter_long('10'),
            2: Signal(symbol='TEST', action=SignalAction.EXIT, reason='test exit'),
        }
        engine, _, _, _ = build(bars, script)

        engine.run(install_signal_handlers=False)

        assert engine.portfolio.position('TEST').is_flat

    def test_an_exit_on_a_flat_position_produces_no_order(self) -> None:
        bars = make_series([100.0, 101.0])
        script = {0: Signal(symbol='TEST', action=SignalAction.EXIT)}
        engine, broker, _, _ = build(bars, script)

        engine.run(install_signal_handlers=False)

        assert broker.order_history() == []

    def test_a_target_matching_the_current_position_produces_no_order(self) -> None:
        bars = make_series([100.0, 101.0, 102.0, 103.0])
        script = {0: enter_long('10'), 2: enter_long('10')}
        engine, broker, _, _ = build(bars, script)

        engine.run(install_signal_handlers=False)

        assert len(broker.order_history()) == 1

    def test_set_target_resizes_an_existing_position(self) -> None:
        bars = make_series([100.0, 101.0, 102.0, 103.0])
        script = {
            0: enter_long('10'),
            2: Signal(
                symbol='TEST',
                action=SignalAction.SET_TARGET,
                target_quantity=Decimal('25'),
            ),
        }
        engine, broker, _, _ = build(bars, script)

        engine.run(install_signal_handlers=False)

        assert engine.portfolio.quantity_of('TEST') == Decimal('25')
        # The second order buys only the 15-share difference.
        assert broker.order_history()[1].quantity == Decimal('15')

    def test_a_short_target_sells(self) -> None:
        bars = make_series([100.0, 101.0, 102.0])
        script = {
            0: Signal(
                symbol='TEST',
                action=SignalAction.ENTER_SHORT,
                target_quantity=Decimal('10'),
            )
        }
        engine, broker, _, _ = build(bars, script)

        engine.run(install_signal_handlers=False)

        assert broker.order_history()[0].side is Side.SELL
        assert engine.portfolio.quantity_of('TEST') == Decimal('-10')

    def test_the_signal_reason_travels_onto_the_order(self) -> None:
        bars = make_series([100.0, 101.0])
        engine, broker, _, _ = build(bars, {0: enter_long('10')})

        engine.run(install_signal_handlers=False)

        assert broker.order_history()[0].message == 'test entry'


class TestOrdering:
    def test_fills_reach_the_portfolio_before_the_next_signal(self) -> None:
        # A strategy must see the position its last order produced, or it will
        # re-issue the same entry.
        bars = make_series([100.0, 101.0, 102.0, 103.0])
        script = {0: enter_long('10'), 1: enter_long('10')}
        engine, broker, _, _ = build(bars, script)

        engine.run(install_signal_handlers=False)

        # The bar-1 signal sees the filled position and asks for no change.
        assert len(broker.order_history()) == 1
        assert engine.portfolio.quantity_of('TEST') == Decimal('10')

    def test_each_fill_is_counted_exactly_once(self) -> None:
        # The engine and the paper broker keep separate books. If they shared
        # one portfolio object every fill would be applied twice.
        bars = make_series([100.0, 101.0, 102.0])
        engine, broker, _, _ = build(bars, {0: enter_long('10')})

        engine.run(install_signal_handlers=False)

        assert engine.portfolio.quantity_of('TEST') == Decimal('10')
        assert broker.portfolio.quantity_of('TEST') == Decimal('10')
        assert engine.portfolio.positions['TEST'] is not broker.portfolio.positions['TEST']

    def test_the_strategy_is_notified_of_fills(self) -> None:
        bars = make_series([100.0, 101.0, 102.0])
        engine, _, strategy, _ = build(bars, {0: enter_long('10')})

        engine.run(install_signal_handlers=False)

        assert strategy.fills == ['TEST']

    def test_warmup_history_reaches_on_start(self) -> None:
        warmup = make_series([90.0, 91.0, 92.0])
        engine, _, strategy, _ = build(make_series([100.0]), warmup=warmup)

        engine.run(install_signal_handlers=False)

        assert strategy.started_with == {'TEST': 3}

    def test_every_bar_is_counted(self) -> None:
        engine, _, _, _ = build(make_series([100.0, 101.0, 102.0]))
        engine.run(install_signal_handlers=False)
        assert engine.bars_processed == 3

    def test_the_feed_is_stopped_on_shutdown(self) -> None:
        engine, _, _, feed = build(make_series([100.0]))
        engine.run(install_signal_handlers=False)
        assert feed.stopped


class TestRiskIntegration:
    def test_a_blocked_order_never_reaches_the_broker(self) -> None:
        config = AppConfig(
            paper=PaperConfig(slippage_bps=Decimal('0')),
            risk=RiskConfig(max_order_notional=Decimal('100')),
        )
        bars = make_series([100.0, 101.0, 102.0])
        engine, broker, _, _ = build(bars, {0: enter_long('10')}, config=config)

        engine.run(install_signal_handlers=False)

        assert broker.order_history() == []
        assert engine.portfolio.position('TEST').is_flat

    def test_the_kill_switch_halts_the_run(self) -> None:
        config = AppConfig(
            paper=PaperConfig(starting_cash=Decimal('10000'), slippage_bps=Decimal('0')),
            risk=RiskConfig(
                max_order_notional=None,
                max_position_notional=None,
                max_gross_exposure=None,
                max_daily_loss=Decimal('100'),
                flatten_on_kill=False,
            ),
        )
        # Buy, then let the price collapse past the daily loss limit.
        bars = make_series([100.0, 100.0, 50.0, 40.0, 30.0])
        engine, _, _, _ = build(bars, {0: enter_long('50')}, config=config)

        engine.run(install_signal_handlers=False)

        assert engine.risk.is_halted
        assert engine.bars_processed < len(bars)


class TestFlatten:
    def test_flatten_submits_a_closing_order_for_each_position(self) -> None:
        bars = make_series([100.0, 101.0, 102.0])
        engine, _, _, _ = build(bars, {0: enter_long('10')})
        engine.run(install_signal_handlers=False)

        submitted = engine.flatten()

        assert len(submitted) == 1
        assert submitted[0].side is Side.SELL
        assert submitted[0].quantity == Decimal('10')

    def test_flatten_is_a_no_op_when_already_flat(self) -> None:
        engine, _, _, _ = build(make_series([100.0]))
        engine.run(install_signal_handlers=False)
        assert engine.flatten() == []


class TestExecutionStyle:
    def test_a_configured_limit_style_prices_through_the_close(self) -> None:
        from wbtrader.core.config import ExecutionConfig

        config = AppConfig(
            execution=ExecutionConfig(default_order_type='LIMIT', limit_offset_bps=100),
            paper=PaperConfig(slippage_bps=Decimal('0')),
            risk=RiskConfig(
                max_order_notional=None,
                max_position_notional=None,
                max_gross_exposure=None,
            ),
        )
        bars = make_series([100.0, 101.0, 102.0], timespan=Timespan.D)
        engine, broker, _, _ = build(bars, {0: enter_long('10')}, config=config)

        engine.run(install_signal_handlers=False)

        order = broker.order_history()[0]
        # A buy prices 1% above the 100.00 close.
        assert order.limit_price == Decimal('101')
