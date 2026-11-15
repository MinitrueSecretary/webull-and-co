"""Protective stops: paper fills, the engine's stop book, and DAY expiry."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from conftest import make_bar
from wbtrader.api.adapters import parse_order
from wbtrader.broker.paper_broker import PaperBroker
from wbtrader.core.config import AppConfig, PaperConfig, RiskConfig
from wbtrader.core.enums import OrderStatus, OrderType, Side, SignalAction, TimeInForce
from wbtrader.core.models import Bar, Fill, OrderRequest, Signal
from wbtrader.strategy.base import Strategy, StrategyContext
from wbtrader.trading.backtest import ReplayFeed
from wbtrader.trading.engine import TradingEngine
from wbtrader.trading.portfolio import Portfolio
from wbtrader.trading.stops import StopManager


def D(value: str | float) -> Decimal:
    return Decimal(str(value))


def stop_order(
    quantity: str = '10', stop: str = '95', tif: TimeInForce = TimeInForce.GTC
) -> OrderRequest:
    return OrderRequest(
        client_order_id='stop-1',
        symbol='TEST',
        side=Side.SELL,
        quantity=D(quantity),
        order_type=OrderType.STOP_LOSS,
        stop_price=D(stop),
        time_in_force=tif,
    )


def held(broker: PaperBroker, quantity: str = '10') -> None:
    """Give the paper broker a long position by filling a market buy."""
    broker.submit(
        OrderRequest(client_order_id='buy', symbol='TEST', side=Side.BUY, quantity=D(quantity))
    )
    broker.on_bar(make_bar(100, index=0))
    broker.poll_fills()


class TestPaperStopFills:
    @pytest.fixture
    def broker(self, paper_config: PaperConfig) -> PaperBroker:
        broker = PaperBroker(paper_config)
        held(broker)
        return broker

    def test_gap_down_through_the_stop_fills_at_the_open(self, broker: PaperBroker) -> None:
        broker.submit(stop_order(stop='95'))
        broker.on_bar(make_bar(88, index=1, open_=90, high=91, low=86))
        fills = broker.poll_fills()
        assert [f.price for f in fills] == [D(90)]  # not 95

    def test_intrabar_touch_fills_at_the_stop(self, broker: PaperBroker) -> None:
        broker.submit(stop_order(stop='95'))
        broker.on_bar(make_bar(96, index=1, open_=100, high=101, low=94))
        assert [f.price for f in broker.poll_fills()] == [D(95)]

    def test_untouched_stop_keeps_resting(self, broker: PaperBroker) -> None:
        broker.submit(stop_order(stop='95'))
        broker.on_bar(make_bar(100, index=1, open_=100, high=102, low=97))
        assert broker.poll_fills() == []
        assert len(broker.open_orders()) == 1  # GTC survives the bar

    def test_sell_stop_never_sells_more_than_held(self, broker: PaperBroker) -> None:
        broker.submit(stop_order(quantity='25', stop='95'))
        broker.on_bar(make_bar(90, index=1, open_=94, high=95, low=89))
        assert [f.quantity for f in broker.poll_fills()] == [D(10)]

    def test_sell_stop_on_a_flat_position_is_dropped_not_shorted(
        self, paper_config: PaperConfig
    ) -> None:
        broker = PaperBroker(paper_config)  # never bought anything
        broker.submit(stop_order())
        broker.on_bar(make_bar(80, index=1, open_=80, high=81, low=79))
        assert broker.poll_fills() == []
        assert broker.open_orders() == []
        assert broker.portfolio.quantity_of('TEST') == 0


class TestDayExpiry:
    def test_unfilled_day_limit_expires_after_one_bar(self, paper_config: PaperConfig) -> None:
        broker = PaperBroker(paper_config)
        broker.submit(
            OrderRequest(
                client_order_id='lim',
                symbol='TEST',
                side=Side.BUY,
                quantity=D(5),
                order_type=OrderType.LIMIT,
                limit_price=D(90),
                time_in_force=TimeInForce.DAY,
            )
        )
        broker.on_bar(make_bar(100, index=1))  # low never reaches 90
        assert broker.open_orders() == []
        history = {o.client_order_id: o.status for o in broker.order_history()}
        assert history['lim'] is OrderStatus.EXPIRED
        broker.on_bar(make_bar(85, index=2, open_=88, low=84))  # would have filled
        assert broker.poll_fills() == []

    def test_gtc_limit_keeps_resting(self, paper_config: PaperConfig) -> None:
        broker = PaperBroker(paper_config)
        broker.submit(
            OrderRequest(
                client_order_id='lim',
                symbol='TEST',
                side=Side.BUY,
                quantity=D(5),
                order_type=OrderType.LIMIT,
                limit_price=D(90),
                time_in_force=TimeInForce.GTC,
            )
        )
        broker.on_bar(make_bar(100, index=1))
        assert len(broker.open_orders()) == 1
        broker.on_bar(make_bar(85, index=2, open_=88, low=84))
        assert len(broker.poll_fills()) == 1


class Scripted(Strategy):
    """Emits signals from a per-batch-index script and records the stop it sees."""

    name = 'scripted'

    def __init__(self, script: Mapping[int, Sequence[Signal]]) -> None:
        super().__init__()
        self._script = script
        self._index = -1
        self.stop_seen: list[Decimal | None] = []

    def on_bars(self, bars: Mapping[str, Bar], ctx: StrategyContext) -> list[Signal]:
        self._index += 1
        self.stop_seen.append(ctx.stop_price('TEST'))
        return list(self._script.get(self._index, ()))


def enter(quantity: str, symbol: str = 'TEST') -> Signal:
    return Signal(symbol=symbol, action=SignalAction.ENTER_LONG, target_quantity=D(quantity))


def set_stop(price: str, symbol: str = 'TEST') -> Signal:
    return Signal(symbol=symbol, action=SignalAction.SET_STOP, stop_price=D(price))


def exit_(symbol: str = 'TEST') -> Signal:
    return Signal(symbol=symbol, action=SignalAction.EXIT)


def config(**risk: int | None) -> AppConfig:
    limits: dict[str, int | None] = {
        'max_order_notional': None,
        'max_position_notional': None,
        'max_gross_exposure': None,
        'max_open_orders': None,
        'max_orders_per_day': None,
        'max_daily_loss': None,
    }
    limits.update(risk)
    return AppConfig(
        paper=PaperConfig(starting_cash=D(100000), slippage_bps=D(0)),
        risk=RiskConfig(**limits),
    )


def bar(
    symbol: str,
    index: int,
    close: float,
    *,
    open_: float | None = None,
    high: float | None = None,
    low: float | None = None,
) -> Bar:
    return make_bar(close, symbol=symbol, index=index, open_=open_, high=high, low=low)


def run(
    script: Mapping[int, Sequence[Signal]],
    bars: Sequence[Bar],
    app_config: AppConfig | None = None,
) -> tuple[TradingEngine, PaperBroker, Scripted]:
    cfg = app_config or config()
    broker = PaperBroker(cfg.paper)
    strategy = Scripted(script)
    feed = ReplayFeed({s: [b for b in bars if b.symbol == s] for s in {b.symbol for b in bars}}, 0)
    engine = TradingEngine(
        strategy=strategy,
        feed=feed,
        broker=broker,
        portfolio=Portfolio(cash=cfg.paper.starting_cash),
        config=cfg,
    )
    engine.set_context(StrategyContext(engine.portfolio, {}, symbols=feed.symbols))
    engine.run(install_signal_handlers=False)
    return engine, broker, strategy


def open_stops(broker: PaperBroker) -> list[Decimal | None]:
    return [o.stop_price for o in broker.open_orders() if o.order_type is OrderType.STOP_LOSS]


FLAT = [bar('TEST', i, 100.0, open_=100.0, high=101.0, low=99.0) for i in range(8)]


class TestEngineStops:
    def test_stop_is_placed_visible_and_triggers_on_a_gap(self) -> None:
        bars = [*FLAT[:4], bar('TEST', 4, 88, open_=90, high=91, low=86), *FLAT[5:7]]
        # bar0 entry signal -> fills bar1; bar2 sets the stop; bar4 gaps through it.
        engine, broker, strategy = run({0: [enter('10')], 2: [set_stop('95')]}, bars)
        assert strategy.stop_seen[3] == D(95)
        assert engine.portfolio.quantity_of('TEST') == 0
        sells = [o for o in broker.order_history() if o.side is Side.SELL]
        assert sells[0].average_fill_price == D(90)
        assert strategy.stop_seen[-1] is None  # flat position drops the stop
        assert broker.open_orders() == []

    def test_stop_never_moves_down_but_ratchets_up(self) -> None:
        engine, broker, _ = run(
            {0: [enter('10')], 2: [set_stop('95')], 3: [set_stop('92')], 4: [set_stop('97')]},
            FLAT,
        )
        assert open_stops(broker) == [D(97)]
        assert engine.portfolio.quantity_of('TEST') == 10

    def test_stop_at_or_above_market_is_rejected(self) -> None:
        _, broker, _ = run({0: [enter('10')], 2: [set_stop('100'), set_stop('105')]}, FLAT)
        assert open_stops(broker) == []

    def test_stop_without_a_position_is_rejected(self) -> None:
        _, broker, _ = run({0: [set_stop('95')]}, FLAT)
        assert open_stops(broker) == []

    def test_exit_cancels_the_stop_and_cannot_create_a_short(self) -> None:
        engine, broker, _ = run({0: [enter('10')], 2: [set_stop('95')], 3: [exit_()]}, FLAT)
        assert engine.portfolio.quantity_of('TEST') == 0
        assert broker.portfolio.quantity_of('TEST') == 0
        assert open_stops(broker) == []

    def test_stop_is_resized_when_the_position_grows(self) -> None:
        target = Signal(symbol='TEST', action=SignalAction.SET_TARGET, target_quantity=D(25))
        _, broker, _ = run({0: [enter('10')], 2: [set_stop('95')], 3: [target]}, FLAT)
        stops = [o for o in broker.open_orders() if o.order_type is OrderType.STOP_LOSS]
        assert [(o.quantity, o.stop_price) for o in stops] == [(D(25), D(95))]

    def test_cancel_stop_removes_it(self) -> None:
        cancel = Signal(symbol='TEST', action=SignalAction.CANCEL_STOP)
        _, broker, _ = run({0: [enter('10')], 2: [set_stop('95')], 3: [cancel]}, FLAT)
        assert open_stops(broker) == []

    def test_stops_do_not_count_against_max_open_orders(self) -> None:
        bars = [*FLAT, *[bar('OTHER', i, 50.0, open_=50.0, high=51.0, low=49.0) for i in range(8)]]
        engine, _, _ = run(
            {0: [enter('10')], 2: [set_stop('95')], 3: [enter('5', 'OTHER')]},
            bars,
            config(max_open_orders=1),
        )
        assert engine.portfolio.quantity_of('OTHER') == 5

    def test_stop_bypasses_the_daily_order_budget(self) -> None:
        _, broker, _ = run(
            {0: [enter('10')], 2: [set_stop('95')]}, FLAT, config(max_orders_per_day=1)
        )
        assert open_stops(broker) == [D(95)]


class TestAdoption:
    def _held(self) -> tuple[PaperBroker, Portfolio]:
        broker = PaperBroker(PaperConfig(slippage_bps=D(0)))
        portfolio = Portfolio(cash=D(100000))
        portfolio.apply_fill(
            Fill('b', 'TEST', Side.BUY, D(10), D(100), datetime(2024, 1, 1, tzinfo=UTC))
        )
        return broker, portfolio

    def test_adopts_the_highest_stop_on_a_held_symbol(self) -> None:
        broker, portfolio = self._held()
        broker.submit(stop_order(stop='90'))
        broker.submit(
            OrderRequest(
                client_order_id='stop-2',
                symbol='TEST',
                side=Side.SELL,
                quantity=D(10),
                order_type=OrderType.STOP_LOSS,
                stop_price=D(93),
                time_in_force=TimeInForce.GTC,
            )
        )
        manager = StopManager(broker, portfolio)
        assert manager.adopt(broker.open_orders()) == 1
        assert manager.price('TEST') == D(93)

    def test_ignores_stops_on_symbols_not_held(self) -> None:
        broker = PaperBroker(PaperConfig(slippage_bps=D(0)))
        broker.submit(stop_order())
        manager = StopManager(broker, Portfolio(cash=D(1000)))
        assert manager.adopt(broker.open_orders()) == 0

    def test_ignores_orders_without_a_client_id(self) -> None:
        broker, portfolio = self._held()
        broker.submit(stop_order())
        orders = [replace(o, client_order_id='') for o in broker.open_orders()]
        assert StopManager(broker, portfolio).adopt(orders) == 0


def test_parse_order_reads_the_stop_price() -> None:
    order = parse_order(
        {
            'client_order_id': 'x',
            'symbol': 'TEST',
            'side': 'SELL',
            'quantity': '10',
            'order_type': 'STOP_LOSS',
            'stop_price': '93.5',
            'order_status': 'SUBMITTED',
        }
    )
    assert order.order_type is OrderType.STOP_LOSS
    assert order.stop_price == D('93.5')
