"""Risk-based sizing, the drawdown brake, portfolio-level entry checks and the day clock."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import ClassVar

import pytest

from conftest import make_bar
from wbtrader.broker.paper_broker import PaperBroker
from wbtrader.core.config import (
    AppConfig,
    DrawdownBrakeConfig,
    PaperConfig,
    RiskConfig,
    SizingConfig,
)
from wbtrader.core.enums import BrakeState, SignalAction
from wbtrader.core.models import Bar, RiskState, Signal
from wbtrader.strategy.base import Strategy, StrategyContext
from wbtrader.trading.backtest import ReplayFeed
from wbtrader.trading.brake import DrawdownBrake
from wbtrader.trading.engine import TradingEngine
from wbtrader.trading.portfolio import Portfolio
from wbtrader.trading.risk import RiskManager
from wbtrader.trading.sizing import size_position


def D(value: str | float | int) -> Decimal:
    return Decimal(str(value))


class TestSizing:
    cfg = SizingConfig()  # 0.75% risk, 20% cap, $500 minimum

    def size(self, **kw: Decimal) -> Decimal:
        args = {
            'equity': D(10000),
            'cash': D(10000),
            'price': D(50),
            'risk_per_share': D(2),
        }
        args.update(kw)
        return size_position(self.cfg, **args).quantity

    def test_shares_follow_the_risk_budget(self) -> None:
        # budget 75, R 2 -> 37 shares ($1,850) is under the 20% cap ($2,000).
        assert self.size() == D(37)

    def test_position_cap_limits_a_tight_stop(self) -> None:
        # budget 75 / R 0.10 = 750 shares ($37,500) -> capped to 20% = $2,000 = 40 shares.
        assert self.size(risk_per_share=D('0.10')) == D(40)

    def test_cash_limits_the_size(self) -> None:
        assert self.size(cash=D(500)) == D(10)

    def test_too_small_a_position_is_skipped(self) -> None:
        result = size_position(
            self.cfg,
            equity=D(10000),
            cash=D(10000),
            price=D(50),
            risk_per_share=D(20),  # 75/20 = 3 shares = $150 < $500
        )
        assert result.quantity == 0
        assert 'minimum' in result.reason

    def test_unaffordable_share_is_skipped_rather_than_rounded_up(self) -> None:
        assert self.size(price=D(5000), risk_per_share=D(100)) == 0

    def test_reduced_risk_gives_fewer_shares(self) -> None:
        normal = self.size()
        reduced = size_position(
            self.cfg,
            equity=D(10000),
            cash=D(10000),
            price=D(50),
            risk_per_share=D(2),
            risk_per_trade_pct=D('0.40'),
        ).quantity
        assert reduced == D(20) and reduced < normal


class TestDrawdownBrake:
    def make(self, cooldown: int | None = 3) -> DrawdownBrake:
        return DrawdownBrake(DrawdownBrakeConfig(cooldown_bars=cooldown))

    def feed(self, brake: DrawdownBrake, *equities: int) -> list[BrakeState]:
        return [brake.update(D(e)) for e in equities]

    def test_steps_through_the_states(self) -> None:
        brake = self.make()
        states = self.feed(brake, 100, 95, 89, 84)
        assert states == [
            BrakeState.NORMAL,
            BrakeState.NORMAL,
            BrakeState.REDUCED,
            BrakeState.NO_ENTRIES,
        ]
        assert brake.blocks_entries

    def test_restore_needs_drawdown_below_the_lower_threshold(self) -> None:
        brake = self.make()
        self.feed(brake, 100, 89)  # 11% down: REDUCED
        assert brake.update(D(92)) is BrakeState.REDUCED  # 8% down, not yet below 7%
        assert brake.update(D(94)) is BrakeState.NORMAL  # 6% down

    def test_halt_lifts_on_recovery(self) -> None:
        brake = self.make(cooldown=None)
        self.feed(brake, 100, 84)
        assert brake.update(D(90)) is BrakeState.NO_ENTRIES  # still 10% down
        assert brake.update(D(94)) is BrakeState.NORMAL

    def test_cooldown_unlocks_a_flat_account_and_does_not_reflap(self) -> None:
        brake = self.make(cooldown=3)
        states = self.feed(brake, 100, 84, 84, 84, 84, 84, 84)
        assert states[1:4] == [BrakeState.NO_ENTRIES] * 3
        assert states[4] is BrakeState.REDUCED  # cooldown reached
        assert BrakeState.NO_ENTRIES not in states[5:]  # not re-halted while still at 16%

    def test_reduced_settings_only_apply_off_normal(self) -> None:
        brake = self.make()
        brake.update(D(100))
        assert brake.reduced_risk_pct is None and brake.max_positions_override is None
        brake.update(D(89))
        assert brake.reduced_risk_pct == D('0.40') and brake.max_positions_override == 5

    def test_thresholds_must_nest(self) -> None:
        with pytest.raises(ValueError, match='restore_below'):
            DrawdownBrakeConfig(restore_below=D(12))


def risk_config(**overrides: object) -> RiskConfig:
    base: dict[str, object] = {
        'max_order_notional': None,
        'max_position_notional': None,
        'max_gross_exposure': None,
        'max_open_orders': None,
        'max_orders_per_day': None,
        'max_daily_loss': None,
    }
    base.update(overrides)
    return RiskConfig(**base)


class Scripted(Strategy):
    name = 'scripted'

    def __init__(self, script: Mapping[int, Sequence[Signal]]) -> None:
        super().__init__()
        self._script = script
        self._index = -1
        self.states: list[RiskState | None] = []

    def on_bars(self, bars: Mapping[str, Bar], ctx: StrategyContext) -> list[Signal]:
        self._index += 1
        self.states.append(ctx.risk_state)
        return list(self._script.get(self._index, ()))


def entry(symbol: str, risk: str = '2', qty: str | None = None) -> Signal:
    return Signal(
        symbol=symbol,
        action=SignalAction.ENTER_LONG,
        risk_per_share=D(risk),
        target_quantity=D(qty) if qty else None,
    )


def stop(symbol: str, price: str) -> Signal:
    return Signal(symbol=symbol, action=SignalAction.SET_STOP, stop_price=D(price))


def flat(symbol: str, price: float, count: int = 8) -> list[Bar]:
    return [
        make_bar(price, symbol=symbol, index=i, open_=price, high=price + 1, low=price - 1)
        for i in range(count)
    ]


def run(
    script: Mapping[int, Sequence[Signal]],
    symbols: Mapping[str, float],
    *,
    risk: RiskConfig | None = None,
    sizing: SizingConfig | None = None,
    sectors: Mapping[str, str] | None = None,
    cash: int = 100000,
    count: int = 8,
    series: Mapping[str, list[Bar]] | None = None,
) -> tuple[TradingEngine, PaperBroker, Scripted]:
    cfg = AppConfig(
        paper=PaperConfig(starting_cash=D(cash), slippage_bps=D(0)),
        risk=risk or risk_config(),
        sizing=sizing or SizingConfig(),
    )
    broker = PaperBroker(cfg.paper)
    strategy = Scripted(script)
    feed = ReplayFeed(series or {s: flat(s, p, count) for s, p in symbols.items()}, 0)
    engine = TradingEngine(
        strategy=strategy,
        feed=feed,
        broker=broker,
        portfolio=Portfolio(cash=cfg.paper.starting_cash),
        config=cfg,
        sector_of=(lambda s: sectors.get(s)) if sectors is not None else None,
    )
    engine.set_context(StrategyContext(engine.portfolio, {}, symbols=feed.symbols))
    engine.run(install_signal_handlers=False)
    return engine, broker, strategy


class TestEngineSizing:
    def test_entry_is_sized_from_risk_per_share(self) -> None:
        engine, _, _ = run({0: [entry('AAA', risk='2')]}, {'AAA': 50})
        # equity 100k, 0.75% = 750, /2 = 375 sh ($18,750) < 20% cap ($20,000)
        assert engine.portfolio.quantity_of('AAA') == D(375)

    def test_explicit_quantity_is_not_resized(self) -> None:
        engine, _, _ = run({0: [entry('AAA', qty='7')]}, {'AAA': 50})
        assert engine.portfolio.quantity_of('AAA') == D(7)

    def test_entry_below_the_minimum_is_skipped(self) -> None:
        engine, broker, _ = run({0: [entry('AAA', risk='500')]}, {'AAA': 50})
        assert engine.portfolio.quantity_of('AAA') == 0
        assert broker.order_history() == []

    def test_brake_reduces_the_risk_fraction(self) -> None:
        brake = DrawdownBrakeConfig(reduce_at=D(1), halt_entries_at=D(50), restore_below=D('0.5'))
        _, _, strategy = run(
            {0: [entry('AAA', qty='1900')]},
            {'AAA': 50.0},
            risk=risk_config(drawdown_brake=brake),
            series={'AAA': falling('AAA')},
        )
        fractions = {st.risk_per_trade_pct for st in strategy.states if st is not None}
        assert fractions == {D('0.75'), D('0.40')}


def falling(symbol: str) -> list[Bar]:
    """Flat for two bars, then a 4% step down that holds."""
    prices = [50.0, 50.0, 48.0, 48.0, 48.0, 48.0, 48.0, 48.0]
    return [
        make_bar(p, symbol=symbol, index=i, open_=p, high=p + 0.5, low=p - 0.5)
        for i, p in enumerate(prices)
    ]


class TestPortfolioChecks:
    symbols: ClassVar[dict[str, float]] = {'AAA': 50.0, 'BBB': 50.0, 'CCC': 50.0}

    def test_max_positions_blocks_the_extra_entry(self) -> None:
        script = {0: [entry('AAA', qty='10'), entry('BBB', qty='10'), entry('CCC', qty='10')]}
        engine, _, _ = run(script, self.symbols, risk=risk_config(max_positions=2))
        held = [s for s in self.symbols if engine.portfolio.quantity_of(s) > 0]
        assert held == ['AAA', 'BBB']

    def test_exits_are_never_blocked_by_the_caps(self) -> None:
        exit_ = Signal(symbol='AAA', action=SignalAction.EXIT)
        engine, _, _ = run(
            {0: [entry('AAA', qty='10')], 3: [exit_]},
            {'AAA': 50.0},
            risk=risk_config(max_positions=1, max_heat_pct=D('0.01')),
        )
        assert engine.portfolio.quantity_of('AAA') == 0

    def test_free_slots_are_visible_to_the_strategy(self) -> None:
        _, _, strategy = run(
            {0: [entry('AAA', qty='10')]}, self.symbols, risk=risk_config(max_positions=3)
        )
        first, second = strategy.states[0], strategy.states[1]
        assert first is not None and first.free_slots == 3
        assert second is not None and second.free_slots == 2

    def test_a_duplicate_pending_entry_is_blocked(self) -> None:
        engine, broker, _ = run({0: [entry('AAA', qty='10'), entry('AAA', qty='10')]}, {'AAA': 50})
        assert len(broker.order_history()) == 1
        assert engine.portfolio.quantity_of('AAA') == 10

    def test_sector_cap_blocks_the_third_and_unknown_sectors(self) -> None:
        sectors = {'AAA': 'tech', 'BBB': 'tech'}
        script = {0: [entry('AAA', qty='5'), entry('BBB', qty='5'), entry('CCC', qty='5')]}
        engine, _, _ = run(
            script,
            self.symbols,
            risk=risk_config(max_per_sector=1),
            sectors=sectors,
        )
        # BBB hits the tech cap; CCC has no sector so is blocked too.
        assert [s for s in self.symbols if engine.portfolio.quantity_of(s) > 0] == ['AAA']

    def test_heat_blocks_an_entry_that_would_exceed_it(self) -> None:
        # Heat limit 1% of 100k = 1,000. AAA: 375 sh * R2 = 750. BBB: another 750 -> 1,500.
        script = {0: [entry('AAA'), entry('BBB')]}
        engine, _, _ = run(script, self.symbols, risk=risk_config(max_heat_pct=D(1)))
        assert engine.portfolio.quantity_of('AAA') > 0
        assert engine.portfolio.quantity_of('BBB') == 0

    def test_a_trailed_stop_frees_heat(self) -> None:
        # 375 shares. A stop at 48 risks 2*375 = 750 (0.75%); raised to 48.8 it risks 450.
        script = {0: [entry('AAA')], 2: [stop('AAA', '48')], 4: [stop('AAA', '48.8')]}
        engine, _, strategy = run(script, {'AAA': 50.0}, risk=risk_config(max_heat_pct=D(5)))
        heats = [st.heat_pct for st in strategy.states if st is not None]
        assert max(heats) == pytest.approx(0.75, abs=0.01)
        assert engine.risk_state().heat_pct == pytest.approx(0.45, abs=0.01)

    def test_brake_halts_entries(self) -> None:
        brake = DrawdownBrakeConfig(reduce_at=D(1), halt_entries_at=D(2), restore_below=D('0.5'))
        series = {'AAA': falling('AAA'), 'BBB': flat('BBB', 50.0)}
        script = {0: [entry('AAA', qty='1900')], 5: [entry('BBB', qty='5')]}
        braked, _, _ = run(
            script,
            {'AAA': 50.0, 'BBB': 50.0},
            risk=risk_config(drawdown_brake=brake),
            series=series,
        )
        control, _, _ = run(script, {'AAA': 50.0, 'BBB': 50.0}, series=series)
        assert braked.portfolio.quantity_of('BBB') == 0
        assert control.portfolio.quantity_of('BBB') == 5


class TestDayClock:
    def test_counters_roll_on_simulated_days(self) -> None:
        manager = RiskManager(risk_config(max_orders_per_day=1), Portfolio(cash=D(1000)))
        day1 = datetime(2020, 1, 2, tzinfo=UTC)
        manager.roll_day_if_needed(day1)
        manager.record_submission()
        manager.roll_day_if_needed(day1 + timedelta(hours=1))
        assert manager._orders_today == 1  # same day: no reset
        manager.roll_day_if_needed(day1 + timedelta(days=1))
        assert manager._orders_today == 0  # next simulated day resets

    def test_backtest_order_budget_is_per_simulated_day(self) -> None:
        # 1 order/day limit; entry on day 0 and exit on day 3 must both go through.
        exit_ = Signal(symbol='AAA', action=SignalAction.EXIT)
        engine, broker, _ = run(
            {0: [entry('AAA', qty='5')], 3: [exit_]},
            {'AAA': 50.0},
            risk=risk_config(max_orders_per_day=1),
        )
        assert len(broker.order_history()) == 2
        assert engine.portfolio.quantity_of('AAA') == 0


class TestPendingEntryCash:
    def test_a_second_entry_in_the_same_batch_is_sized_against_the_remaining_cash(self) -> None:
        # Risk budget and position cap are wide open, so cash is the only limit.
        sizing = SizingConfig(
            risk_per_trade_pct=D(100), max_position_pct=D(100), min_position_value=D(0)
        )
        engine, _, _ = run(
            {0: [entry('AAA', risk='1'), entry('BBB', risk='1')]},
            {'AAA': 50.0, 'BBB': 50.0},
            sizing=sizing,
            cash=10_000,
        )
        assert engine.portfolio.quantity_of('AAA') == D(200)  # all $10,000
        assert engine.portfolio.quantity_of('BBB') == 0
        assert engine.portfolio.cash >= 0
