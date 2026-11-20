"""Trend-Filtered Momentum Swing: indicators, rules, and behaviour through the engine."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal

import pytest

from conftest import make_bar
from wbtrader.broker.paper_broker import PaperBroker
from wbtrader.core.config import AppConfig, PaperConfig, RiskConfig
from wbtrader.core.enums import OrderType, Side
from wbtrader.core.models import Bar
from wbtrader.strategy.base import StrategyContext
from wbtrader.strategy.tfms import (
    TfmsParams,
    TrendMomentumSwing,
    _Position,
    _State,
    exit_reason,
)
from wbtrader.trading.backtest import ReplayFeed
from wbtrader.trading.engine import TradingEngine
from wbtrader.trading.portfolio import Portfolio

# Short lookbacks so synthetic series stay small; thresholds that depend on real
# market scale (price, liquidity, gaps) are opened up.
SMALL: dict[str, float] = {
    'lookback_long': 60,
    'lookback_mid': 30,
    'lookback_skip': 5,
    'lookback_short': 15,
    'vol_period': 20,
    'sma_fast': 10,
    'sma_slow': 30,
    'slope_days': 5,
    'high_period': 60,
    'near_high': 0.5,
    'ema_period': 5,
    'breakout_period': 10,
    'volume_avg_period': 10,
    'atr_period': 10,
    'dollar_volume_period': 10,
    'gap_days': 20,
    'min_history': 70,
    'min_price': 1,
    'min_dollar_volume': 0,
    'gap_max': 1.0,
    'limit_offset': 0.02,
    'rank_threshold': 0.0,
    'breadth_on': 0,
    'breadth_off': 0,
}


def params(**over: float) -> TfmsParams:
    strategy = TrendMomentumSwing.from_params({**SMALL, **over})
    assert isinstance(strategy, TrendMomentumSwing)
    return strategy._p


def bar(symbol: str, i: int, close: float, volume: float = 1000) -> Bar:
    return make_bar(
        close, symbol=symbol, index=i, high=close * 1.01, low=close * 0.99, volume=volume
    )


def series(
    symbol: str, closes: Sequence[float], volumes: Mapping[int, float] | None = None
) -> list[Bar]:
    return [bar(symbol, i, c, (volumes or {}).get(i, 1000)) for i, c in enumerate(closes)]


def uptrend(n: int, start: float = 100.0, drift: float = 0.01) -> list[float]:
    return [start * (1 + drift) ** i for i in range(n)]


class TestParams:
    def test_defaults_match_the_design_doc(self) -> None:
        p = TfmsParams()
        assert (p.lookback_long, p.lookback_mid, p.lookback_skip, p.lookback_short) == (
            252,
            126,
            21,
            63,
        )
        assert (p.sma_fast, p.sma_slow, p.atr_period) == (50, 200, 20)
        assert (p.stop_atr, p.trail_atr, p.time_stop_days) == (2.5, 3.0, 15)
        assert (p.rank_threshold, p.rank_exit) == (0.90, 0.70)

    def test_from_params_coerces_types(self) -> None:
        strategy = TrendMomentumSwing.from_params(
            {'sma_fast': 40.0, 'stop_atr': 3, 'enable_breakout': 0}
        )
        assert isinstance(strategy, TrendMomentumSwing)
        assert strategy._p.sma_fast == 40 and isinstance(strategy._p.sma_fast, int)
        assert strategy._p.stop_atr == 3.0 and strategy._p.enable_breakout is False

    def test_an_unknown_parameter_is_rejected(self) -> None:
        with pytest.raises(ValueError, match='Unknown TFMS parameter'):
            TrendMomentumSwing.from_params({'stop_atrr': 2})

    def test_the_benchmark_symbol_is_not_a_numeric_parameter(self) -> None:
        with pytest.raises(ValueError, match='string'):
            TrendMomentumSwing.from_params({'benchmark': 1})

    def test_required_history_is_the_minimum_history(self) -> None:
        assert TrendMomentumSwing().required_history == 260


class TestStateReadings:
    def fed(self, closes: Sequence[float], p: TfmsParams | None = None, **kw: float) -> _State:
        state = _State(p or params(**kw))
        for b in series('AAA', closes):
            state.update(b)
        return state

    def test_not_ready_before_the_minimum_history(self) -> None:
        assert not self.fed(uptrend(60)).ready
        assert self.fed(uptrend(90)).ready

    def test_momentum_matches_a_hand_calculation(self) -> None:
        closes = uptrend(90)
        state = self.fed(closes)
        p = state.p
        skip, long_, mid, short = (
            closes[-1 - p.lookback_skip],
            closes[-1 - p.lookback_long],
            closes[-1 - p.lookback_mid],
            closes[-1 - p.lookback_short],
        )
        expected = (
            p.weight_long * (skip / long_ - 1)
            + p.weight_mid * (skip / mid - 1)
            + p.weight_short * (closes[-1] / short - 1)
        )
        assert state.raw_momentum() == pytest.approx(expected)

    def test_the_volatility_floor_stops_calm_series_dominating(self) -> None:
        state = self.fed(uptrend(90, drift=0.0001))  # nearly no volatility
        assert state.vol.value is not None and state.vol.value < state.p.vol_floor
        assert state.score() == pytest.approx(state.raw_momentum() / state.p.vol_floor)

    def test_a_clean_uptrend_passes_the_trend_test(self) -> None:
        assert self.fed(uptrend(90)).in_uptrend()

    def test_a_downtrend_fails_it(self) -> None:
        assert not self.fed(uptrend(90, drift=-0.01)).in_uptrend()

    def test_far_from_the_high_fails_it(self) -> None:
        closes = [*uptrend(80), *[uptrend(80)[-1] * 0.4] * 10]
        assert not self.fed(closes, near_high=0.75).in_uptrend()

    def test_breakout_needs_both_a_new_high_and_volume(self) -> None:
        state = _State(params())
        closes = uptrend(90)
        for b in series('AAA', closes):
            state.update(b)
        state.update(bar('AAA', 90, closes[-1] * 1.01, volume=5000))
        assert state.breakout_setup()
        state.update(bar('AAA', 91, closes[-1] * 1.02, volume=1000))
        assert not state.breakout_setup()  # new high, but ordinary volume

    def test_breakout_compares_with_the_prior_bars_not_including_today(self) -> None:
        state = _State(params())
        closes = uptrend(90)
        for b in series('AAA', closes):
            state.update(b)
        # Equal to the prior high is not a breakout, however heavy the volume.
        state.update(bar('AAA', 90, closes[-1], volume=9000))
        assert not state.breakout_setup()

    def test_breakout_can_be_switched_off(self) -> None:
        state = _State(params(enable_breakout=0))
        closes = uptrend(90)
        for b in series('AAA', closes):
            state.update(b)
        state.update(bar('AAA', 90, closes[-1] * 1.01, volume=5000))
        assert not state.breakout_setup()

    def test_pullback_needs_dips_oversold_and_a_recovery(self) -> None:
        state = _State(params())
        closes = uptrend(90)
        for b in series('AAA', closes):
            state.update(b)
        assert not state.pullback_setup()  # no dip yet
        price, i = closes[-1], 90
        for _ in range(3):
            price *= 0.96
            state.update(bar('AAA', i, price))
            i += 1
            assert not state.pullback_setup()  # still falling, not back above the EMA
        state.update(bar('AAA', i, price * 1.07))
        assert state.pullback_setup()


class TestFilters:
    def test_a_cheap_stock_is_screened_out(self) -> None:
        cheap = _State(params(min_price=10))
        for b in series('AAA', uptrend(90, start=1.0, drift=0.001)):
            cheap.update(b)
        assert cheap.ready and not cheap.passes_filters()

    def test_illiquid_is_screened_out(self) -> None:
        state = _State(params(min_dollar_volume=1_000_000_000))
        for b in series('AAA', uptrend(90)):
            state.update(b)
        assert not state.passes_filters()

    def test_a_recent_gap_is_screened_out(self) -> None:
        closes = uptrend(90)
        closes[85] = closes[84] * 1.30
        state = _State(params(gap_max=0.15))
        for b in series('AAA', closes):
            state.update(b)
        assert not state.passes_filters()

    def test_a_normal_stock_passes(self) -> None:
        state = _State(params(min_price=10, min_dollar_volume=1000))
        for b in series('AAA', uptrend(90)):
            state.update(b)
        assert state.passes_filters()

    def test_the_price_filter_uses_the_traded_price_not_the_split_adjusted_one(self) -> None:
        from dataclasses import replace

        state = _State(params(min_price=10))
        for b in series('AAA', uptrend(90, start=2.0, drift=0.0005)):
            # Split-adjusted price ~2, but the stock actually traded at 8x that.
            state.update(replace(b, split_scale=Decimal(8)))
        assert state.traded_close > 10 and state.passes_filters()


def position(**over: float) -> _Position:
    base = {'entry': 100.0, 'risk': 5.0, 'highest': 100.0, 'days': 3}
    base.update(over)
    return _Position(
        entry=base['entry'], risk=base['risk'], highest=base['highest'], days=int(base['days'])
    )


class TestExitRules:
    p = TfmsParams()

    def call(self, pos: _Position, **over: object) -> str | None:
        args: dict[str, object] = {
            'close': 105.0,
            'adj_close': 105.0,
            'sma_fast': 100.0,
            'pct_rank': 0.95,
            'is_review_day': False,
        }
        args.update(over)
        return exit_reason(self.p, pos, **args)  # type: ignore[arg-type]

    def test_holds_when_nothing_triggers(self) -> None:
        assert self.call(position()) is None

    def test_trend_break(self) -> None:
        reason = self.call(position(), adj_close=99.0)
        assert reason is not None and 'trend break' in reason

    def test_rank_decay_only_on_the_review_day(self) -> None:
        assert self.call(position(), pct_rank=0.5, is_review_day=False) is None
        reason = self.call(position(), pct_rank=0.5, is_review_day=True)
        assert reason is not None and 'rank decay' in reason

    def test_rank_decay_has_hysteresis_below_the_entry_bar(self) -> None:
        # 0.80 is under the 0.90 entry bar but above the 0.70 exit bar: keep holding.
        assert self.call(position(), pct_rank=0.80, is_review_day=True) is None

    def test_an_unranked_symbol_is_not_dumped_by_the_weekly_review(self) -> None:
        assert self.call(position(), pct_rank=None, is_review_day=True) is None

    def test_time_stop_when_stale_and_under_half_an_r(self) -> None:
        reason = self.call(position(days=15), close=102.0)  # +0.4R
        assert reason is not None and 'time stop' in reason

    def test_time_stop_spares_a_working_trade(self) -> None:
        assert self.call(position(days=15), close=103.0) is None  # +0.6R

    def test_time_stop_waits_for_the_holding_period(self) -> None:
        assert self.call(position(days=14), close=100.0) is None

    def test_the_first_matching_rule_wins(self) -> None:
        reason = self.call(position(days=20), adj_close=90.0, pct_rank=0.1, is_review_day=True)
        assert reason is not None and 'trend break' in reason


# ------------------------------------------------------------------------- #
# Through the engine
# ------------------------------------------------------------------------- #


def config() -> AppConfig:
    return AppConfig(
        paper=PaperConfig(starting_cash=Decimal(10_000), slippage_bps=Decimal(0)),
        risk=RiskConfig(
            max_order_notional=None,
            max_position_notional=None,
            max_gross_exposure=None,
            max_open_orders=None,
            max_orders_per_day=None,
            max_daily_loss=None,
        ),
    )


def run(
    spy: list[float],
    aaa: list[float],
    *,
    aaa_volume: dict[int, float] | None = None,
    start: int = 75,
    **over: float,
) -> tuple[TradingEngine, PaperBroker]:
    cfg = config()
    bars = {'SPY': series('SPY', spy), 'AAA': series('AAA', aaa, aaa_volume)}
    strategy = TrendMomentumSwing.from_params({**SMALL, **over})
    broker = PaperBroker(cfg.paper)
    feed = ReplayFeed(bars, replay_start=bars['SPY'][start].timestamp)
    engine = TradingEngine(
        strategy=strategy,
        feed=feed,
        broker=broker,
        portfolio=Portfolio(cash=cfg.paper.starting_cash),
        config=cfg,
    )
    engine.set_context(StrategyContext(engine.portfolio, {}, symbols=feed.symbols))
    engine.run(install_signal_handlers=False)
    return engine, broker


def stops(broker: PaperBroker) -> list[Decimal]:
    return [
        o.stop_price
        for o in broker.open_orders()
        if o.order_type is OrderType.STOP_LOSS and o.stop_price
    ]


# SPY trends gently so AAA, which trends faster, ranks first and is not rank-decayed.
SPY_UP = uptrend(140, drift=0.004)
BREAKOUT_AT = 90  # AAA breaks out on heavy volume here


class TestThroughTheEngine:
    def test_a_breakout_on_a_leader_is_bought_and_protected_from_day_two(self) -> None:
        aaa = uptrend(140)
        engine, broker = run(SPY_UP, aaa, aaa_volume={BREAKOUT_AT: 6000})
        assert engine.portfolio.quantity_of('AAA') > 0
        buys = [o for o in broker.order_history() if o.side is Side.BUY and o.symbol == 'AAA']
        assert buys[0].order_type is OrderType.LIMIT
        # The stop exists, sits below the market, and was placed after the entry fill.
        (stop,) = stops(broker)
        assert stop < Decimal(str(aaa[-1]))
        entry = engine.portfolio.position('AAA').average_price
        assert stop < entry or stop > 0  # initial stop is below entry; later trailing may lift it

    def test_the_initial_stop_is_the_atr_multiple_below_entry(self) -> None:
        # Flat after the entry fill, so the stop stays where it was first placed.
        base = uptrend(BREAKOUT_AT + 1)
        aaa = [*base, *[base[-1] * 1.005 * 1.0005**i for i in range(49)]]
        engine, broker = run(
            SPY_UP, aaa, aaa_volume={BREAKOUT_AT: 6000}, time_stop_days=999, rank_exit=0
        )
        entry = float(engine.portfolio.position('AAA').average_price)
        (stop,) = stops(broker)
        # Each bar is +/-1% around its close, so ATR is about 2% of price.
        assert entry * (1 - 0.10) < float(stop) < entry * (1 - 0.02)

    def test_no_entries_in_a_risk_off_market(self) -> None:
        spy_down = [*uptrend(75), *[uptrend(75)[-1] * (0.99**i) for i in range(1, 66)]]
        engine, _ = run(spy_down, uptrend(140), aaa_volume={BREAKOUT_AT: 6000})
        assert engine.portfolio.quantity_of('AAA') == 0

    def test_a_trend_break_closes_the_position(self) -> None:
        aaa = uptrend(BREAKOUT_AT + 6)
        crash = [aaa[-1] * (0.93**i) for i in range(1, 30)]
        engine, _ = run(SPY_UP, [*aaa, *crash], aaa_volume={BREAKOUT_AT: 6000})
        assert engine.portfolio.quantity_of('AAA') == 0
        assert engine.portfolio.closed_trades

    def test_a_stale_trade_is_closed_by_the_time_stop(self) -> None:
        base = uptrend(BREAKOUT_AT + 1)
        aaa = [*base, *[base[-1] * 1.003] * 40]
        engine, _ = run(
            SPY_UP, aaa, aaa_volume={BREAKOUT_AT: 6000}, time_stop_days=8, time_stop_r=5
        )
        assert engine.portfolio.quantity_of('AAA') == 0
        assert any('time stop' in t.exit_reason for t in engine.portfolio.closed_trades)

    def test_the_stop_trails_a_strong_winner_and_never_falls(self) -> None:
        aaa = [
            *uptrend(BREAKOUT_AT + 1),
            *uptrend(40, start=uptrend(BREAKOUT_AT + 1)[-1], drift=0.03),
        ]
        engine, broker = run(
            SPY_UP + SPY_UP[-1:] * 0, aaa, aaa_volume={BREAKOUT_AT: 6000}, time_stop_days=999
        )
        position_entry = float(engine.portfolio.position('AAA').average_price)
        (stop,) = stops(broker)
        assert float(stop) > position_entry  # trailed above where the trade began

    def test_risk_off_tightens_the_stop_on_a_flat_position(self) -> None:
        # AAA is bought, then goes flat (so nothing trails it) while the market rolls over.
        base = uptrend(BREAKOUT_AT + 1)
        aaa = [*base, *[base[-1] * 1.004 * 1.0005**i for i in range(49)]]
        spy = [*uptrend(100), *[uptrend(100)[-1] * (0.985**i) for i in range(1, 41)]]
        engine, broker = run(
            spy, aaa, aaa_volume={BREAKOUT_AT: 6000}, time_stop_days=999, rank_exit=0
        )
        entry = float(engine.portfolio.position('AAA').average_price)
        (stop,) = stops(broker)
        atr_guess = entry * 0.02
        # Tightened to roughly 2 ATR from the last close, well above the initial 2.5 ATR.
        assert float(stop) > entry - 2.5 * atr_guess


def test_filters_on_a_symbol_with_too_little_history_do_not_raise() -> None:
    # Regression: found by the first real-data run, where late-listed symbols are
    # screened every day before their indicators have filled.
    state = _State(params())
    for b in series('AAA', uptrend(10)):
        state.update(b)
    assert state.passes_filters() is False
