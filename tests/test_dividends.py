"""Rich bars, split-adjusted view, and crediting dividends to holders."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from conftest import make_bar
from wbtrader.broker.paper_broker import PaperBroker
from wbtrader.core.config import AppConfig, DataConfig, PaperConfig, RiskConfig
from wbtrader.core.enums import Side, SignalAction, Timespan
from wbtrader.core.models import Bar, Fill, Signal
from wbtrader.data.adjust import PriceView, apply_view
from wbtrader.data.records import CorporateEvent
from wbtrader.strategy.base import Strategy, StrategyContext
from wbtrader.trading.backtest import ReplayFeed, format_stats, run_backtest
from wbtrader.trading.engine import TradingEngine
from wbtrader.trading.portfolio import Portfolio
from wbtrader.trading.report import build_rows

BASE = datetime(2024, 1, 1, tzinfo=UTC)


def D(value: str | float | int) -> Decimal:
    return Decimal(str(value))


def day(i: int) -> datetime:
    return BASE + timedelta(days=i)


def traded(i: int, close: str) -> Bar:
    price = D(close)
    return Bar('AAA', day(i), price, price, price, price, D(1000), Timespan.D)


def event(i: int, value: str) -> CorporateEvent:
    return CorporateEvent(day(i), D(value))


class TestBarProperties:
    def test_defaults_are_neutral(self) -> None:
        bar = make_bar(100)
        assert bar.adj_factor == 1 and bar.split_scale == 1 and bar.dividend == 0
        assert bar.adj_close == bar.close == bar.traded_close

    def test_adjusted_and_traded_prices(self) -> None:
        bar = replace(make_bar(50), adj_factor=D('0.98'), split_scale=D(2), volume=D(2000))
        assert bar.adj_close == D('49.00')
        assert bar.traded_close == D(100)
        assert bar.dollar_volume == D(100_000)


# As traded: 100, 100, then a 2-for-1 split on day 2 (52, 50), and a $1 dividend ex day 3.
TRADED = [traded(0, '100'), traded(1, '100'), traded(2, '52'), traded(3, '50')]
SPLITS = [event(2, '2')]
DIVIDENDS = [event(3, '1')]


class TestRichSplitAdjustedView:
    def test_bars_carry_the_adjustment_fields(self) -> None:
        got = apply_view(TRADED, SPLITS, DIVIDENDS, PriceView.SPLIT_ADJUSTED)
        assert [b.close for b in got] == [D(50), D(50), D(52), D(50)]
        assert [b.split_scale for b in got] == [2, 2, 1, 1]
        assert got[0].traded_close == D(100)
        assert [b.dividend for b in got] == [0, 0, 0, 1]
        assert got[3].adj_factor == 1  # the ex-date bar itself is not adjusted
        assert got[2].adj_factor == D(51) / D(52)

    def test_adj_close_matches_the_total_return_view(self) -> None:
        rich = apply_view(TRADED, SPLITS, DIVIDENDS, PriceView.SPLIT_ADJUSTED)
        total = apply_view(TRADED, SPLITS, DIVIDENDS, PriceView.TOTAL_RETURN)
        for a, b in zip(rich, total, strict=True):
            assert abs(a.adj_close - b.close) < D('0.0001')

    def test_total_return_bars_carry_no_adjustment_so_nothing_is_counted_twice(self) -> None:
        got = apply_view(TRADED, SPLITS, DIVIDENDS, PriceView.TOTAL_RETURN)
        assert all(b.adj_factor == 1 and b.dividend == 0 for b in got)

    def test_a_dividend_before_a_split_is_expressed_in_post_split_units(self) -> None:
        got = apply_view(TRADED, SPLITS, [event(1, '1')], PriceView.SPLIT_ADJUSTED)
        assert got[1].dividend == D('0.5')

    def test_a_dividend_on_a_non_trading_day_lands_on_the_next_bar(self) -> None:
        bars = [traded(0, '10'), traded(2, '10')]
        got = apply_view(bars, [], [event(1, '0.2')], PriceView.SPLIT_ADJUSTED)
        assert [b.dividend for b in got] == [0, D('0.2')]

    def test_a_dividend_after_the_last_bar_is_dropped(self) -> None:
        got = apply_view([traded(0, '10')], [], [event(5, '0.2')], PriceView.SPLIT_ADJUSTED)
        assert got[0].dividend == 0


class TestPortfolioDividends:
    def held(self, quantity: str = '10', price: str = '100') -> Portfolio:
        portfolio = Portfolio(cash=D(10_000))
        fill = Fill('b', 'AAA', Side.BUY, D(quantity), D(price), day(0))
        portfolio.apply_fill(fill)
        return portfolio

    def test_a_long_receives_cash(self) -> None:
        portfolio = self.held()
        cash = portfolio.cash
        assert portfolio.credit_dividend('AAA', D('0.5')) == D(5)
        assert portfolio.cash == cash + 5
        assert portfolio.total_dividends == 5
        assert portfolio.position('AAA').dividends == 5

    def test_flat_or_unknown_symbols_receive_nothing(self) -> None:
        portfolio = self.held()
        assert portfolio.credit_dividend('ZZZ', D(1)) == 0
        portfolio.apply_fill(Fill('s', 'AAA', Side.SELL, D(10), D(100), day(1)))
        assert portfolio.credit_dividend('AAA', D(1)) == 0

    def test_a_short_pays(self) -> None:
        portfolio = Portfolio(cash=D(10_000))
        portfolio.apply_fill(Fill('s', 'AAA', Side.SELL, D(10), D(100), day(0)))
        assert portfolio.credit_dividend('AAA', D('0.5')) == D(-5)

    def test_closed_trade_carries_the_dividends_and_they_decide_a_win(self) -> None:
        portfolio = self.held()
        portfolio.credit_dividend('AAA', D('1'))  # +10
        portfolio.apply_fill(Fill('s', 'AAA', Side.SELL, D(10), D('99.5'), day(5)))  # -5 on price
        trade = portfolio.closed_trades[0]
        assert trade.profit == D(-5) and trade.dividends == D(10)
        assert trade.is_win and trade.net_profit == D(5)
        assert portfolio.position('AAA').dividends == 0

    def test_a_partial_close_splits_dividends_pro_rata(self) -> None:
        portfolio = self.held()
        portfolio.credit_dividend('AAA', D('1'))  # +10 over 10 shares
        portfolio.apply_fill(Fill('s', 'AAA', Side.SELL, D(4), D(100), day(5)))
        assert portfolio.closed_trades[0].dividends == D(4)
        assert portfolio.position('AAA').dividends == D(6)


class TestPaperBrokerDividends:
    def test_broker_books_dividends_before_the_bar_fills(self) -> None:
        broker = PaperBroker(PaperConfig(starting_cash=D(10_000), slippage_bps=D(0)))
        from wbtrader.core.models import OrderRequest

        broker.submit(OrderRequest('b', 'AAA', Side.BUY, D(10)))
        broker.on_bar(make_bar(100, symbol='AAA', index=0))
        cash_after_buy = broker.portfolio.cash
        # An ex-date bar for a position already held pays; the fill-bar itself did not.
        broker.on_bar(replace(make_bar(100, symbol='AAA', index=1), dividend=D('0.5')))
        assert broker.portfolio.cash == cash_after_buy + 5


class Scripted(Strategy):
    name = 'scripted'

    def __init__(self, script: Mapping[int, Sequence[Signal]]) -> None:
        super().__init__()
        self._script = script
        self._index = -1

    def on_bars(self, bars: Mapping[str, Bar], ctx: StrategyContext) -> list[Signal]:
        self._index += 1
        return list(self._script.get(self._index, ()))


def config() -> AppConfig:
    return AppConfig(
        paper=PaperConfig(starting_cash=D(10_000), slippage_bps=D(0)),
        risk=RiskConfig(
            max_order_notional=None,
            max_position_notional=None,
            max_gross_exposure=None,
            max_open_orders=None,
            max_orders_per_day=None,
            max_daily_loss=None,
        ),
    )


def flat_series(dividends: Mapping[int, str], count: int = 8) -> list[Bar]:
    bars = []
    for i in range(count):
        bar = make_bar(100, symbol='AAA', index=i)
        if i in dividends:
            bar = replace(bar, dividend=D(dividends[i]))
        bars.append(bar)
    return bars


ENTER = Signal(symbol='AAA', action=SignalAction.ENTER_LONG, target_quantity=D(10))
EXIT = Signal(symbol='AAA', action=SignalAction.EXIT)


def run(script: Mapping[int, Sequence[Signal]], bars: list[Bar]) -> TradingEngine:
    cfg = config()
    feed = ReplayFeed({'AAA': bars}, 0)
    engine = TradingEngine(
        strategy=Scripted(script),
        feed=feed,
        broker=PaperBroker(cfg.paper),
        portfolio=Portfolio(cash=cfg.paper.starting_cash),
        config=cfg,
    )
    engine.set_context(StrategyContext(engine.portfolio, {}, symbols=feed.symbols))
    engine.run(install_signal_handlers=False)
    return engine


class TestEngineDividends:
    def test_only_holders_going_into_the_ex_date_are_paid(self) -> None:
        # Signal bar 0, buy fills at bar 1's open. A dividend ex on bar 1 is missed;
        # one on bar 3 is earned; the sell signalled on bar 4 fills on bar 5's open,
        # so a dividend ex on bar 5 is still earned.
        bars = flat_series({1: '0.5', 3: '0.5', 5: '0.5', 6: '0.5'})
        engine = run({0: [ENTER], 4: [EXIT]}, bars)
        assert engine.portfolio.total_dividends == D(10)  # bars 3 and 5, 10 shares x 0.5
        assert engine.portfolio.quantity_of('AAA') == 0
        assert engine.portfolio.cash == D(10_000) + 10

    def test_closed_trade_and_report_include_the_dividends(self) -> None:
        from wbtrader.core.models import BacktestStats

        engine = run({0: [ENTER], 4: [EXIT]}, flat_series({3: '1', 5: '1'}))
        trade = engine.portfolio.closed_trades[0]
        assert trade.profit == 0 and trade.dividends == D(20)
        stats = BacktestStats(trades=list(engine.portfolio.closed_trades))
        row = build_rows(stats)[0]
        assert row.dividends == D(20) and row.net_pnl == D(20)
        assert row.as_record()['dividends'] == 20.0

    def test_backtest_reports_dividend_income_and_grows_equity(self) -> None:
        # A flat-price ETF that only pays dividends, like a T-bill fund.
        bars = flat_series({3: '0.4', 6: '0.4'}, count=12)
        cfg = config().model_copy(update={'data': DataConfig(warmup_bars=1)})
        stats = run_backtest(Scripted({0: [ENTER]}), {'AAA': bars}, cfg)
        assert stats.total_dividends == D(8)
        assert stats.ending_equity == D(10_000) + 8
        assert 'Dividends received' in format_stats(stats)

    def test_no_dividends_means_nothing_changes(self) -> None:
        engine = run({0: [ENTER], 4: [EXIT]}, flat_series({}))
        assert engine.portfolio.total_dividends == 0
