"""Performance metrics, benchmark alignment and the comparison report."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import ClassVar

import pytest

from conftest import make_series
from wbtrader.core.models import BacktestStats
from wbtrader.trading import metrics
from wbtrader.trading.backtest import run_backtest
from wbtrader.trading.comparison import (
    BLEND_NAME,
    EQUITY_NAME,
    build_comparison,
    format_comparison,
)

START = datetime(2020, 1, 1, tzinfo=UTC)


def days(count: int, step: int = 1) -> list[datetime]:
    return [START + timedelta(days=step * i) for i in range(count)]


class TestReturnsAndSummary:
    def test_returns(self) -> None:
        assert metrics.returns([100.0, 110.0, 99.0]) == pytest.approx([0.10, -0.10])

    def test_a_non_positive_base_gives_a_zero_return_not_a_crash(self) -> None:
        assert metrics.returns([0.0, 5.0, 10.0]) == pytest.approx([0.0, 1.0])

    def test_cagr_uses_the_calendar_span(self) -> None:
        stamps = [START, START + timedelta(days=365), START + timedelta(days=730)]
        stats = metrics.summarise([100.0, 120.0, 200.0], stamps)
        years = 730 / 365.25
        assert stats.total_return_pct == pytest.approx(100.0)
        assert stats.cagr_pct == pytest.approx((2.0 ** (1 / years) - 1) * 100)

    def test_steady_growth_has_zero_volatility_and_sharpe(self) -> None:
        values = [100.0 * 1.01**i for i in range(30)]
        stats = metrics.summarise(values, days(30))
        assert stats.volatility_pct == pytest.approx(0.0, abs=1e-9)
        assert stats.sharpe == 0.0  # no variance: report zero, not infinity

    def test_sharpe_subtracts_the_risk_free_rate(self) -> None:
        values = [100.0]
        for r in [0.02, -0.01] * 10:
            values.append(values[-1] * (1 + r))
        base = metrics.summarise(values, days(len(values)))
        with_rf = metrics.summarise(values, days(len(values)), risk_free=[0.001] * 20)
        assert with_rf.sharpe < base.sharpe

    def test_sortino_penalises_only_downside(self) -> None:
        rets = [0.02, -0.01, 0.03, -0.02]
        values = [100.0]
        for r in rets:
            values.append(values[-1] * (1 + r))
        stats = metrics.summarise(values, days(5))
        downside = math.sqrt((0.01**2 + 0.02**2) / 4)
        expected = (sum(rets) / 4) / downside * math.sqrt(252)
        assert stats.sortino == pytest.approx(expected, rel=1e-6)

    def test_a_series_too_short_to_measure_is_all_zero(self) -> None:
        stats = metrics.summarise([100.0], [START])
        assert stats.observations == 0 and stats.cagr_pct == 0.0


class TestDrawdown:
    def test_depth_and_recovery_time(self) -> None:
        values = [100.0, 120.0, 90.0, 100.0, 130.0]
        depth, length = metrics.max_drawdown(values, days(5))
        assert depth == pytest.approx(0.25)  # 120 -> 90
        assert length == 3  # peak on day 1, regained on day 4

    def test_a_drawdown_that_never_recovers_runs_to_the_end(self) -> None:
        depth, length = metrics.max_drawdown([100.0, 120.0, 90.0, 95.0], days(4))
        assert depth == pytest.approx(0.25) and length == 2

    def test_calmar_is_cagr_over_drawdown(self) -> None:
        stamps = [START, START + timedelta(days=365), START + timedelta(days=730)]
        stats = metrics.summarise([100.0, 80.0, 144.0], stamps)
        assert stats.calmar == pytest.approx(
            (stats.cagr_pct / 100) / (stats.max_drawdown_pct / 100)
        )


class TestAlignmentAndRiskFree:
    series: ClassVar[list[tuple[datetime, float]]] = [
        (START + timedelta(days=i * 2), 10.0 + i) for i in range(4)
    ]  # days 0, 2, 4, 6

    def test_carries_the_last_value_forward(self) -> None:
        assert metrics.align(self.series, [days(7)[i] for i in (0, 1, 2, 5, 6)]) == [
            10.0,
            10.0,
            11.0,
            12.0,
            13.0,
        ]

    def test_dates_before_the_series_take_its_first_value(self) -> None:
        early = START - timedelta(days=10)
        assert metrics.align(self.series, [early]) == [10.0]

    def test_an_empty_series_gives_nans(self) -> None:
        assert all(math.isnan(v) for v in metrics.align([], days(3)))

    def test_yields_become_per_period_rates(self) -> None:
        rates = metrics.risk_free_per_period([(START, 5.0)], days(3), 252.0)
        assert rates == pytest.approx([0.05 / 252] * 3)

    def test_negative_yields_are_floored_at_zero_and_no_series_means_zero(self) -> None:
        assert metrics.risk_free_per_period([(START, -0.5)], days(2), 252.0) == [0.0, 0.0]
        assert metrics.risk_free_per_period([], days(2), 252.0) == [0.0, 0.0]


class TestRelativeMeasures:
    def test_a_levered_copy_has_beta_two_and_correlation_one(self) -> None:
        bench = [0.01, -0.02, 0.015, 0.005, -0.01]
        beta, corr = metrics.beta_and_correlation([2 * r for r in bench], bench)
        assert beta == pytest.approx(2.0) and corr == pytest.approx(1.0)

    def test_no_variance_gives_zeros(self) -> None:
        assert metrics.beta_and_correlation([0.01, 0.01], [0.0, 0.0]) == (0.0, 0.0)

    def test_blend_is_a_constant_mix(self) -> None:
        a = [100.0, 110.0, 121.0]  # +10% each period
        b = [100.0, 100.0, 100.0]  # flat
        assert metrics.blend(a, b, 0.6) == pytest.approx([100.0, 106.0, 112.36])

    def test_yearly_returns(self) -> None:
        stamps = [
            datetime(2020, 6, 1, tzinfo=UTC),
            datetime(2020, 12, 31, tzinfo=UTC),
            datetime(2021, 6, 1, tzinfo=UTC),
            datetime(2021, 12, 31, tzinfo=UTC),
        ]
        got = metrics.yearly_returns([100.0, 110.0, 99.0, 121.0], stamps)
        assert got[2020] == pytest.approx(10.0)
        assert got[2021] == pytest.approx(10.0)  # 110 -> 121

    def test_window_is_inclusive(self) -> None:
        stamps = days(10)
        values = [float(i) for i in range(10)]
        picked, kept = metrics.window(values, stamps, date(2020, 1, 3), date(2020, 1, 5))
        assert picked == [2.0, 3.0, 4.0] and len(kept) == 3

    def test_exposure_and_turnover(self) -> None:
        assert metrics.average_exposure_pct([50.0, 100.0], [100.0, 100.0]) == pytest.approx(75.0)
        stamps = [START, START + timedelta(days=365)]
        # $20,000 traded on $10,000 average equity over one year is 2x turnover.
        assert metrics.annual_turnover(20_000.0, [10_000.0, 10_000.0], stamps) == pytest.approx(
            2.0, rel=0.01
        )


def fake_stats(n: int = 200, drift: float = 0.001) -> BacktestStats:
    stamps = days(n)
    equity = [(s, Decimal(str(10_000 * (1 + drift) ** i))) for i, s in enumerate(stamps)]
    exposure = [(s, value / 2) for s, value in equity]
    return BacktestStats(
        starting_equity=Decimal(10_000),
        ending_equity=equity[-1][1],
        equity_curve=equity,
        exposure_curve=exposure,
    )


def bench(
    n: int = 200, drift: float = 0.0005, start: float = 100.0
) -> list[tuple[datetime, float]]:
    return [(s, start * (1 + drift) ** i) for i, s in enumerate(days(n))]


class TestComparison:
    def test_strategy_and_benchmark_columns(self) -> None:
        c = build_comparison(fake_stats(), {'SPY': bench(), 'IEF': bench(drift=0.0001)})
        assert list(c.columns) == [EQUITY_NAME, 'SPY', BLEND_NAME]  # IEF only inside the blend
        assert c.columns[EQUITY_NAME].cagr_pct > c.columns['SPY'].cagr_pct
        assert c.exposure_pct == pytest.approx(50.0)

    def test_a_missing_risk_free_series_is_noted_and_a_given_one_is_used(self) -> None:
        none = build_comparison(fake_stats(), {'SPY': bench()})
        assert not none.risk_free_used and any('risk-free' in n for n in none.notes)
        given = build_comparison(
            fake_stats(), {'SPY': bench()}, risk_free_yields_pct=[(START, 4.0)]
        )
        assert given.risk_free_used

    def test_sub_periods_need_enough_data(self) -> None:
        short = build_comparison(fake_stats(n=30), {'SPY': bench(30)})
        assert short.periods == []
        long = build_comparison(fake_stats(n=200), {'SPY': bench(200)})
        assert len(long.periods) == 1 and long.periods[0].label.startswith('2020-01-01')

    def test_a_missing_primary_benchmark_is_noted_not_fatal(self) -> None:
        c = build_comparison(fake_stats(), {'SPY': []})
        assert c.periods == [] and any('SPY' in n for n in c.notes)

    def test_an_empty_backtest_gives_an_empty_comparison(self) -> None:
        c = build_comparison(BacktestStats(), {'SPY': bench()})
        assert list(c.columns) == [EQUITY_NAME] and c.columns[EQUITY_NAME].observations == 0

    def test_the_report_renders_the_main_sections(self) -> None:
        text = format_comparison(
            build_comparison(
                fake_stats(),
                {'SPY': bench(), 'IEF': bench(drift=0.0001)},
                risk_free_yields_pct=[(START, 4.0)],
            )
        )
        for needle in (
            'Performance vs benchmarks',
            'CAGR %',
            'Sharpe (rf-adjusted)',
            'Longest drawdown',
            'Beta to SPY',
            'Sub-periods',
            'Return by calendar year',
            '2020',
        ):
            assert needle in text


def test_a_backtest_records_exposure_alongside_equity() -> None:
    from wbtrader.core.config import AppConfig, DataConfig, PaperConfig, RiskConfig
    from wbtrader.strategy.sma_crossover import SmaCrossoverStrategy

    saw = [100.0 + 20.0 * ((i // 15) % 2) + (i % 5) for i in range(120)]
    cfg = AppConfig(
        paper=PaperConfig(starting_cash=Decimal(100_000), slippage_bps=Decimal(0)),
        data=DataConfig(warmup_bars=5),
        risk=RiskConfig(
            max_order_notional=None,
            max_position_notional=None,
            max_gross_exposure=None,
            max_open_orders=None,
            max_orders_per_day=None,
            max_daily_loss=None,
        ),
    )
    stats = run_backtest(
        SmaCrossoverStrategy(fast_period=3, slow_period=8), {'TEST': make_series(saw)}, cfg
    )
    assert len(stats.exposure_curve) == len(stats.equity_curve) > 0
    assert any(value > 0 for _, value in stats.exposure_curve)
