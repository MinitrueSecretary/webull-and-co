"""Judging a backtest against benchmarks, sub-periods and years.

Assembles :mod:`wbtrader.trading.metrics` into the comparison the strategy
design asks for: the strategy next to SPY buy-and-hold and a 60/40 SPY/IEF mix,
risk-adjusted with a risk-free rate, split by sub-period and by year, plus
exposure, turnover and sensitivity to the market.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date

from wbtrader.core.models import BacktestStats
from wbtrader.trading import metrics
from wbtrader.trading.metrics import Series, Stats

EQUITY_NAME = 'Strategy'
BLEND_NAME = '60/40'


@dataclass(slots=True)
class PeriodResult:
    """Strategy and primary-benchmark statistics over one sub-period.

    Attributes:
        label: Human-readable range.
        strategy: Strategy statistics.
        benchmark: Primary-benchmark statistics over the same days.
    """

    label: str
    strategy: Stats
    benchmark: Stats


@dataclass(slots=True)
class Comparison:
    """Everything the comparison report shows.

    Attributes:
        columns: Statistics per series, strategy first.
        exposure_pct: Average share of equity invested.
        turnover: Annual turnover as a multiple of average equity.
        beta: Sensitivity to the primary benchmark.
        correlation: Correlation with the primary benchmark.
        periods: Results per sub-period that has enough data.
        yearly: Return per calendar year for each series, in percent.
        risk_free_used: Whether a risk-free series was applied.
        notes: Caveats worth printing.
    """

    columns: dict[str, Stats]
    exposure_pct: float = 0.0
    turnover: float = 0.0
    beta: float = 0.0
    correlation: float = 0.0
    periods: list[PeriodResult] = field(default_factory=list)
    yearly: dict[str, dict[int, float]] = field(default_factory=dict)
    risk_free_used: bool = False
    notes: list[str] = field(default_factory=list)


def build_comparison(
    stats: BacktestStats,
    benchmarks: Mapping[str, Series],
    *,
    risk_free_yields_pct: Series | None = None,
    primary: str = 'SPY',
    periods_per_year: float = 252.0,
    windows: Sequence[tuple[date, date]] = metrics.DEFAULT_WINDOWS,
) -> Comparison:
    """Compare a backtest with benchmarks.

    Args:
        stats: The backtest result, with its equity and exposure curves.
        benchmarks: Total-return level series by name. If both ``SPY`` and ``IEF``
            are present a 60/40 mix is added.
        risk_free_yields_pct: Annual risk-free yields in percent (for example
            ``^IRX``), or ``None`` to use zero.
        primary: Benchmark used for beta, correlation and the sub-period table.
        periods_per_year: Observations per year.
        windows: Sub-periods to report.

    Returns:
        The comparison. Empty-curve backtests yield an empty comparison.
    """
    equity = metrics.to_series(stats.equity_curve)
    if len(equity) < 2:
        return Comparison(columns={EQUITY_NAME: metrics.summarise([], [])})

    stamps = [stamp for stamp, _ in equity]
    levels = [value for _, value in equity]
    notes: list[str] = []

    aligned: dict[str, list[float]] = {}
    for name, series in benchmarks.items():
        if series:
            aligned[name] = metrics.align(series, stamps)
    if 'SPY' in aligned and 'IEF' in aligned:
        aligned[BLEND_NAME] = metrics.blend(aligned['SPY'], aligned['IEF'], 0.6)
        aligned.pop('IEF')  # shown only as part of the blend
    for name in benchmarks:
        if name not in aligned and name != 'IEF':
            notes.append(f'No {name} data for the benchmark column.')

    rf = None
    if risk_free_yields_pct:
        rf = metrics.risk_free_per_period(risk_free_yields_pct, stamps[1:], periods_per_year)
    else:
        notes.append('No risk-free series: Sharpe and Sortino use a zero rate.')

    columns = {
        EQUITY_NAME: metrics.summarise(
            levels, stamps, periods_per_year=periods_per_year, risk_free=rf
        )
    }
    for name, values in aligned.items():
        columns[name] = metrics.summarise(
            values, stamps, periods_per_year=periods_per_year, risk_free=rf
        )

    comparison = Comparison(columns=columns, risk_free_used=rf is not None, notes=notes)

    exposure = [float(value) for _, value in stats.exposure_curve]
    comparison.exposure_pct = metrics.average_exposure_pct(exposure, levels)
    traded = sum(float(t.quantity * (t.entry_price + t.exit_price)) for t in stats.trades)
    comparison.turnover = metrics.annual_turnover(traded, levels, stamps)

    if primary in aligned:
        comparison.beta, comparison.correlation = metrics.beta_and_correlation(
            metrics.returns(levels), metrics.returns(aligned[primary])
        )
        for start, end in windows:
            sub_levels, sub_stamps = metrics.window(levels, stamps, start, end)
            if len(sub_levels) < metrics.MIN_WINDOW_POINTS:
                continue
            sub_bench, _ = metrics.window(aligned[primary], stamps, start, end)
            label = f'{sub_stamps[0]:%Y-%m-%d} to {sub_stamps[-1]:%Y-%m-%d}'
            comparison.periods.append(
                PeriodResult(
                    label,
                    metrics.summarise(sub_levels, sub_stamps, periods_per_year=periods_per_year),
                    metrics.summarise(sub_bench, sub_stamps, periods_per_year=periods_per_year),
                )
            )
    else:
        notes.append(f'No {primary} data: beta and sub-period comparison skipped.')

    comparison.yearly[EQUITY_NAME] = metrics.yearly_returns(levels, stamps)
    for name, values in aligned.items():
        comparison.yearly[name] = metrics.yearly_returns(values, stamps)
    return comparison


def format_comparison(comparison: Comparison, *, primary: str = 'SPY') -> str:
    """Render a comparison as plain text.

    Args:
        comparison: The comparison to render.
        primary: Name of the primary benchmark, for the sub-period table header.

    Returns:
        A multi-line report.
    """
    names = list(comparison.columns)
    width = 11
    lines = ['', 'Performance vs benchmarks', '─' * (28 + width * len(names))]
    lines.append(f'{"":<28}' + ''.join(f'{name:>{width}}' for name in names))

    def row(label: str, getter: str, fmt: str) -> None:
        cells = ''.join(
            f'{format(getattr(c, getter), fmt):>{width}}' for c in comparison.columns.values()
        )
        lines.append(f'{label:<28}{cells}')

    sharpe_label = 'Sharpe (rf-adjusted)' if comparison.risk_free_used else 'Sharpe (rf = 0)'
    row('Total return %', 'total_return_pct', '.1f')
    row('CAGR %', 'cagr_pct', '.2f')
    row('Volatility %', 'volatility_pct', '.1f')
    row(sharpe_label, 'sharpe', '.2f')
    row('Sortino', 'sortino', '.2f')
    row('Max drawdown %', 'max_drawdown_pct', '.1f')
    row('Longest drawdown (days)', 'max_drawdown_days', 'd')
    row('Calmar', 'calmar', '.2f')
    lines.append('─' * (28 + width * len(names)))
    lines.append(f'{"Average exposure %":<28}{comparison.exposure_pct:>{width}.1f}')
    lines.append(f'{"Annual turnover (x equity)":<28}{comparison.turnover:>{width}.1f}')
    lines.append(f'{f"Beta to {primary}":<28}{comparison.beta:>{width}.2f}')
    lines.append(f'{f"Correlation with {primary}":<28}{comparison.correlation:>{width}.2f}')

    if comparison.periods:
        lines += ['', f'Sub-periods (strategy vs {primary})', '─' * 72]
        head = f'{"CAGR %":>9}{"Sharpe":>8}{"MaxDD %":>9}'
        lines.append(f'{"":<25}{head}  |{head}')
        for p in comparison.periods:
            lines.append(
                f'{p.label:<25}{p.strategy.cagr_pct:>9.1f}{p.strategy.sharpe:>8.2f}'
                f'{p.strategy.max_drawdown_pct:>9.1f}  |{p.benchmark.cagr_pct:>8.1f}'
                f'{p.benchmark.sharpe:>8.2f}{p.benchmark.max_drawdown_pct:>9.1f}'
            )

    years = sorted({y for series in comparison.yearly.values() for y in series})
    if years:
        lines += ['', 'Return by calendar year, %', '─' * (8 + width * len(names))]
        lines.append(f'{"":<8}' + ''.join(f'{name:>{width}}' for name in comparison.yearly))
        for year in years:
            cells = ''.join(
                f'{series.get(year, float("nan")):>{width}.1f}'
                for series in comparison.yearly.values()
            )
            lines.append(f'{year:<8}{cells}')

    lines.extend(f'Note: {note}' for note in comparison.notes)
    return '\n'.join(lines)
