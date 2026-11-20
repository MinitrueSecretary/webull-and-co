"""Performance metrics and benchmark comparison for a backtest.

Everything here is a pure function of numbers, so it can be tested without a
backtest. Series are lists of ``(timestamp, value)`` pairs, oldest first.

Conventions:

* Returns are simple period returns between consecutive observations.
* CAGR uses the real calendar span, not a bar count.
* Sharpe and Sortino use *excess* returns over the risk-free rate, which is a
  yield in percent (such as Yahoo's ``^IRX``) converted to a per-period rate.
* Drawdown duration is calendar days from a peak until equity next reaches it
  (or the end of the series, if it never does).
* A 60/40 benchmark is rebalanced every period, which is a simplification: it is
  a reference line, not a tradable product.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from itertools import pairwise

Series = Sequence[tuple[datetime, float]]

_DAYS_PER_YEAR = 365.25
_EPS = 1e-12
"""Spreads below this are floating-point noise, not variance."""
DEFAULT_WINDOWS: tuple[tuple[date, date], ...] = (
    (date(2005, 1, 1), date(2009, 12, 31)),
    (date(2010, 1, 1), date(2014, 12, 31)),
    (date(2015, 1, 1), date(2019, 12, 31)),
    (date(2020, 1, 1), date(2100, 1, 1)),
)
"""The sub-periods the design doc requires results to hold up in."""

MIN_WINDOW_POINTS = 60


@dataclass(frozen=True, slots=True)
class Stats:
    """Summary of one return stream.

    Attributes:
        total_return_pct: Total return over the period, in percent.
        cagr_pct: Compound annual growth rate, in percent.
        volatility_pct: Annualised standard deviation of returns, in percent.
        sharpe: Annualised Sharpe ratio on excess returns.
        sortino: Annualised Sortino ratio on excess returns.
        max_drawdown_pct: Largest peak-to-trough decline, as a positive percent.
        max_drawdown_days: Longest time spent below a prior peak, in days.
        calmar: CAGR divided by maximum drawdown; zero if there was no drawdown.
        observations: Number of return observations.
    """

    total_return_pct: float
    cagr_pct: float
    volatility_pct: float
    sharpe: float
    sortino: float
    max_drawdown_pct: float
    max_drawdown_days: int
    calmar: float
    observations: int


def to_series(points: Sequence[tuple[datetime, Decimal]]) -> list[tuple[datetime, float]]:
    """Convert a Decimal-valued curve to floats.

    Args:
        points: ``(timestamp, value)`` pairs.

    Returns:
        The same curve with float values.
    """
    return [(stamp, float(value)) for stamp, value in points]


def returns(values: Sequence[float]) -> list[float]:
    """Return period-over-period simple returns, skipping non-positive bases.

    Args:
        values: Levels, oldest first.

    Returns:
        One fewer return than levels (fewer if a base was non-positive).
    """
    out: list[float] = []
    for previous, current in pairwise(values):
        out.append(current / previous - 1.0 if previous > 0 else 0.0)
    return out


def align(series: Series, onto: Sequence[datetime]) -> list[float]:
    """Sample a series at given timestamps, carrying the last value forward.

    Args:
        series: The source ``(timestamp, value)`` pairs, oldest first.
        onto: Timestamps to sample at.

    Returns:
        A value per timestamp. Timestamps before the series begins take its first
        value, so a benchmark that starts a few days late does not distort the
        start.
    """
    if not series:
        return [math.nan] * len(onto)
    stamps = [stamp for stamp, _ in series]
    out: list[float] = []
    for target in onto:
        index = bisect_right(stamps, target) - 1
        out.append(series[max(index, 0)][1])
    return out


def risk_free_per_period(
    yields_pct: Series, onto: Sequence[datetime], periods_per_year: float
) -> list[float]:
    """Convert an annual yield series (percent) into a per-period rate at each date.

    Args:
        yields_pct: Annual yields in percent, such as ``^IRX`` closes.
        onto: Timestamps to sample at.
        periods_per_year: Bars per year, for example 252.

    Returns:
        The per-period risk-free rate at each timestamp; zeros when no yields are given.
    """
    if not yields_pct:
        return [0.0] * len(onto)
    sampled = align(yields_pct, onto)
    return [max(y, 0.0) / 100.0 / periods_per_year if not math.isnan(y) else 0.0 for y in sampled]


def max_drawdown(values: Sequence[float], stamps: Sequence[datetime]) -> tuple[float, int]:
    """Find the deepest drawdown and the longest time spent under water.

    Args:
        values: Levels, oldest first.
        stamps: Timestamp of each level.

    Returns:
        ``(max drawdown as a fraction, longest underwater stretch in days)``.
    """
    if not values:
        return 0.0, 0
    peak = values[0]
    peak_stamp = stamps[0]
    worst = 0.0
    longest = 0
    for value, stamp in zip(values, stamps, strict=True):
        if value >= peak:
            longest = max(longest, (stamp - peak_stamp).days)
            peak, peak_stamp = value, stamp
        elif peak > 0:
            worst = max(worst, (peak - value) / peak)
    longest = max(longest, (stamps[-1] - peak_stamp).days)
    return worst, longest


def summarise(
    values: Sequence[float],
    stamps: Sequence[datetime],
    *,
    periods_per_year: float = 252.0,
    risk_free: Sequence[float] | None = None,
) -> Stats:
    """Compute the headline statistics for one level series.

    Args:
        values: Levels (equity or price), oldest first.
        stamps: Timestamp of each level.
        periods_per_year: Observations per year, for annualising.
        risk_free: Per-period risk-free rate for each *return* (so one fewer than
            ``values``); ``None`` means zero.

    Returns:
        The statistics; all zero for a series too short to measure.
    """
    rets = returns(values)
    if len(values) < 2 or not rets:
        return Stats(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0)

    rf = list(risk_free) if risk_free is not None else [0.0] * len(rets)
    excess = [r - f for r, f in zip(rets, rf[-len(rets) :], strict=False)]

    years = max((stamps[-1] - stamps[0]).days / _DAYS_PER_YEAR, 1e-9)
    total = values[-1] / values[0] - 1.0 if values[0] > 0 else 0.0
    cagr = (1.0 + total) ** (1.0 / years) - 1.0 if total > -1.0 else -1.0

    scale = math.sqrt(periods_per_year)
    mean_excess = sum(excess) / len(excess)
    sd = _stdev(excess)
    sharpe = mean_excess / sd * scale if sd > _EPS else 0.0
    downside = math.sqrt(sum(min(x, 0.0) ** 2 for x in excess) / len(excess))
    sortino = mean_excess / downside * scale if downside > _EPS else 0.0

    depth, days = max_drawdown(values, stamps)
    return Stats(
        total_return_pct=total * 100.0,
        cagr_pct=cagr * 100.0,
        volatility_pct=_stdev(rets) * scale * 100.0,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown_pct=depth * 100.0,
        max_drawdown_days=days,
        calmar=cagr / depth if depth > 0 else 0.0,
        observations=len(rets),
    )


def _stdev(values: Sequence[float]) -> float:
    """Sample standard deviation; zero for fewer than two values."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def beta_and_correlation(
    strategy: Sequence[float], benchmark: Sequence[float]
) -> tuple[float, float]:
    """Estimate sensitivity to, and correlation with, a benchmark.

    Args:
        strategy: Strategy period returns.
        benchmark: Benchmark period returns over the same periods.

    Returns:
        ``(beta, correlation)``; zeros when either series has no variance.
    """
    n = min(len(strategy), len(benchmark))
    if n < 2:
        return 0.0, 0.0
    s, b = strategy[-n:], benchmark[-n:]
    ms, mb = sum(s) / n, sum(b) / n
    cov = sum((x - ms) * (y - mb) for x, y in zip(s, b, strict=True)) / (n - 1)
    var_b, var_s = _stdev(b) ** 2, _stdev(s) ** 2
    beta = cov / var_b if var_b > 0 else 0.0
    corr = cov / math.sqrt(var_b * var_s) if var_b > 0 and var_s > 0 else 0.0
    return beta, corr


def blend(
    first: Sequence[float], second: Sequence[float], weight_first: float, start: float = 100.0
) -> list[float]:
    """Build a constant-mix portfolio level series from two level series.

    The mix is rebalanced every period, so each period's return is the weighted
    average of the two components' returns.

    Args:
        first: Levels of the first component.
        second: Levels of the second component, same length.
        weight_first: Weight of the first component; the second gets the rest.
        start: Starting level of the blend.

    Returns:
        Levels of the blended portfolio.
    """
    ra, rb = returns(first), returns(second)
    level = start
    out = [level]
    for a, b in zip(ra, rb, strict=True):
        level *= 1.0 + weight_first * a + (1.0 - weight_first) * b
        out.append(level)
    return out


def yearly_returns(values: Sequence[float], stamps: Sequence[datetime]) -> dict[int, float]:
    """Return each calendar year's return, in percent.

    The first year runs from the first observation; a year's return is measured
    from the last level of the year before.

    Args:
        values: Levels, oldest first.
        stamps: Timestamp of each level.

    Returns:
        Year to return in percent.
    """
    if not values:
        return {}
    last_of_year: dict[int, float] = {}
    for value, stamp in zip(values, stamps, strict=True):
        last_of_year[stamp.year] = value
    out: dict[int, float] = {}
    previous = values[0]
    for year in sorted(last_of_year):
        end = last_of_year[year]
        out[year] = (end / previous - 1.0) * 100.0 if previous > 0 else 0.0
        previous = end
    return out


def window(
    values: Sequence[float], stamps: Sequence[datetime], start: date, end: date
) -> tuple[list[float], list[datetime]]:
    """Slice a series to a date range, inclusive.

    Args:
        values: Levels, oldest first.
        stamps: Timestamp of each level.
        start: First day included.
        end: Last day included.

    Returns:
        The levels and timestamps inside the range.
    """
    picked = [(v, s) for v, s in zip(values, stamps, strict=True) if start <= s.date() <= end]
    return [v for v, _ in picked], [s for _, s in picked]


def average_exposure_pct(exposure: Sequence[float], equity: Sequence[float]) -> float:
    """Average share of equity that was invested, in percent.

    Args:
        exposure: Gross position value at each observation.
        equity: Equity at each observation.

    Returns:
        The mean of ``exposure / equity``.
    """
    ratios = [e / q for e, q in zip(exposure, equity, strict=False) if q > 0]
    return sum(ratios) / len(ratios) * 100.0 if ratios else 0.0


def annual_turnover(
    traded_value: float, equity: Sequence[float], stamps: Sequence[datetime]
) -> float:
    """Return how many times the average equity was traded per year.

    Args:
        traded_value: Total value bought plus sold.
        equity: Equity at each observation.
        stamps: Timestamp of each observation.

    Returns:
        Annual turnover as a multiple of average equity.
    """
    if not equity or len(stamps) < 2:
        return 0.0
    years = (stamps[-1] - stamps[0]).days / _DAYS_PER_YEAR
    average = sum(equity) / len(equity)
    return traded_value / average / years if years > 0 and average > 0 else 0.0
