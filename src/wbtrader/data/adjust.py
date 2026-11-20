"""Adjusted price views, derived from as-traded bars and corporate events.

Three views of one stored series:

``AS_TRADED``
    What the market printed that day. What you would actually have paid.
``SPLIT_ADJUSTED``
    As-traded prices divided by the splits that came *after* each bar, so a 4-for-1
    split does not look like a 75% crash. Volume is scaled the other way. This is
    the view backtests run on: fills and sizing use these prices, and each bar also
    carries ``adj_factor`` (for total-return signals), ``split_scale`` (to recover
    the traded price) and ``dividend`` (credited to holders as cash).
``TOTAL_RETURN``
    Split-adjusted and also scaled for every later dividend, so price changes equal
    total return. The adjustment is baked into the prices, so the bars carry no
    ``adj_factor`` or ``dividend`` (crediting dividends on top would count them
    twice). Useful for charts and exports.

The dividend factor on an ex-date ``d`` is ``(P - D) / P``, with ``P`` the previous
close and ``D`` the dividend, and it multiplies every bar before ``d``. That is the
convention Yahoo's "Adj Close" uses, so the two agree to rounding.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from decimal import Decimal
from enum import StrEnum

from wbtrader.core.models import Bar
from wbtrader.data.records import CorporateEvent

_ONE = Decimal('1')
_ZERO = Decimal('0')
_PRICE_QUANTUM = Decimal('0.000001')


class PriceView(StrEnum):
    """Which price basis to read a series on."""

    AS_TRADED = 'as_traded'
    SPLIT_ADJUSTED = 'split_adjusted'
    TOTAL_RETURN = 'total_return'


def adjustment_factors(
    bars: Sequence[Bar],
    splits: Sequence[CorporateEvent],
    dividends: Sequence[CorporateEvent],
) -> list[tuple[Decimal, Decimal]]:
    """Compute each bar's split divisor and dividend factor.

    Args:
        bars: As-traded bars, oldest first.
        splits: Split events; ``value`` is the share ratio.
        dividends: Dividend events; ``value`` is the as-traded cash per share.

    Returns:
        One ``(split_divisor, dividend_factor)`` pair per bar. A split-adjusted
        price is ``traded / split_divisor``; a total-return price also multiplies
        by ``dividend_factor``.
    """
    count = len(bars)
    if count == 0:
        return []

    stamps = [bar.timestamp for bar in bars]
    split_by_stamp = {event.timestamp: event.value for event in splits}

    # Factor from each dividend, attached to the last bar before its ex-date.
    factor_at = [_ONE] * count
    for event in dividends:
        index = bisect_left(stamps, event.timestamp) - 1
        if index < 0:
            continue
        previous_close = bars[index].close
        # A split effective on the ex-date puts the dividend in post-split units.
        ratio = split_by_stamp.get(event.timestamp, _ONE)
        reference = previous_close / ratio
        if reference <= 0 or event.value >= reference:
            continue  # nonsensical (or data error): ignore rather than zero the series
        factor_at[index] *= (reference - event.value) / reference

    ordered_splits = sorted(splits, key=lambda e: e.timestamp, reverse=True)
    result: list[tuple[Decimal, Decimal]] = [(_ONE, _ONE)] * count
    divisor = _ONE
    factor = _ONE
    pointer = 0
    for index in range(count - 1, -1, -1):
        while pointer < len(ordered_splits) and ordered_splits[pointer].timestamp > stamps[index]:
            divisor *= ordered_splits[pointer].value
            pointer += 1
        factor *= factor_at[index]
        result[index] = (divisor, factor)
    return result


def apply_view(
    bars: Sequence[Bar],
    splits: Sequence[CorporateEvent],
    dividends: Sequence[CorporateEvent],
    view: PriceView,
) -> list[Bar]:
    """Re-express as-traded bars on another price basis.

    Args:
        bars: As-traded bars, oldest first.
        splits: Split events.
        dividends: Dividend events.
        view: The basis wanted.

    Returns:
        New bars; the input list is not modified.
    """
    if view is PriceView.AS_TRADED or not bars:
        return list(bars)

    factors = adjustment_factors(bars, splits, dividends)
    rich = view is PriceView.SPLIT_ADJUSTED
    dividend_by_index = _dividends_by_bar(bars, dividends) if rich else {}

    adjusted: list[Bar] = []
    for index, (bar, (divisor, factor)) in enumerate(zip(bars, factors, strict=True)):
        scale = _ONE / divisor
        if view is PriceView.TOTAL_RETURN:
            scale *= factor
        if rich:
            per_share = dividend_by_index.get(index, _ZERO) / divisor
            adjusted.append(
                Bar(
                    symbol=bar.symbol,
                    timestamp=bar.timestamp,
                    open=(bar.open * scale).quantize(_PRICE_QUANTUM),
                    high=(bar.high * scale).quantize(_PRICE_QUANTUM),
                    low=(bar.low * scale).quantize(_PRICE_QUANTUM),
                    close=(bar.close * scale).quantize(_PRICE_QUANTUM),
                    volume=(bar.volume * divisor).to_integral_value(),
                    timespan=bar.timespan,
                    adj_factor=factor,
                    split_scale=divisor,
                    dividend=per_share.quantize(_PRICE_QUANTUM),
                )
            )
            continue
        if scale == _ONE and divisor == _ONE:
            adjusted.append(bar)
            continue
        adjusted.append(
            Bar(
                symbol=bar.symbol,
                timestamp=bar.timestamp,
                open=(bar.open * scale).quantize(_PRICE_QUANTUM),
                high=(bar.high * scale).quantize(_PRICE_QUANTUM),
                low=(bar.low * scale).quantize(_PRICE_QUANTUM),
                close=(bar.close * scale).quantize(_PRICE_QUANTUM),
                volume=(bar.volume * divisor).to_integral_value(),
                timespan=bar.timespan,
            )
        )
    return adjusted


def _dividends_by_bar(
    bars: Sequence[Bar], dividends: Sequence[CorporateEvent]
) -> dict[int, Decimal]:
    """Attach each dividend, as traded, to the bar it goes ex on.

    A dividend dated on a non-trading day lands on the next bar. One dated after
    the last bar is dropped, since there is no bar to credit it on.
    """
    stamps = [bar.timestamp for bar in bars]
    placed: dict[int, Decimal] = {}
    for event in dividends:
        index = bisect_left(stamps, event.timestamp)
        if index < len(bars):
            placed[index] = placed.get(index, _ZERO) + event.value
    return placed
