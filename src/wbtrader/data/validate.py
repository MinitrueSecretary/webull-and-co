"""Sanity checks for downloaded bars.

Free data has bad ticks, silent gaps and missing splits. Checks are split into
*hard* failures, which are dropped before storage because no strategy should ever
see them, and *soft* findings, which are stored but recorded so they can be
reviewed.

Hard: non-positive prices, a high below the low, or an open/close outside the
high-low range, or negative volume.

Soft: a move of more than 50% between consecutive bars with no split to explain
it (usually a missing split event or a bad tick), and trading days present in a
reference calendar but missing from the series.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from datetime import datetime
from decimal import Decimal
from itertools import pairwise

from wbtrader.core.models import Bar
from wbtrader.data.adjust import PriceView, apply_view
from wbtrader.data.records import CorporateEvent, Issue

MAX_JUMP = Decimal('0.5')
"""Largest unexplained move between consecutive closes."""

_ZERO = Decimal('0')
_GAP_EXAMPLES = 5


def split_hard_failures(bars: Sequence[Bar]) -> tuple[list[Bar], list[Issue]]:
    """Separate usable bars from ones that must be dropped.

    Args:
        bars: Candidate bars.

    Returns:
        The good bars and one issue per dropped bar.
    """
    good: list[Bar] = []
    issues: list[Issue] = []
    for bar in bars:
        prices = (bar.open, bar.high, bar.low, bar.close)
        if min(prices) <= _ZERO:
            issues.append(Issue('non_positive', bar.timestamp, f'prices {prices}'))
        elif (
            bar.high < bar.low
            or bar.high < max(bar.open, bar.close)
            or bar.low > min(bar.open, bar.close)
        ):
            issues.append(Issue('ohlc', bar.timestamp, f'inconsistent OHLC {prices}'))
        elif bar.volume < _ZERO:
            issues.append(Issue('ohlc', bar.timestamp, f'negative volume {bar.volume}'))
        else:
            good.append(bar)
    return good, issues


def soft_findings(
    bars: Sequence[Bar],
    splits: Sequence[CorporateEvent],
    *,
    reference_stamps: Collection[datetime] | None = None,
) -> list[Issue]:
    """Find suspicious but storable patterns.

    Args:
        bars: As-traded bars, oldest first.
        splits: Known split events, used to explain legitimate large moves.
        reference_stamps: Timestamps of a reference calendar (such as SPY), to
            detect missing trading days. Omit for intraday series.

    Returns:
        The findings.
    """
    issues: list[Issue] = []

    # Compare on a split-adjusted basis, so a genuine split is not a "jump".
    adjusted = apply_view(bars, splits, [], PriceView.SPLIT_ADJUSTED)
    for previous, current in pairwise(adjusted):
        if previous.close <= _ZERO:
            continue
        move = abs(current.close / previous.close - 1)
        if move > MAX_JUMP:
            issues.append(
                Issue(
                    'jump',
                    current.timestamp,
                    f'{move:.0%} move ({previous.close} -> {current.close}) with no known split',
                )
            )

    if reference_stamps and bars:
        present = {bar.timestamp for bar in bars}
        first, last = bars[0].timestamp, bars[-1].timestamp
        missing = sorted(s for s in reference_stamps if first <= s <= last and s not in present)
        if missing:
            examples = ', '.join(f'{s:%Y-%m-%d}' for s in missing[:_GAP_EXAMPLES])
            issues.append(
                Issue('gap', missing[0], f'{len(missing)} trading days missing, e.g. {examples}')
            )
    return issues
