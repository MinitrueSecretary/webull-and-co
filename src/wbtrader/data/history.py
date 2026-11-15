"""Historical bar loading for backtests.

The bars endpoint caps how many bars it returns per call, so longer histories are
assembled by walking backwards with ``end_time`` until the requested count is
reached or the API stops yielding older data.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime

from wbtrader.api.client import WebullClient
from wbtrader.core.enums import Category, Timespan
from wbtrader.core.errors import WebullAPIError
from wbtrader.core.models import Bar

logger = logging.getLogger(__name__)

MAX_BARS_PER_REQUEST = 1200
"""Upper bound the API accepts for a single ``count``."""

_MAX_PAGES = 20


def load_history(
    client: WebullClient,
    symbol: str,
    *,
    category: Category = Category.US_STOCK,
    timespan: Timespan = Timespan.D,
    count: int = 500,
    extended_hours: bool = False,
    since: datetime | None = None,
) -> list[Bar]:
    """Load historical bars for one symbol, oldest first.

    Args:
        client: Authenticated API client.
        symbol: Instrument ticker.
        category: Instrument category.
        timespan: Bar interval.
        count: Total bars wanted across all pages. Ignored when ``since`` is given.
        extended_hours: Include pre- and post-market sessions.
        since: Walk back until bars this old (timezone-aware) are reached, and drop
            anything earlier. Bounded by the page limit.

    Returns:
        Bars sorted oldest-first and de-duplicated by timestamp. May be shorter
        than requested if the instrument has less history available.
    """
    if since is not None:
        count = _MAX_PAGES * MAX_BARS_PER_REQUEST
    collected: dict[datetime, Bar] = {}
    end_time: str | None = None

    for page in range(_MAX_PAGES):
        remaining = count - len(collected)
        if remaining <= 0:
            break

        page_size = min(remaining, MAX_BARS_PER_REQUEST)
        try:
            bars = client.get_bars(
                symbol,
                category=category,
                timespan=timespan,
                count=page_size,
                extended_hours=extended_hours,
                end_time=end_time,
            )
        except WebullAPIError as exc:
            if not collected:
                raise
            logger.warning('Stopping history load for %s after page %d: %s', symbol, page, exc)
            break

        new_bars = [bar for bar in bars if bar.timestamp not in collected]
        if not new_bars:
            # The API returned nothing older; the instrument's history is exhausted.
            break

        for bar in new_bars:
            collected[bar.timestamp] = bar

        oldest = min(bar.timestamp for bar in new_bars)
        # The API wants epoch milliseconds, not an ISO string.
        end_time = str(int(oldest.timestamp() * 1000))
        if since is not None and oldest <= since:
            break

    ordered = [collected[key] for key in sorted(collected)]
    logger.info('Loaded %d %s bars for %s', len(ordered), timespan.value, symbol)
    if since is not None:
        return [bar for bar in ordered if bar.timestamp >= since]
    return ordered[-count:]


def load_history_multi(
    client: WebullClient,
    symbols: Sequence[str],
    *,
    category: Category = Category.US_STOCK,
    timespan: Timespan = Timespan.D,
    count: int = 500,
    extended_hours: bool = False,
) -> dict[str, list[Bar]]:
    """Load history for several symbols.

    Args:
        client: Authenticated API client.
        symbols: Instrument tickers.
        category: Instrument category.
        timespan: Bar interval.
        count: Total bars wanted per symbol.
        extended_hours: Include pre- and post-market sessions.

    Returns:
        Mapping of symbol to its bars, oldest first.
    """
    return {
        symbol: load_history(
            client,
            symbol,
            category=category,
            timespan=timespan,
            count=count,
            extended_hours=extended_hours,
        )
        for symbol in symbols
    }
