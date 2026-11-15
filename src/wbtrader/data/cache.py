"""Cache-first historical data loading.

Backtests call :func:`load_bars`, which serves from the local store when it
already holds enough bars and only goes to the network otherwise. Fetched data
is merged into the store so later runs are offline.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from enum import StrEnum
from pathlib import Path

from wbtrader.api.client import WebullClient
from wbtrader.core.enums import Category, Timespan
from wbtrader.core.models import Bar
from wbtrader.data.history import load_history
from wbtrader.data.store import bars_path, merge_bars, read_bars, write_bars
from wbtrader.data.yfinance_source import fetch_yfinance_bars

logger = logging.getLogger(__name__)


class DataSource(StrEnum):
    """Where historical bars come from when they are not cached."""

    WEBULL = 'webull'
    YFINANCE = 'yfinance'


ClientFactory = Callable[[], WebullClient]

_MIN_START_SLACK = timedelta(days=7)


def _covers(cached: Sequence[Bar], start: datetime, timespan: Timespan) -> bool:
    """Whether stored bars reach back to ``start``.

    Allows slack because ``start`` may fall on a weekend or holiday, or between
    weekly/monthly bars, so the first real bar can sit a little after it.
    """
    slack = max(_MIN_START_SLACK, timedelta(seconds=timespan.seconds * 3))
    return bool(cached) and cached[0].timestamp <= start + slack


def load_bars(
    symbol: str,
    *,
    source: DataSource,
    data_dir: Path,
    timespan: Timespan,
    count: int = 500,
    start: datetime | None = None,
    category: Category = Category.US_STOCK,
    extended_hours: bool = False,
    refresh: bool = False,
    client_factory: ClientFactory | None = None,
) -> list[Bar]:
    """Return the latest ``count`` bars, preferring the local store.

    Args:
        symbol: Instrument ticker.
        source: Where to fetch from on a cache miss.
        data_dir: Store root directory.
        timespan: Bar interval.
        count: Bars wanted. Ignored when ``start`` is given.
        start: Earliest bar time wanted (timezone-aware); returns everything since.
        category: Instrument category (Webull only).
        extended_hours: Include pre- and post-market sessions.
        refresh: Skip the cache check and fetch fresh data (still merged in).
        client_factory: Builds a Webull client; only called if a Webull fetch is
            needed, so cached runs need no credentials.

    Returns:
        Up to ``count`` bars, oldest first.

    Raises:
        ValueError: If a Webull fetch is needed but no client factory was given.
    """
    path = bars_path(data_dir, source.value, symbol, timespan, extended_hours=extended_hours)
    cached = read_bars(path, symbol, timespan)

    if start is not None:
        have_enough = _covers(cached, start, timespan)
        reason_miss = f'cache starts {cached[0].timestamp:%Y-%m-%d}' if cached else 'cache empty'
    else:
        have_enough = len(cached) >= count
        reason_miss = f'cache has {len(cached)} of {count} bars'

    if have_enough and not refresh:
        logger.info('Using %d cached %s bars for %s', len(cached), timespan.value, symbol)
        return _slice(cached, count, start)

    reason = 'refresh requested' if refresh else reason_miss
    logger.info('Fetching %s %s from %s (%s)', timespan.value, symbol, source.value, reason)

    fresh = _fetch(
        symbol,
        source=source,
        timespan=timespan,
        count=count,
        start=start,
        category=category,
        extended_hours=extended_hours,
        client_factory=client_factory,
    )
    merged = merge_bars(cached, fresh)
    if merged:
        write_bars(path, merged)
    return _slice(merged, count, start)


def load_bars_multi(
    symbols: Sequence[str],
    *,
    source: DataSource,
    data_dir: Path,
    timespan: Timespan,
    count: int = 500,
    start: datetime | None = None,
    category: Category = Category.US_STOCK,
    extended_hours: bool = False,
    refresh: bool = False,
    client_factory: ClientFactory | None = None,
) -> dict[str, list[Bar]]:
    """Run :func:`load_bars` for several symbols.

    Args:
        symbols: Instrument tickers.
        source: Where to fetch from on a cache miss.
        data_dir: Store root directory.
        timespan: Bar interval.
        count: Bars wanted per symbol. Ignored when ``start`` is given.
        start: Earliest bar time wanted (timezone-aware).
        category: Instrument category (Webull only).
        extended_hours: Include pre- and post-market sessions.
        refresh: Skip the cache check and fetch fresh data.
        client_factory: Builds a Webull client lazily, once.

    Returns:
        Mapping of symbol to bars, oldest first.
    """
    holder: list[WebullClient] = []

    def lazy_client() -> WebullClient:
        if not holder:
            if client_factory is None:
                raise ValueError('A Webull client is required to fetch from the webull source')
            holder.append(client_factory())
        return holder[0]

    return {
        symbol: load_bars(
            symbol,
            source=source,
            data_dir=data_dir,
            timespan=timespan,
            count=count,
            start=start,
            category=category,
            extended_hours=extended_hours,
            refresh=refresh,
            client_factory=lazy_client,
        )
        for symbol in symbols
    }


def _fetch(
    symbol: str,
    *,
    source: DataSource,
    timespan: Timespan,
    count: int,
    start: datetime | None,
    category: Category,
    extended_hours: bool,
    client_factory: ClientFactory | None,
) -> list[Bar]:
    """Fetch bars from the chosen external source."""
    if source is DataSource.YFINANCE:
        return fetch_yfinance_bars(
            symbol, timespan=timespan, count=count, start=start, extended_hours=extended_hours
        )
    if client_factory is None:
        raise ValueError('A Webull client is required to fetch from the webull source')
    return load_history(
        client_factory(),
        symbol,
        category=category,
        timespan=timespan,
        count=count,
        extended_hours=extended_hours,
        since=start,
    )


def _slice(bars: list[Bar], count: int, start: datetime | None) -> list[Bar]:
    """Trim bars to those since ``start``, or to the latest ``count``."""
    if start is not None:
        return [bar for bar in bars if bar.timestamp >= start]
    return bars[-count:]
