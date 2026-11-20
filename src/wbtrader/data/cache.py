"""Store-first historical data loading.

Backtests call :func:`load_bars_multi`, which serves from the local SQLite store
when it already covers the request and only goes to the network otherwise.
Downloaded data is written to the store, so later runs are offline.

"Covers the request" means:

* by date (``start``): the store has been asked for data from at least that far
  back. A ticker that listed later than ``start`` is therefore not re-downloaded
  on every run;
* by count: the store holds at least ``count`` bars.

Freshness is deliberately not checked here: a backtest should not change under you
because the market moved. Use ``wbtrader data update`` to refresh.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from wbtrader.api.client import WebullClient
from wbtrader.core.enums import Category, Timespan
from wbtrader.core.errors import WbTraderError
from wbtrader.core.models import Bar
from wbtrader.data.adjust import PriceView, apply_view
from wbtrader.data.db import MarketDB
from wbtrader.data.history import load_history
from wbtrader.data.records import SeriesMeta
from wbtrader.data.update import update_symbols
from wbtrader.data.yfinance_source import estimate_start

logger = logging.getLogger(__name__)

WEBULL = 'webull'


class DataSource(StrEnum):
    """Where historical bars come from when they are not stored."""

    WEBULL = 'webull'
    YFINANCE = 'yfinance'


ClientFactory = Callable[[], WebullClient]


def warmup_start(replay_start: datetime, timespan: Timespan, bars: int) -> datetime:
    """Return how far before a replay start to load, so ``bars`` of history exist.

    Args:
        replay_start: First date that will be traded.
        timespan: Bar interval.
        bars: Warm-up bars the strategy needs (its ``required_history``).

    Returns:
        A start date with headroom for weekends and holidays.
    """
    if bars <= 0:
        return replay_start
    return estimate_start(timespan, bars, replay_start)


def read_series(
    db: MarketDB,
    source: str,
    symbol: str,
    timespan: Timespan,
    view: PriceView = PriceView.SPLIT_ADJUSTED,
) -> list[Bar]:
    """Read a stored series on the chosen price basis.

    Args:
        db: The market-data store.
        source: Data source name.
        symbol: Instrument ticker.
        timespan: Bar interval.
        view: Price basis. Sources with no corporate-event data, such as Webull,
            come back unchanged whatever the view.

    Returns:
        Bars oldest first.
    """
    bars = db.read_bars(source, symbol, timespan)
    if view is PriceView.AS_TRADED or not bars:
        return bars
    return apply_view(bars, db.read_splits(source, symbol), db.read_dividends(source, symbol), view)


def load_bars(
    db: MarketDB,
    symbol: str,
    *,
    source: DataSource,
    timespan: Timespan,
    count: int = 500,
    start: datetime | None = None,
    category: Category = Category.US_STOCK,
    extended_hours: bool = False,
    refresh: bool = False,
    view: PriceView = PriceView.SPLIT_ADJUSTED,
    client_factory: ClientFactory | None = None,
) -> list[Bar]:
    """Return bars for one symbol, preferring the local store.

    Args:
        db: The market-data store.
        symbol: Instrument ticker.
        source: Where to fetch from on a miss.
        timespan: Bar interval.
        count: Bars wanted. Ignored when ``start`` is given.
        start: Earliest bar time wanted (timezone-aware); returns everything since.
        category: Instrument category (Webull only).
        extended_hours: Include pre- and post-market sessions.
        refresh: Ignore what is stored and download again.
        view: Price basis to return.
        client_factory: Builds a Webull client; only called if a Webull fetch is
            needed, so stored runs need no credentials.

    Returns:
        The bars, oldest first.

    Raises:
        ValueError: If a Webull fetch is needed but no client factory was given.
    """
    symbol = symbol.upper()
    meta = db.get_meta(source.value, symbol, timespan)
    covered = _covers(meta, count=count, start=start)

    if covered and not refresh:
        logger.info('Using stored %s bars for %s', timespan.value, symbol)
    else:
        reason = 'refresh requested' if refresh else 'store does not cover the request'
        logger.info('Fetching %s %s from %s (%s)', timespan.value, symbol, source.value, reason)
        _fetch_into_store(
            db,
            symbol,
            source=source,
            timespan=timespan,
            count=count,
            start=start,
            category=category,
            extended_hours=extended_hours,
            refresh=refresh,
            client_factory=client_factory,
        )

    return _slice(read_series(db, source.value, symbol, timespan, view), count, start)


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
    view: PriceView = PriceView.SPLIT_ADJUSTED,
    client_factory: ClientFactory | None = None,
    failures: dict[str, str] | None = None,
) -> dict[str, list[Bar]]:
    """Run :func:`load_bars` for several symbols against one store.

    Args:
        symbols: Instrument tickers.
        source: Where to fetch from on a miss.
        data_dir: Folder holding the store.
        timespan: Bar interval.
        count: Bars wanted per symbol. Ignored when ``start`` is given.
        start: Earliest bar time wanted (timezone-aware).
        category: Instrument category (Webull only).
        extended_hours: Include pre- and post-market sessions.
        refresh: Ignore what is stored and download again.
        view: Price basis to return.
        client_factory: Builds a Webull client lazily, once.
        failures: When given, a symbol that cannot be loaded is recorded here
            (symbol to reason) and skipped instead of aborting the whole load.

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

    loaded: dict[str, list[Bar]] = {}
    with MarketDB.in_dir(data_dir) as db:
        for symbol in symbols:
            try:
                loaded[symbol] = load_bars(
                    db,
                    symbol,
                    source=source,
                    timespan=timespan,
                    count=count,
                    start=start,
                    category=category,
                    extended_hours=extended_hours,
                    refresh=refresh,
                    view=view,
                    client_factory=lazy_client,
                )
            except WbTraderError as exc:
                if failures is None:
                    raise
                failures[symbol] = str(exc)
    return loaded


def _covers(meta: SeriesMeta | None, *, count: int, start: datetime | None) -> bool:
    """Whether stored bookkeeping already satisfies a request."""
    if meta is None:
        return False
    if start is None:
        return meta.bar_count >= count
    earliest = meta.requested_from if meta.requested_from is not None else meta.first_ts
    return earliest <= start


def _fetch_into_store(
    db: MarketDB,
    symbol: str,
    *,
    source: DataSource,
    timespan: Timespan,
    count: int,
    start: datetime | None,
    category: Category,
    extended_hours: bool,
    refresh: bool,
    client_factory: Callable[[], WebullClient] | None,
) -> None:
    """Download one symbol from an external source and write it to the store."""
    now = datetime.now(UTC)
    if source is DataSource.YFINANCE:
        fetch_start = start if start is not None else estimate_start(timespan, count, now)
        report = update_symbols(
            db,
            [symbol],
            start=fetch_start,
            timespan=timespan,
            full=refresh,
            extended_hours=extended_hours,
            now=now,
        )
        if symbol in report.failed:
            raise WbTraderError(f'{symbol}: {report.failed[symbol]}')
        return

    if client_factory is None:
        raise ValueError('A Webull client is required to fetch from the webull source')
    bars = load_history(
        client_factory(),
        symbol,
        category=category,
        timespan=timespan,
        count=count,
        extended_hours=extended_hours,
        since=start,
    )
    if not bars:
        return
    db.upsert_bars(WEBULL, symbol, timespan, bars)
    stored = db.bar_range(WEBULL, symbol, timespan)
    assert stored is not None
    previous = db.get_meta(WEBULL, symbol, timespan)
    requested = start
    if previous is not None and previous.requested_from is not None:
        requested = (
            previous.requested_from if start is None else min(previous.requested_from, start)
        )
    db.set_meta(
        SeriesMeta(
            source=WEBULL,
            symbol=symbol,
            timespan=timespan,
            first_ts=stored[0],
            last_ts=stored[1],
            bar_count=stored[2],
            requested_from=requested,
            fetched_at=now,
        )
    )


def _slice(bars: list[Bar], count: int, start: datetime | None) -> list[Bar]:
    """Trim bars to those since ``start``, or to the latest ``count``."""
    if start is not None:
        return [bar for bar in bars if bar.timestamp >= start]
    return bars[-count:]
