"""Bulk and incremental market-data updates.

:func:`update_symbols` brings the store up to date for many symbols at once. For a
symbol already stored it downloads only from just before the newest bar (a few
days of overlap catches revisions); for a new symbol, or a request that reaches
further back than anything asked before, it downloads from the requested start.
Symbols that need the same start are fetched together in chunks.

Every download is validated before it is stored: unusable bars are dropped, and
suspicious patterns are recorded as findings against the series.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from wbtrader.core.enums import Timespan
from wbtrader.core.errors import DataQualityError, WbTraderError
from wbtrader.data.db import MarketDB
from wbtrader.data.records import SeriesMeta
from wbtrader.data.validate import soft_findings, split_hard_failures
from wbtrader.data.yfinance_source import Fetcher, fetch_yahoo_batch

logger = logging.getLogger(__name__)

YAHOO = 'yfinance'
DEFAULT_CHUNK_SIZE = 50
DEFAULT_OVERLAP_DAYS = 5
REFERENCE_SYMBOL = 'SPY'
"""Its stored dates serve as the trading calendar for gap detection."""

_DAILY_OR_LONGER = frozenset({Timespan.D, Timespan.W, Timespan.M})


@dataclass(slots=True)
class UpdateReport:
    """What an update run did.

    Attributes:
        updated: Symbols with bars written, and how many rows.
        unchanged: Symbols already current, with nothing new to store.
        failed: Symbols that could not be updated, with the reason.
        dropped_bars: Bars discarded as unusable.
        findings: Suspicious patterns recorded against series.
    """

    updated: dict[str, int] = field(default_factory=dict)
    unchanged: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    dropped_bars: int = 0
    findings: int = 0


def update_symbols(
    db: MarketDB,
    symbols: Sequence[str],
    *,
    start: datetime,
    timespan: Timespan = Timespan.D,
    full: bool = False,
    extended_hours: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap_days: int = DEFAULT_OVERLAP_DAYS,
    now: datetime | None = None,
    fetcher: Fetcher | None = None,
) -> UpdateReport:
    """Bring stored Yahoo series up to date.

    Args:
        db: The market-data store.
        symbols: Tickers to update.
        start: Earliest bar wanted for symbols not yet stored back that far.
        timespan: Bar interval.
        full: Re-download everything from ``start`` instead of only what is new.
        extended_hours: Include pre- and post-market sessions (intraday only).
        chunk_size: Symbols per download request.
        overlap_days: How far before the newest stored bar an incremental update
            reaches back, to pick up revisions.
        now: Current time; injectable for tests.
        fetcher: Download function; defaults to :func:`fetch_yahoo_batch`. Injectable
            for tests.

    Returns:
        A report of what was written, skipped and failed.
    """
    moment = now or datetime.now(UTC)
    download = fetcher or fetch_yahoo_batch
    report = UpdateReport()

    groups: dict[datetime, list[str]] = defaultdict(list)
    plan: dict[str, SeriesMeta | None] = {}
    for symbol in dict.fromkeys(s.upper() for s in symbols):
        meta = db.get_meta(YAHOO, symbol, timespan)
        plan[symbol] = meta
        fetch_from = start
        if meta is not None and not full:
            earlier_than_before = meta.requested_from is None or start < meta.requested_from
            if not earlier_than_before:
                fetch_from = meta.last_ts - timedelta(days=overlap_days)
        groups[fetch_from].append(symbol)

    reference = _reference_stamps(db, timespan)

    for fetch_from, members in groups.items():
        for offset in range(0, len(members), chunk_size):
            chunk = members[offset : offset + chunk_size]
            try:
                downloaded = download(
                    chunk, timespan=timespan, start=fetch_from, extended_hours=extended_hours
                )
            except WbTraderError as exc:
                for symbol in chunk:
                    report.failed[symbol] = str(exc)
                continue

            for symbol in chunk:
                series = downloaded.get(symbol)
                meta = plan[symbol]
                if series is None or not series.bars:
                    if meta is None:
                        report.failed[symbol] = 'no data returned'
                    else:
                        _touch(db, meta, requested_from=start, now=moment)
                        report.unchanged.append(symbol)
                    continue

                good, dropped = split_hard_failures(series.bars)
                report.dropped_bars += len(dropped)
                if not good:
                    report.failed[symbol] = f'all {len(dropped)} bars were unusable'
                    continue

                db.upsert_bars(YAHOO, symbol, timespan, good)
                db.upsert_splits(YAHOO, symbol, series.splits)
                db.upsert_dividends(YAHOO, symbol, series.dividends)
                _refresh_meta(db, symbol, timespan, requested_from=start, previous=meta, now=moment)

                stored = db.read_bars(YAHOO, symbol, timespan)
                findings = [
                    *dropped,
                    *soft_findings(
                        stored,
                        db.read_splits(YAHOO, symbol),
                        reference_stamps=reference if symbol != REFERENCE_SYMBOL else None,
                    ),
                ]
                db.replace_issues(YAHOO, symbol, timespan, findings, detected_at=moment)
                report.findings += len(findings)
                report.updated[symbol] = len(good)

    logger.info(
        'Update finished: %d updated, %d unchanged, %d failed',
        len(report.updated),
        len(report.unchanged),
        len(report.failed),
    )
    return report


def _reference_stamps(db: MarketDB, timespan: Timespan) -> Collection[datetime] | None:
    """Trading-calendar timestamps from the stored reference symbol, for daily data."""
    if timespan not in _DAILY_OR_LONGER:
        return None
    bars = db.read_bars(YAHOO, REFERENCE_SYMBOL, timespan)
    return {bar.timestamp for bar in bars} if bars else None


def _refresh_meta(
    db: MarketDB,
    symbol: str,
    timespan: Timespan,
    *,
    requested_from: datetime,
    previous: SeriesMeta | None,
    now: datetime,
) -> None:
    """Rewrite a series' bookkeeping from what is actually stored."""
    stored = db.bar_range(YAHOO, symbol, timespan)
    if stored is None:
        return
    first, last, count = stored
    earliest_request = requested_from
    if previous is not None and previous.requested_from is not None:
        earliest_request = min(requested_from, previous.requested_from)
    db.set_meta(
        SeriesMeta(
            source=YAHOO,
            symbol=symbol,
            timespan=timespan,
            first_ts=first,
            last_ts=last,
            bar_count=count,
            requested_from=earliest_request,
            fetched_at=now,
        )
    )


def _touch(db: MarketDB, meta: SeriesMeta, *, requested_from: datetime, now: datetime) -> None:
    """Record a refresh that found nothing new, so the request is not repeated."""
    earliest = meta.requested_from if meta.requested_from is not None else requested_from
    db.set_meta(
        SeriesMeta(
            source=meta.source,
            symbol=meta.symbol,
            timespan=meta.timespan,
            first_ts=meta.first_ts,
            last_ts=meta.last_ts,
            bar_count=meta.bar_count,
            requested_from=min(earliest, requested_from),
            fetched_at=now,
        )
    )


def stale_symbols(
    db: MarketDB,
    symbols: Sequence[str],
    *,
    expected_last: datetime,
    timespan: Timespan = Timespan.D,
    source: str = YAHOO,
    tolerance_days: int = 0,
) -> list[str]:
    """List symbols whose newest bar is older than expected, or that are missing.

    Args:
        db: The market-data store.
        symbols: Tickers to check.
        expected_last: The bar date every symbol should have by now.
        timespan: Bar interval.
        source: Data source name.
        tolerance_days: Days of slack allowed before a symbol counts as stale.

    Returns:
        The stale or missing symbols.
    """
    cutoff = expected_last - timedelta(days=tolerance_days)
    stale: list[str] = []
    for symbol in symbols:
        meta = db.get_meta(source, symbol.upper(), timespan)
        if meta is None or meta.last_ts < cutoff:
            stale.append(symbol.upper())
    return stale


def require_fresh(
    db: MarketDB,
    symbols: Sequence[str],
    *,
    expected_last: datetime,
    timespan: Timespan = Timespan.D,
    source: str = YAHOO,
    tolerance_days: int = 0,
    max_missing_pct: float = 5.0,
) -> list[str]:
    """Fail a run if too many symbols lack the latest bar.

    Args:
        db: The market-data store.
        symbols: Tickers the run depends on.
        expected_last: The bar date every symbol should have by now.
        timespan: Bar interval.
        source: Data source name.
        tolerance_days: Days of slack allowed before a symbol counts as stale.
        max_missing_pct: Largest tolerated share of stale symbols, in percent.

    Returns:
        The stale symbols, when within tolerance.

    Raises:
        DataQualityError: If more than ``max_missing_pct`` percent are stale.
    """
    stale = stale_symbols(
        db,
        symbols,
        expected_last=expected_last,
        timespan=timespan,
        source=source,
        tolerance_days=tolerance_days,
    )
    share = len(stale) / len(symbols) * 100 if symbols else 0.0
    if share > max_missing_pct:
        raise DataQualityError(
            f'{len(stale)} of {len(symbols)} symbols ({share:.1f}%) lack a bar on or after '
            f'{expected_last:%Y-%m-%d}; limit is {max_missing_pct}%. First: {", ".join(stale[:10])}'
        )
    return stale
