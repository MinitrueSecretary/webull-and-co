"""Plain records shared by the market-data store, adjuster and validator."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from wbtrader.core.enums import Timespan


@dataclass(frozen=True, slots=True)
class CorporateEvent:
    """A split or a dividend, in as-traded terms.

    Attributes:
        timestamp: Effective (split) or ex-dividend date, at 00:00 UTC.
        value: Split ratio (``4`` for a 4-for-1, ``0.1`` for a 1-for-10 reverse
            split), or the cash dividend per share as paid on that day.
    """

    timestamp: datetime
    value: Decimal


@dataclass(frozen=True, slots=True)
class SeriesMeta:
    """Bookkeeping for one stored series.

    Attributes:
        source: Data source name, e.g. ``'yfinance'``.
        symbol: Instrument ticker.
        timespan: Bar interval.
        first_ts: Timestamp of the oldest stored bar.
        last_ts: Timestamp of the newest stored bar.
        bar_count: Number of stored bars.
        requested_from: Earliest start ever asked of the source. A request that
            starts no earlier is already satisfied, however little data the source
            had, so a late-listed ticker is not re-downloaded on every run.
        fetched_at: When the series was last refreshed.
    """

    source: str
    symbol: str
    timespan: Timespan
    first_ts: datetime
    last_ts: datetime
    bar_count: int
    requested_from: datetime | None
    fetched_at: datetime


@dataclass(frozen=True, slots=True)
class Issue:
    """A data-quality finding.

    Attributes:
        kind: Short category: ``ohlc``, ``non_positive``, ``jump``, ``gap``.
        timestamp: The bar concerned, when the issue is about one bar.
        detail: Human-readable explanation.
    """

    kind: str
    timestamp: datetime | None
    detail: str
