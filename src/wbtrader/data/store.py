"""On-disk CSV store for historical OHLCV bars.

Layout: ``<root>/<source>/<SYMBOL>_<TIMESPAN>[_ext].csv``. Sources are kept apart
because vendors disagree on adjustments and session boundaries, and mixing them
in one file would silently corrupt a series.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from wbtrader.core.enums import Timespan
from wbtrader.core.models import Bar

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path('data')
"""Default store root, relative to the working directory (git-ignored)."""

_FIELDS = ('timestamp', 'open', 'high', 'low', 'close', 'volume')


def bars_path(
    root: Path,
    source: str,
    symbol: str,
    timespan: Timespan,
    *,
    extended_hours: bool = False,
) -> Path:
    """Return the CSV path for one symbol, interval and source.

    Args:
        root: Store root directory.
        source: Data source name, e.g. ``'webull'`` or ``'yfinance'``.
        symbol: Instrument ticker.
        timespan: Bar interval.
        extended_hours: Whether the series includes pre- and post-market bars.

    Returns:
        The file path. The file may not exist yet.
    """
    suffix = '_ext' if extended_hours else ''
    safe_symbol = symbol.upper().replace('/', '-')
    return root / source / f'{safe_symbol}_{timespan.value}{suffix}.csv'


def read_bars(path: Path, symbol: str, timespan: Timespan) -> list[Bar]:
    """Read bars from a CSV file, oldest first.

    Args:
        path: CSV file written by :func:`write_bars`.
        symbol: Ticker to stamp on each bar.
        timespan: Interval to stamp on each bar.

    Returns:
        Bars sorted by timestamp, or an empty list if the file does not exist
        or is unreadable (a corrupt cache is treated as a miss, not a crash).
    """
    if not path.exists():
        return []
    try:
        with path.open(newline='', encoding='utf-8') as handle:
            bars = [
                Bar(
                    symbol=symbol,
                    timestamp=datetime.fromisoformat(row['timestamp']),
                    open=Decimal(row['open']),
                    high=Decimal(row['high']),
                    low=Decimal(row['low']),
                    close=Decimal(row['close']),
                    volume=Decimal(row['volume']),
                    timespan=timespan,
                )
                for row in csv.DictReader(handle)
            ]
    except (KeyError, ValueError, ArithmeticError) as exc:
        logger.warning('Ignoring unreadable cache file %s: %s', path, exc)
        return []
    return sorted(bars, key=lambda bar: bar.timestamp)


def write_bars(path: Path, bars: Sequence[Bar]) -> None:
    """Write bars to a CSV file, replacing any existing content.

    Args:
        path: Destination file; parent directories are created.
        bars: Bars to persist.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(_FIELDS)
        for bar in bars:
            writer.writerow(
                [
                    bar.timestamp.isoformat(),
                    bar.open,
                    bar.high,
                    bar.low,
                    bar.close,
                    bar.volume,
                ]
            )
    tmp.replace(path)


def merge_bars(existing: Sequence[Bar], fresh: Sequence[Bar]) -> list[Bar]:
    """Merge two bar series by timestamp; ``fresh`` wins on overlap.

    Args:
        existing: Previously stored bars.
        fresh: Newly fetched bars.

    Returns:
        De-duplicated bars, oldest first.
    """
    merged = {bar.timestamp: bar for bar in existing}
    merged.update({bar.timestamp: bar for bar in fresh})
    return [merged[key] for key in sorted(merged)]
