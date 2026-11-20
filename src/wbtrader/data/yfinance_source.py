"""Historical bars from Yahoo Finance via ``yfinance``.

Yahoo returns prices already adjusted for splits as of *today*, and rescales
them whenever a new split happens. Storing that directly would make a series
change under your feet, so each download is converted back to **as-traded**
prices, using the split events from the same response: a bar is multiplied by the
splits that came after it. Volume is divided the same way. The result does not
change when later events occur, which is what makes incremental updates safe.

Yahoo limits how far back intraday data goes (1m: ~7 days, other sub-daily
intervals: ~60 days, 60m: ~730 days).
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import yfinance as yf  # type: ignore[import-untyped]

from wbtrader.core.enums import Timespan
from wbtrader.core.errors import WbTraderError
from wbtrader.core.models import Bar
from wbtrader.data.records import CorporateEvent

logger = logging.getLogger(__name__)

_INTERVALS: dict[Timespan, str] = {
    Timespan.M1: '1m',
    Timespan.M5: '5m',
    Timespan.M15: '15m',
    Timespan.M30: '30m',
    Timespan.M60: '60m',
    Timespan.D: '1d',
    Timespan.W: '1wk',
    Timespan.M: '1mo',
}

# Longest lookback (days) Yahoo serves per interval; ``None`` means unlimited.
_MAX_LOOKBACK_DAYS: dict[Timespan, int | None] = {
    Timespan.M1: 7,
    Timespan.M5: 60,
    Timespan.M15: 60,
    Timespan.M30: 60,
    Timespan.M60: 729,
    Timespan.D: None,
    Timespan.W: None,
    Timespan.M: None,
}

# Approximate bars per calendar day, used to size a "latest N bars" request.
_BARS_PER_DAY: dict[Timespan, float] = {
    Timespan.M1: 390 * (5 / 7),
    Timespan.M5: 78 * (5 / 7),
    Timespan.M15: 26 * (5 / 7),
    Timespan.M30: 13 * (5 / 7),
    Timespan.M60: 7 * (5 / 7),
    Timespan.D: 5 / 7,
    Timespan.W: 1 / 7,
    Timespan.M: 1 / 30,
}

_DAILY_OR_LONGER = frozenset({Timespan.D, Timespan.W, Timespan.M})
_ONE = Decimal('1')


@dataclass(frozen=True, slots=True)
class YahooSeries:
    """One symbol's download, on an as-traded basis.

    Attributes:
        bars: As-traded OHLCV bars, oldest first.
        splits: Split events inside the downloaded window.
        dividends: Dividend events inside the window, as paid per share.
    """

    bars: list[Bar]
    splits: list[CorporateEvent]
    dividends: list[CorporateEvent]


Fetcher = Callable[..., dict[str, YahooSeries]]
"""Signature of :func:`fetch_yahoo_batch`, so callers and tests can substitute it."""


def supports(timespan: Timespan) -> bool:
    """Whether Yahoo offers this interval.

    Args:
        timespan: Bar interval.

    Returns:
        True if the interval can be fetched from Yahoo.
    """
    return timespan in _INTERVALS


def clamp_start(timespan: Timespan, start: datetime, now: datetime) -> datetime:
    """Pull a start date forward to the oldest one Yahoo will serve.

    Args:
        timespan: Bar interval.
        start: Requested start.
        now: Current time.

    Returns:
        ``start``, or the earliest permitted date if that is later.
    """
    limit = _MAX_LOOKBACK_DAYS.get(timespan)
    if limit is None:
        return start
    return max(start, now - timedelta(days=limit - 1))


def estimate_start(timespan: Timespan, count: int, now: datetime) -> datetime:
    """Estimate a start date that yields roughly the latest ``count`` bars.

    Args:
        timespan: Bar interval.
        count: Bars wanted.
        now: Current time.

    Returns:
        A start date with headroom for weekends and holidays.
    """
    days = math.ceil(count / _BARS_PER_DAY[timespan] * 1.2) + 5
    return now - timedelta(days=days)


def _event_stamp(local: datetime) -> datetime:
    """Normalise an exchange-local timestamp to its calendar date at 00:00 UTC."""
    return datetime(local.year, local.month, local.day, tzinfo=UTC)


def _is_nan(value: float) -> bool:
    """Whether a float is NaN."""
    return value != value


def frame_to_series(frame: object, symbol: str, timespan: Timespan) -> YahooSeries:
    """Convert one symbol's Yahoo frame into as-traded bars and events.

    Args:
        frame: Per-symbol DataFrame with Open, High, Low, Close, Volume, and
            Dividends / Stock Splits columns, as produced with ``actions=True``
            and ``auto_adjust=False``.
        symbol: Ticker to stamp on the bars.
        timespan: Bar interval.

    Returns:
        The series, with prices un-split to what was traded.
    """
    index = list(frame.index)  # type: ignore[attr-defined]
    columns = {
        name: frame[name].tolist()  # type: ignore[index]
        for name in ('Open', 'High', 'Low', 'Close', 'Volume')
    }
    dividends_col = frame['Dividends'].tolist() if 'Dividends' in frame.columns else []  # type: ignore[attr-defined,index]
    splits_col = frame['Stock Splits'].tolist() if 'Stock Splits' in frame.columns else []  # type: ignore[attr-defined,index]

    daily = timespan in _DAILY_OR_LONGER
    stamps: list[datetime] = []
    for entry in index:
        moment = entry.to_pydatetime()
        if daily:
            stamps.append(_event_stamp(moment))
        elif moment.tzinfo is None:
            stamps.append(moment.replace(tzinfo=UTC))
        else:
            stamps.append(moment.astimezone(UTC))

    splits = [
        CorporateEvent(_event_stamp(index[i].to_pydatetime()), Decimal(str(ratio)))
        for i, ratio in enumerate(splits_col)
        if ratio and not _is_nan(ratio) and ratio > 0
    ]

    def later_splits(moment: datetime) -> Decimal:
        scale = _ONE
        for event in splits:
            if event.timestamp > moment:
                scale *= event.value
        return scale

    bars: list[Bar] = []
    for i, stamp in enumerate(stamps):
        o, h, lo, c, v = (
            columns['Open'][i],
            columns['High'][i],
            columns['Low'][i],
            columns['Close'][i],
            columns['Volume'][i],
        )
        if any(_is_nan(x) for x in (o, h, lo, c)):
            continue
        scale = later_splits(stamp)
        factor = float(scale)
        bars.append(
            Bar(
                symbol=symbol,
                timestamp=stamp,
                open=Decimal(f'{o * factor:.4f}'),
                high=Decimal(f'{h * factor:.4f}'),
                low=Decimal(f'{lo * factor:.4f}'),
                close=Decimal(f'{c * factor:.4f}'),
                volume=Decimal(0 if _is_nan(v) else round(v / factor)),
                timespan=timespan,
            )
        )

    dividends = [
        CorporateEvent(
            _event_stamp(index[i].to_pydatetime()),
            Decimal(f'{amount * float(later_splits(_event_stamp(index[i].to_pydatetime()))):.6f}'),
        )
        for i, amount in enumerate(dividends_col)
        if amount and not _is_nan(amount) and amount > 0
    ]

    bars.sort(key=lambda bar: bar.timestamp)
    return YahooSeries(bars=bars, splits=splits, dividends=dividends)


def fetch_yahoo_batch(
    symbols: Sequence[str],
    *,
    timespan: Timespan = Timespan.D,
    start: datetime,
    end: datetime | None = None,
    extended_hours: bool = False,
    attempts: int = 3,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, YahooSeries]:
    """Download several symbols in one request, on an as-traded basis.

    Args:
        symbols: Tickers to download together.
        timespan: Bar interval.
        start: Earliest bar wanted. Clamped to Yahoo's intraday lookback limit.
        end: Latest bar wanted (exclusive); defaults to now.
        extended_hours: Include pre- and post-market sessions (intraday only).
        attempts: How many times to try before giving up.
        sleep: Delay function, injectable for tests.

    Returns:
        Series per symbol. A symbol Yahoo returned nothing for is absent.

    Raises:
        WbTraderError: If the interval is unsupported or every attempt fails.
    """
    interval = _INTERVALS.get(timespan)
    if interval is None:
        raise WbTraderError(f'yfinance does not support the {timespan.value} interval')

    begin = clamp_start(timespan, start, datetime.now(UTC))
    kwargs: dict[str, object] = {
        'start': begin.strftime('%Y-%m-%d'),
        'interval': interval,
        'auto_adjust': False,
        'actions': True,
        'prepost': extended_hours,
        'group_by': 'ticker',
        'threads': True,
        'progress': False,
    }
    if end is not None:
        kwargs['end'] = end.strftime('%Y-%m-%d')

    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            frame = yf.download(list(symbols), **kwargs)
            break
        except Exception as exc:  # yfinance raises a wide variety of errors
            last_error = exc
            logger.warning('yfinance download failed (attempt %d/%d): %s', attempt, attempts, exc)
            if attempt < attempts:
                sleep(2.0**attempt)
    else:
        raise WbTraderError(f'yfinance download failed: {last_error}') from last_error

    if frame is None or len(frame) == 0:
        return {}
    available = set(frame.columns.get_level_values(0))
    result: dict[str, YahooSeries] = {}
    for symbol in symbols:
        if symbol not in available:
            continue
        sub = frame[symbol].dropna(how='all')
        if len(sub) == 0:
            continue
        series = frame_to_series(sub, symbol, timespan)
        if series.bars:
            result[symbol] = series
    logger.info('Downloaded %d/%d symbols from yfinance', len(result), len(symbols))
    return result
