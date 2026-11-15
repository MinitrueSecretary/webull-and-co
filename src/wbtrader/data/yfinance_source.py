"""Historical bars from Yahoo Finance via ``yfinance``.

Yahoo limits how far back intraday data goes (1m: ~7 days, other sub-daily
intervals: ~60 days, 60m: ~730 days), so ``count`` is best-effort for intraday.
"""

from __future__ import annotations

import logging
import math
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import yfinance as yf  # type: ignore[import-untyped]

from wbtrader.core.enums import Timespan
from wbtrader.core.errors import WbTraderError
from wbtrader.core.models import Bar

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

# Approximate bars per calendar day, used to size the request window.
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


def supports(timespan: Timespan) -> bool:
    """Whether Yahoo offers this interval.

    Args:
        timespan: Bar interval.

    Returns:
        True if the interval can be fetched from Yahoo.
    """
    return timespan in _INTERVALS


def fetch_yfinance_bars(
    symbol: str,
    *,
    timespan: Timespan = Timespan.D,
    count: int = 500,
    start: datetime | None = None,
    extended_hours: bool = False,
) -> list[Bar]:
    """Download bars for one symbol, oldest first.

    Args:
        symbol: Instrument ticker.
        timespan: Bar interval.
        count: Number of most recent bars wanted. Ignored when ``start`` is given.
        start: Earliest bar time wanted (timezone-aware). Clamped to Yahoo's lookback
            limit for intraday intervals.
        extended_hours: Include pre- and post-market sessions (intraday only).

    Returns:
        Bars oldest-first; possibly fewer than ``count`` if Yahoo has less.

    Raises:
        WbTraderError: If the interval is unsupported or the download fails.
    """
    interval = _INTERVALS.get(timespan)
    if interval is None:
        raise WbTraderError(f'yfinance does not support the {timespan.value} interval')

    limit = _MAX_LOOKBACK_DAYS[timespan]
    window: dict[str, str]
    if start is not None:
        begin = start
        if limit is not None:
            begin = max(begin, datetime.now(UTC) - timedelta(days=limit - 1))
        window = {'start': begin.strftime('%Y-%m-%d')}
    else:
        days = math.ceil(count / _BARS_PER_DAY[timespan] * 1.2) + 5
        if limit is not None:
            days = min(days, limit)
        window = {'period': f'{days}d'}

    try:
        frame = yf.Ticker(symbol).history(
            **window,
            interval=interval,
            auto_adjust=True,
            prepost=extended_hours,
        )
    except Exception as exc:  # yfinance raises a wide variety of errors
        raise WbTraderError(f'yfinance download failed for {symbol}: {exc}') from exc

    bars: list[Bar] = []
    for index, row in frame.iterrows():
        stamp = index.to_pydatetime()
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=UTC)
        if row[['Open', 'High', 'Low', 'Close']].isna().any():
            continue
        bars.append(
            Bar(
                symbol=symbol,
                timestamp=stamp.astimezone(UTC),
                open=Decimal(str(row['Open'])),
                high=Decimal(str(row['High'])),
                low=Decimal(str(row['Low'])),
                close=Decimal(str(row['Close'])),
                volume=Decimal(str(row['Volume'])),
                timespan=timespan,
            )
        )

    bars.sort(key=lambda bar: bar.timestamp)
    logger.info('Downloaded %d %s bars for %s from yfinance', len(bars), timespan.value, symbol)
    if start is not None:
        return [bar for bar in bars if bar.timestamp >= start]
    return bars[-count:]


__all__ = ['fetch_yfinance_bars', 'supports']
