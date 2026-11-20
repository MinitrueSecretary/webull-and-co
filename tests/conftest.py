"""Shared test fixtures and builders.

Everything here is offline: no network, no SDK, no credentials.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from wbtrader.core.config import AppConfig, DataConfig, ExecutionConfig, PaperConfig, RiskConfig
from wbtrader.core.enums import Timespan
from wbtrader.core.models import Bar
from wbtrader.data.records import CorporateEvent
from wbtrader.data.yfinance_source import Fetcher, YahooSeries


def make_bar(
    close: float,
    *,
    symbol: str = 'TEST',
    index: int = 0,
    open_: float | None = None,
    high: float | None = None,
    low: float | None = None,
    volume: float = 1000,
    timespan: Timespan = Timespan.D,
    start: datetime | None = None,
) -> Bar:
    """Build a bar, defaulting OHLC to a flat candle at ``close``.

    Args:
        close: Closing price.
        symbol: Instrument ticker.
        index: Position in the series; sets the timestamp offset.
        open_: Opening price. Defaults to ``close``.
        high: High price. Defaults to the greater of open and close.
        low: Low price. Defaults to the lesser of open and close.
        volume: Traded volume.
        timespan: Bar interval.
        start: Timestamp of bar zero.

    Returns:
        The bar.
    """
    origin = start or datetime(2024, 1, 1, tzinfo=UTC)
    opened = close if open_ is None else open_
    return Bar(
        symbol=symbol,
        timestamp=origin + timedelta(seconds=timespan.seconds * index),
        open=Decimal(str(opened)),
        high=Decimal(str(high if high is not None else max(opened, close))),
        low=Decimal(str(low if low is not None else min(opened, close))),
        close=Decimal(str(close)),
        volume=Decimal(str(volume)),
        timespan=timespan,
    )


def make_series(
    closes: Sequence[float],
    *,
    symbol: str = 'TEST',
    timespan: Timespan = Timespan.D,
) -> list[Bar]:
    """Build a bar series from a list of closing prices.

    Args:
        closes: Closing prices, oldest first.
        symbol: Instrument ticker.
        timespan: Bar interval.

    Returns:
        Bars, oldest first.
    """
    return [
        make_bar(close, symbol=symbol, index=i, timespan=timespan) for i, close in enumerate(closes)
    ]


@pytest.fixture
def paper_config() -> PaperConfig:
    """Frictionless paper settings, so tests assert on strategy logic not costs."""
    return PaperConfig(
        starting_cash=Decimal('100000'),
        slippage_bps=Decimal('0'),
        commission_per_share=Decimal('0'),
        commission_minimum=Decimal('0'),
    )


@pytest.fixture
def app_config(paper_config: PaperConfig) -> AppConfig:
    """An application config with risk limits wide enough not to interfere."""
    return AppConfig(
        execution=ExecutionConfig(mode='paper'),
        paper=paper_config,
        data=DataConfig(timespan=Timespan.D, warmup_bars=1),
        risk=RiskConfig(
            max_order_notional=None,
            max_position_notional=None,
            max_gross_exposure=None,
            max_open_orders=None,
            max_orders_per_day=None,
            max_daily_loss=None,
        ),
    )


FetchCalls = list[tuple[list[str], datetime]]


def fake_fetcher(
    bars_by_symbol: Mapping[str, list[Bar]],
    calls: FetchCalls,
    *,
    splits: Mapping[str, list[CorporateEvent]] | None = None,
    dividends: Mapping[str, list[CorporateEvent]] | None = None,
) -> Fetcher:
    """Build a stand-in for the Yahoo downloader that records each request.

    Args:
        bars_by_symbol: What each symbol "downloads" as.
        calls: Filled with ``(symbols, start)`` for every request made.
        splits: Split events to return per symbol.
        dividends: Dividend events to return per symbol.

    Returns:
        A function with the downloader's signature.
    """

    def fetch(
        symbols: Sequence[str], *, timespan: Timespan, start: datetime, **_kw: object
    ) -> dict[str, YahooSeries]:
        calls.append((list(symbols), start))
        return {
            s: YahooSeries(
                bars=list(bars_by_symbol[s]),
                splits=list((splits or {}).get(s, [])),
                dividends=list((dividends or {}).get(s, [])),
            )
            for s in symbols
            if s in bars_by_symbol
        }

    return fetch
