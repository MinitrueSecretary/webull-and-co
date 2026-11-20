"""CSV export store, store-first loading, and Webull history paging."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from conftest import FetchCalls, fake_fetcher, make_bar
from wbtrader.core.enums import Timespan
from wbtrader.core.models import Bar
from wbtrader.data.cache import DataSource, load_bars, load_bars_multi
from wbtrader.data.db import MarketDB
from wbtrader.data.store import bars_path, read_bars, write_bars

START = datetime(2024, 1, 1, tzinfo=UTC)


def _series(n: int, symbol: str = 'AAA') -> list[Bar]:
    return [make_bar(100 + i, symbol=symbol, index=i) for i in range(n)]


def test_csv_export_round_trip(tmp_path: Path) -> None:
    path = bars_path(tmp_path, 'yfinance', 'AAA', Timespan.D)
    bars = _series(5)
    write_bars(path, bars)
    assert read_bars(path, 'AAA', Timespan.D) == bars


class TestStoreFirstLoading:
    def test_second_load_by_count_uses_the_store(self, tmp_path: Path) -> None:
        calls: FetchCalls = []
        fetcher = fake_fetcher({'AAA': _series(10)}, calls)
        with (
            MarketDB.in_dir(tmp_path) as db,
            patch('wbtrader.data.update.fetch_yahoo_batch', fetcher),
        ):
            first = load_bars(db, 'AAA', source=DataSource.YFINANCE, timespan=Timespan.D, count=5)
            second = load_bars(db, 'AAA', source=DataSource.YFINANCE, timespan=Timespan.D, count=5)
        assert len(calls) == 1
        assert first == second and len(first) == 5

    def test_start_is_covered_once_requested_even_if_listing_is_later(self, tmp_path: Path) -> None:
        # The ticker only has data from 2024-01-01; asking for 2005 must not
        # trigger a re-download every run.
        calls: FetchCalls = []
        fetcher = fake_fetcher({'AAA': _series(10)}, calls)
        early = datetime(2005, 1, 1, tzinfo=UTC)
        with (
            MarketDB.in_dir(tmp_path) as db,
            patch('wbtrader.data.update.fetch_yahoo_batch', fetcher),
        ):
            for _ in range(3):
                got = load_bars(
                    db, 'AAA', source=DataSource.YFINANCE, timespan=Timespan.D, start=early
                )
        assert len(calls) == 1
        assert len(got) == 10

    def test_earlier_start_than_before_fetches_again(self, tmp_path: Path) -> None:
        calls: FetchCalls = []
        fetcher = fake_fetcher({'AAA': _series(10)}, calls)
        with (
            MarketDB.in_dir(tmp_path) as db,
            patch('wbtrader.data.update.fetch_yahoo_batch', fetcher),
        ):
            load_bars(db, 'AAA', source=DataSource.YFINANCE, timespan=Timespan.D, start=START)
            load_bars(
                db,
                'AAA',
                source=DataSource.YFINANCE,
                timespan=Timespan.D,
                start=START - timedelta(days=400),
            )
        assert len(calls) == 2

    def test_refresh_forces_a_download(self, tmp_path: Path) -> None:
        calls: FetchCalls = []
        fetcher = fake_fetcher({'AAA': _series(10)}, calls)
        with (
            MarketDB.in_dir(tmp_path) as db,
            patch('wbtrader.data.update.fetch_yahoo_batch', fetcher),
        ):
            load_bars(db, 'AAA', source=DataSource.YFINANCE, timespan=Timespan.D, count=5)
            load_bars(
                db, 'AAA', source=DataSource.YFINANCE, timespan=Timespan.D, count=5, refresh=True
            )
        assert len(calls) == 2

    def test_unavailable_symbol_raises_a_clear_error(self, tmp_path: Path) -> None:
        from wbtrader.core.errors import WbTraderError

        fetcher = fake_fetcher({}, [])
        with (
            MarketDB.in_dir(tmp_path) as db,
            patch('wbtrader.data.update.fetch_yahoo_batch', fetcher),
            pytest.raises(WbTraderError, match='no data returned'),
        ):
            load_bars(db, 'ZZZ', source=DataSource.YFINANCE, timespan=Timespan.D, count=5)

    def test_load_bars_multi_opens_one_store_and_returns_each_symbol(self, tmp_path: Path) -> None:
        calls: FetchCalls = []
        fetcher = fake_fetcher({'AAA': _series(10, 'AAA'), 'BBB': _series(10, 'BBB')}, calls)
        with patch('wbtrader.data.update.fetch_yahoo_batch', fetcher):
            got = load_bars_multi(
                ['AAA', 'BBB'],
                source=DataSource.YFINANCE,
                data_dir=tmp_path,
                timespan=Timespan.D,
                count=5,
            )
        assert set(got) == {'AAA', 'BBB'} and all(len(v) == 5 for v in got.values())


class TestWebullSource:
    def test_webull_bars_are_stored_and_reused(self, tmp_path: Path) -> None:
        bars = _series(8)
        with (
            MarketDB.in_dir(tmp_path) as db,
            patch('wbtrader.data.cache.load_history', return_value=bars) as hist,
        ):
            first = load_bars(
                db,
                'AAA',
                source=DataSource.WEBULL,
                timespan=Timespan.D,
                count=8,
                client_factory=lambda: None,  # type: ignore[arg-type,return-value]
            )
            second = load_bars(db, 'AAA', source=DataSource.WEBULL, timespan=Timespan.D, count=8)
        hist.assert_called_once()
        assert first == second == bars

    def test_webull_without_a_client_raises(self, tmp_path: Path) -> None:
        with MarketDB.in_dir(tmp_path) as db, pytest.raises(ValueError, match='Webull client'):
            load_bars(db, 'AAA', source=DataSource.WEBULL, timespan=Timespan.D, count=5)


def test_history_paging_sends_epoch_millis_end_time() -> None:
    from wbtrader.data.history import load_history

    class FakeClient:
        def __init__(self) -> None:
            self.end_times: list[str | None] = []

        def get_bars(self, symbol: str, **kwargs: object) -> list[Bar]:
            end = kwargs['end_time']
            assert end is None or isinstance(end, str)
            self.end_times.append(end)
            if len(self.end_times) > 1:
                return []
            return [make_bar(10 + i, symbol=symbol, index=i) for i in range(5)]

    client = FakeClient()
    load_history(client, 'AAA', count=2000)  # type: ignore[arg-type]
    assert client.end_times[0] is None
    assert client.end_times[1] is not None
    assert client.end_times[1].isdigit()


def test_warmup_start_reaches_back_far_enough_for_the_bars_needed() -> None:
    from wbtrader.data.cache import warmup_start

    start = datetime(2020, 1, 1, tzinfo=UTC)
    earlier = warmup_start(start, Timespan.D, 260)
    # 260 trading days is about 365 calendar days; the estimate must exceed that.
    assert (start - earlier).days > 400
    assert warmup_start(start, Timespan.D, 0) == start
