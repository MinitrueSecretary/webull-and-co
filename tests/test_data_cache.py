from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from conftest import make_bar
from wbtrader.core.enums import Timespan
from wbtrader.core.models import Bar
from wbtrader.data.cache import DataSource, load_bars
from wbtrader.data.store import bars_path, read_bars, write_bars


def _series(n: int) -> list[Bar]:
    return [make_bar(100 + i, symbol='AAA', index=i) for i in range(n)]


def test_store_round_trip(tmp_path: Path) -> None:
    path = bars_path(tmp_path, 'yfinance', 'AAA', Timespan.D)
    bars = _series(5)
    write_bars(path, bars)
    assert read_bars(path, 'AAA', Timespan.D) == bars


def test_cache_hit_skips_network(tmp_path: Path) -> None:
    write_bars(bars_path(tmp_path, 'yfinance', 'AAA', Timespan.D), _series(10))
    with patch('wbtrader.data.cache.fetch_yfinance_bars') as fetch:
        got = load_bars(
            'AAA', source=DataSource.YFINANCE, data_dir=tmp_path, timespan=Timespan.D, count=5
        )
    fetch.assert_not_called()
    assert len(got) == 5


def test_cache_miss_fetches_and_stores(tmp_path: Path) -> None:
    with patch('wbtrader.data.cache.fetch_yfinance_bars', return_value=_series(8)) as fetch:
        got = load_bars(
            'AAA', source=DataSource.YFINANCE, data_dir=tmp_path, timespan=Timespan.D, count=8
        )
    fetch.assert_called_once()
    assert len(got) == 8
    assert (
        len(read_bars(bars_path(tmp_path, 'yfinance', 'AAA', Timespan.D), 'AAA', Timespan.D)) == 8
    )


def test_refresh_forces_fetch(tmp_path: Path) -> None:
    write_bars(bars_path(tmp_path, 'yfinance', 'AAA', Timespan.D), _series(10))
    with patch('wbtrader.data.cache.fetch_yfinance_bars', return_value=_series(10)) as fetch:
        load_bars(
            'AAA',
            source=DataSource.YFINANCE,
            data_dir=tmp_path,
            timespan=Timespan.D,
            count=5,
            refresh=True,
        )
    fetch.assert_called_once()


def test_partial_cache_is_merged(tmp_path: Path) -> None:
    write_bars(bars_path(tmp_path, 'yfinance', 'AAA', Timespan.D), _series(3))
    with patch('wbtrader.data.cache.fetch_yfinance_bars', return_value=_series(6)):
        got = load_bars(
            'AAA', source=DataSource.YFINANCE, data_dir=tmp_path, timespan=Timespan.D, count=6
        )
    assert len(got) == 6
    assert got[0].timestamp < datetime(2100, 1, 1, tzinfo=UTC)


def test_start_served_from_cache_when_covered(tmp_path: Path) -> None:
    bars = _series(10)
    write_bars(bars_path(tmp_path, 'yfinance', 'AAA', Timespan.D), bars)
    start = bars[3].timestamp
    with patch('wbtrader.data.cache.fetch_yfinance_bars') as fetch:
        got = load_bars(
            'AAA',
            source=DataSource.YFINANCE,
            data_dir=tmp_path,
            timespan=Timespan.D,
            start=start,
        )
    fetch.assert_not_called()
    assert got == bars[3:]


def test_start_earlier_than_cache_fetches(tmp_path: Path) -> None:
    bars = _series(30)
    write_bars(bars_path(tmp_path, 'yfinance', 'AAA', Timespan.D), bars[20:])
    with patch('wbtrader.data.cache.fetch_yfinance_bars', return_value=bars) as fetch:
        got = load_bars(
            'AAA',
            source=DataSource.YFINANCE,
            data_dir=tmp_path,
            timespan=Timespan.D,
            start=bars[0].timestamp,
        )
    fetch.assert_called_once()
    assert got == bars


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
