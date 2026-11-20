"""Bulk and incremental updates, freshness gates, and Yahoo frame conversion."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from conftest import FetchCalls, fake_fetcher, make_bar
from wbtrader.core.enums import Timespan
from wbtrader.core.errors import DataQualityError, WbTraderError
from wbtrader.core.models import Bar
from wbtrader.data.db import MarketDB
from wbtrader.data.records import CorporateEvent
from wbtrader.data.update import YAHOO, require_fresh, stale_symbols, update_symbols
from wbtrader.data.yfinance_source import YahooSeries, frame_to_series

START = datetime(2024, 1, 1, tzinfo=UTC)
NOW = datetime(2024, 3, 1, tzinfo=UTC)


def series(n: int, symbol: str = 'AAA', *, first: int = 0) -> list[Bar]:
    return [make_bar(100 + i, symbol=symbol, index=first + i) for i in range(n)]


@pytest.fixture
def db() -> MarketDB:
    return MarketDB(Path(':memory:'))


class TestIncrementalUpdate:
    def test_new_symbol_fetches_from_start_and_records_the_request(self, db: MarketDB) -> None:
        calls: FetchCalls = []
        report = update_symbols(
            db, ['AAA'], start=START, now=NOW, fetcher=fake_fetcher({'AAA': series(10)}, calls)
        )
        assert calls == [(['AAA'], START)]
        assert report.updated == {'AAA': 10}
        meta = db.get_meta(YAHOO, 'AAA', Timespan.D)
        assert meta is not None and meta.bar_count == 10 and meta.requested_from == START

    def test_second_run_fetches_only_from_just_before_the_newest_bar(self, db: MarketDB) -> None:
        bars = series(10)
        update_symbols(db, ['AAA'], start=START, now=NOW, fetcher=fake_fetcher({'AAA': bars}, []))
        calls: FetchCalls = []
        update_symbols(
            db, ['AAA'], start=START, now=NOW, fetcher=fake_fetcher({'AAA': bars[-3:]}, calls)
        )
        assert calls[0][1] == bars[-1].timestamp - timedelta(days=5)
        assert db.get_meta(YAHOO, 'AAA', Timespan.D).bar_count == 10  # type: ignore[union-attr]

    def test_new_bars_are_appended(self, db: MarketDB) -> None:
        update_symbols(
            db, ['AAA'], start=START, now=NOW, fetcher=fake_fetcher({'AAA': series(5)}, [])
        )
        update_symbols(
            db, ['AAA'], start=START, now=NOW, fetcher=fake_fetcher({'AAA': series(8)}, [])
        )
        assert len(db.read_bars(YAHOO, 'AAA', Timespan.D)) == 8

    def test_an_earlier_start_backfills_from_that_start(self, db: MarketDB) -> None:
        update_symbols(
            db, ['AAA'], start=START, now=NOW, fetcher=fake_fetcher({'AAA': series(5)}, [])
        )
        earlier = START - timedelta(days=100)
        calls: FetchCalls = []
        update_symbols(
            db, ['AAA'], start=earlier, now=NOW, fetcher=fake_fetcher({'AAA': series(5)}, calls)
        )
        assert calls[0][1] == earlier
        meta = db.get_meta(YAHOO, 'AAA', Timespan.D)
        assert meta is not None and meta.requested_from == earlier

    def test_full_refetches_from_the_start(self, db: MarketDB) -> None:
        update_symbols(
            db, ['AAA'], start=START, now=NOW, fetcher=fake_fetcher({'AAA': series(5)}, [])
        )
        calls: FetchCalls = []
        update_symbols(
            db,
            ['AAA'],
            start=START,
            full=True,
            now=NOW,
            fetcher=fake_fetcher({'AAA': series(5)}, calls),
        )
        assert calls[0][1] == START

    def test_symbols_with_the_same_start_share_chunked_requests(self, db: MarketDB) -> None:
        names = [f'S{i:03d}' for i in range(120)]
        bars = {n: series(3, n) for n in names}
        calls: FetchCalls = []
        update_symbols(
            db, names, start=START, now=NOW, chunk_size=50, fetcher=fake_fetcher(bars, calls)
        )
        assert [len(c[0]) for c in calls] == [50, 50, 20]

    def test_symbols_needing_different_starts_are_fetched_separately(self, db: MarketDB) -> None:
        update_symbols(
            db, ['AAA'], start=START, now=NOW, fetcher=fake_fetcher({'AAA': series(5)}, [])
        )
        calls: FetchCalls = []
        update_symbols(
            db,
            ['AAA', 'BBB'],
            start=START,
            now=NOW,
            fetcher=fake_fetcher({'AAA': series(5), 'BBB': series(5, 'BBB')}, calls),
        )
        assert len(calls) == 2

    def test_duplicates_and_case_are_normalised(self, db: MarketDB) -> None:
        calls: FetchCalls = []
        update_symbols(
            db,
            ['aaa', 'AAA'],
            start=START,
            now=NOW,
            fetcher=fake_fetcher({'AAA': series(3)}, calls),
        )
        assert calls[0][0] == ['AAA']

    def test_events_are_stored(self, db: MarketDB) -> None:
        stamp = datetime(2024, 1, 5, tzinfo=UTC)
        update_symbols(
            db,
            ['AAA'],
            start=START,
            now=NOW,
            fetcher=fake_fetcher(
                {'AAA': series(10)},
                [],
                splits={'AAA': [CorporateEvent(stamp, Decimal(2))]},
                dividends={'AAA': [CorporateEvent(stamp, Decimal('0.5'))]},
            ),
        )
        assert db.read_splits(YAHOO, 'AAA')[0].value == Decimal(2)
        assert db.read_dividends(YAHOO, 'AAA')[0].value == Decimal('0.5')


class TestFailureHandling:
    def test_one_missing_symbol_does_not_stop_the_others(self, db: MarketDB) -> None:
        report = update_symbols(
            db,
            ['AAA', 'ZZZ'],
            start=START,
            now=NOW,
            fetcher=fake_fetcher({'AAA': series(5)}, []),
        )
        assert 'AAA' in report.updated
        assert report.failed == {'ZZZ': 'no data returned'}

    def test_a_failed_download_fails_only_its_chunk(self, db: MarketDB) -> None:
        def broken(symbols: Sequence[str], **_kw: object) -> dict[str, YahooSeries]:
            raise WbTraderError('boom')

        report = update_symbols(db, ['AAA', 'BBB'], start=START, now=NOW, fetcher=broken)
        assert set(report.failed) == {'AAA', 'BBB'} and not report.updated

    def test_nothing_new_for_a_stored_symbol_is_unchanged_not_failed(self, db: MarketDB) -> None:
        update_symbols(
            db, ['AAA'], start=START, now=NOW, fetcher=fake_fetcher({'AAA': series(5)}, [])
        )
        report = update_symbols(db, ['AAA'], start=START, now=NOW, fetcher=fake_fetcher({}, []))
        assert report.unchanged == ['AAA'] and not report.failed

    def test_unusable_bars_are_dropped_and_recorded(self, db: MarketDB) -> None:
        bad = make_bar(0.0, symbol='AAA', index=3, open_=0.0, high=0.0, low=0.0)
        bars = [*series(3), bad, *series(3, first=4)]
        report = update_symbols(
            db, ['AAA'], start=START, now=NOW, fetcher=fake_fetcher({'AAA': bars}, [])
        )
        assert report.dropped_bars == 1
        assert len(db.read_bars(YAHOO, 'AAA', Timespan.D)) == 6
        kinds = [i.kind for _, _, i in db.read_issues(YAHOO, 'AAA')]
        assert 'non_positive' in kinds

    def test_gaps_are_found_against_the_stored_spy_calendar(self, db: MarketDB) -> None:
        update_symbols(
            db, ['SPY'], start=START, now=NOW, fetcher=fake_fetcher({'SPY': series(10, 'SPY')}, [])
        )
        sparse = [b for b in series(10) if b.timestamp.day not in (4, 5)]
        update_symbols(db, ['AAA'], start=START, now=NOW, fetcher=fake_fetcher({'AAA': sparse}, []))
        kinds = [i.kind for _, _, i in db.read_issues(YAHOO, 'AAA')]
        assert 'gap' in kinds


class TestFreshness:
    def test_stale_and_missing_symbols_are_listed(self, db: MarketDB) -> None:
        update_symbols(
            db,
            ['AAA', 'BBB'],
            start=START,
            now=NOW,
            fetcher=fake_fetcher({'AAA': series(10, 'AAA'), 'BBB': series(5, 'BBB')}, []),
        )
        expected = series(10)[-1].timestamp
        assert stale_symbols(db, ['AAA', 'BBB', 'CCC'], expected_last=expected) == ['BBB', 'CCC']

    def test_gate_raises_when_too_many_are_stale(self, db: MarketDB) -> None:
        with pytest.raises(DataQualityError, match='lack a bar'):
            require_fresh(db, ['AAA', 'BBB'], expected_last=NOW, max_missing_pct=5)

    def test_gate_tolerates_a_few(self, db: MarketDB) -> None:
        names = [f'S{i}' for i in range(40)]
        update_symbols(
            db,
            names[:39],
            start=START,
            now=NOW,
            fetcher=fake_fetcher({n: series(5, n) for n in names[:39]}, []),
        )
        stale = require_fresh(db, names, expected_last=series(5)[-1].timestamp, max_missing_pct=5)
        assert stale == ['S39']


class TestYahooFrameConversion:
    def frame(self) -> pd.DataFrame:
        # Yahoo-style: already split-adjusted as of today. A 10-for-1 split is
        # effective on 2024-06-10, so earlier prices were divided by 10.
        index = pd.to_datetime(['2024-06-06', '2024-06-07', '2024-06-10', '2024-06-11'])
        return pd.DataFrame(
            {
                'Open': [120.9980011, 120.8, 121.79, 120.91],
                'High': [121.0, 121.0, 122.0, 121.5],
                'Low': [120.0, 120.5, 120.0, 120.0],
                'Close': [120.998001, 120.888, 121.79, 120.91],
                'Adj Close': [120.65, 120.54, 121.44, 120.57],
                'Volume': [4_000_000.0, 3_000_000.0, 30_000_000.0, 25_000_000.0],
                'Dividends': [0.0, 0.0, 0.0, 0.01],
                'Stock Splits': [0.0, 0.0, 10.0, 0.0],
            },
            index=index,
        )

    def test_prices_before_the_split_are_scaled_back_to_what_was_traded(self) -> None:
        got = frame_to_series(self.frame(), 'NVDA', Timespan.D)
        closes = [b.close for b in got.bars]
        assert closes == [
            Decimal('1209.9800'),
            Decimal('1208.8800'),
            Decimal('121.7900'),
            Decimal('120.9100'),
        ]

    def test_volume_is_divided_by_the_split_ratio(self) -> None:
        got = frame_to_series(self.frame(), 'NVDA', Timespan.D)
        assert [b.volume for b in got.bars] == [400_000, 300_000, 30_000_000, 25_000_000]

    def test_events_are_extracted_with_normalised_dates(self) -> None:
        got = frame_to_series(self.frame(), 'NVDA', Timespan.D)
        assert got.splits == [CorporateEvent(datetime(2024, 6, 10, tzinfo=UTC), Decimal('10.0'))]
        assert got.dividends[0].timestamp == datetime(2024, 6, 11, tzinfo=UTC)
        assert got.dividends[0].value == Decimal('0.010000')  # after the split: unscaled

    def test_dividends_before_a_split_are_scaled_like_prices(self) -> None:
        frame = self.frame()
        frame.loc[frame.index[0], 'Dividends'] = 0.01
        got = frame_to_series(frame, 'NVDA', Timespan.D)
        assert got.dividends[0].value == Decimal('0.100000')

    def test_float_noise_is_rounded_away(self) -> None:
        frame = self.frame().iloc[2:]
        got = frame_to_series(frame, 'NVDA', Timespan.D)
        assert got.bars[0].open == Decimal('121.7900')

    def test_rows_with_missing_prices_are_skipped(self) -> None:
        frame = self.frame()
        frame.loc[frame.index[1], 'Close'] = float('nan')
        got = frame_to_series(frame, 'NVDA', Timespan.D)
        assert len(got.bars) == 3

    def test_daily_bars_are_keyed_to_midnight_utc(self) -> None:
        got = frame_to_series(self.frame(), 'NVDA', Timespan.D)
        assert got.bars[0].timestamp == datetime(2024, 6, 6, tzinfo=UTC)

    def test_intraday_timestamps_are_converted_to_utc(self) -> None:
        index = pd.DatetimeIndex(['2024-06-06 09:30', '2024-06-06 09:35'], tz='America/New_York')
        frame = pd.DataFrame(
            {
                'Open': [10.0, 10.1],
                'High': [10.2, 10.3],
                'Low': [9.9, 10.0],
                'Close': [10.1, 10.2],
                'Volume': [100.0, 200.0],
                'Dividends': [0.0, 0.0],
                'Stock Splits': [0.0, 0.0],
            },
            index=index,
        )
        got = frame_to_series(frame, 'AAA', Timespan.M5)
        assert got.bars[0].timestamp == datetime(2024, 6, 6, 13, 30, tzinfo=UTC)

    def test_round_trip_through_the_adjuster_recovers_yahoos_numbers(self) -> None:
        from wbtrader.data.adjust import PriceView, apply_view

        frame = self.frame()
        got = frame_to_series(frame, 'NVDA', Timespan.D)
        adjusted = apply_view(got.bars, got.splits, got.dividends, PriceView.SPLIT_ADJUSTED)
        for bar, expected in zip(adjusted, frame['Close'], strict=True):
            assert float(bar.close) == pytest.approx(expected, abs=1e-3)
