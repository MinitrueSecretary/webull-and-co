"""SQLite market-data store."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from conftest import make_bar
from wbtrader.core.enums import Timespan
from wbtrader.core.errors import DataQualityError
from wbtrader.data.db import SCHEMA_VERSION, MarketDB
from wbtrader.data.records import CorporateEvent, Issue, SeriesMeta

D0 = datetime(2024, 1, 2, tzinfo=UTC)


def test_bars_round_trip_exactly(tmp_path: Path) -> None:
    bars = [make_bar(100.1234, symbol='AAA', index=i) for i in range(5)]
    with MarketDB.in_dir(tmp_path) as db:
        assert db.upsert_bars('yfinance', 'AAA', Timespan.D, bars) == 5
        assert db.read_bars('yfinance', 'AAA', Timespan.D) == bars


def test_upsert_replaces_a_bar_with_the_same_timestamp() -> None:
    first = make_bar(100, symbol='AAA', index=0)
    revised = make_bar(101, symbol='AAA', index=0)
    with MarketDB(Path(':memory:')) as db:
        db.upsert_bars('s', 'AAA', Timespan.D, [first])
        db.upsert_bars('s', 'AAA', Timespan.D, [revised])
        stored = db.read_bars('s', 'AAA', Timespan.D)
    assert stored == [revised]


def test_series_are_kept_apart_by_source_symbol_and_timespan() -> None:
    with MarketDB(Path(':memory:')) as db:
        db.upsert_bars('a', 'AAA', Timespan.D, [make_bar(1, symbol='AAA')])
        db.upsert_bars('b', 'AAA', Timespan.D, [make_bar(2, symbol='AAA')])
        db.upsert_bars('a', 'AAA', Timespan.M5, [make_bar(3, symbol='AAA', timespan=Timespan.M5)])
        assert db.read_bars('a', 'AAA', Timespan.D)[0].close == Decimal(1)
        assert db.read_bars('b', 'AAA', Timespan.D)[0].close == Decimal(2)
        assert len(db.read_bars('a', 'AAA', Timespan.M5)) == 1


def test_range_filters_and_bar_range() -> None:
    bars = [make_bar(100 + i, symbol='AAA', index=i) for i in range(10)]
    with MarketDB(Path(':memory:')) as db:
        db.upsert_bars('s', 'AAA', Timespan.D, bars)
        got = db.read_bars('s', 'AAA', Timespan.D, start=bars[3].timestamp, end=bars[6].timestamp)
        assert got == bars[3:7]
        assert db.bar_range('s', 'AAA', Timespan.D) == (bars[0].timestamp, bars[-1].timestamp, 10)
        assert db.bar_range('s', 'NOPE', Timespan.D) is None


def test_events_round_trip_and_replace_on_the_same_date() -> None:
    with MarketDB(Path(':memory:')) as db:
        db.upsert_splits('s', 'AAA', [CorporateEvent(D0, Decimal('4'))])
        db.upsert_splits('s', 'AAA', [CorporateEvent(D0, Decimal('2'))])
        db.upsert_dividends('s', 'AAA', [CorporateEvent(D0, Decimal('0.250000'))])
        assert db.read_splits('s', 'AAA') == [CorporateEvent(D0, Decimal('2'))]
        assert db.read_dividends('s', 'AAA') == [CorporateEvent(D0, Decimal('0.250000'))]
        assert db.read_splits('s', 'OTHER') == []


def test_meta_round_trip_and_listing() -> None:
    meta = SeriesMeta('s', 'AAA', Timespan.D, D0, D0, 1, None, D0)
    other = SeriesMeta('s', 'BBB', Timespan.D, D0, D0, 7, D0, D0)
    with MarketDB(Path(':memory:')) as db:
        db.set_meta(meta)
        db.set_meta(other)
        assert db.get_meta('s', 'AAA', Timespan.D) == meta
        assert [m.symbol for m in db.list_series(source='s')] == ['AAA', 'BBB']
        assert db.get_meta('s', 'ZZZ', Timespan.D) is None


def test_issues_are_replaced_not_accumulated() -> None:
    with MarketDB(Path(':memory:')) as db:
        db.replace_issues('s', 'AAA', Timespan.D, [Issue('gap', D0, 'x')], detected_at=D0)
        db.replace_issues('s', 'AAA', Timespan.D, [Issue('jump', D0, 'y')], detected_at=D0)
        assert [i.kind for _, _, i in db.read_issues('s', 'AAA')] == ['jump']


def test_a_newer_schema_is_refused(tmp_path: Path) -> None:
    path = tmp_path / 'market.db'
    conn = sqlite3.connect(path)
    conn.execute(f'PRAGMA user_version = {SCHEMA_VERSION + 1}')
    conn.commit()
    conn.close()
    with pytest.raises(DataQualityError, match='newer'):
        MarketDB(path)


def test_data_persists_across_connections(tmp_path: Path) -> None:
    with MarketDB.in_dir(tmp_path) as db:
        db.upsert_bars('s', 'AAA', Timespan.D, [make_bar(5, symbol='AAA')])
    with MarketDB.in_dir(tmp_path) as db:
        assert len(db.read_bars('s', 'AAA', Timespan.D)) == 1
