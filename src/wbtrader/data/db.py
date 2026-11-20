"""SQLite market-data store.

One file holds every series. What is stored is *immutable fact*: as-traded OHLCV
bars and the split and dividend events. Adjusted prices are never stored, because
they are not stable: a new dividend rescales every earlier adjusted price, so
appending fresh bars to an old download would silently mix two bases. Adjusted
views are derived on read (see :mod:`wbtrader.data.adjust`), which keeps updates
append-only.

Prices are stored as decimal text so they round-trip exactly. Daily-and-longer
bars are keyed by their calendar date at 00:00 UTC, which makes bars from
different exchanges line up in a cross-section.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from types import TracebackType

from wbtrader.core.enums import Timespan
from wbtrader.core.errors import DataQualityError
from wbtrader.core.models import Bar
from wbtrader.data.records import CorporateEvent, Issue, SeriesMeta
from wbtrader.reference.models import InstrumentKind, Membership, SymbolRecord

SCHEMA_VERSION = 2
DB_FILENAME = 'market.db'

_SCHEMA = """
CREATE TABLE IF NOT EXISTS bars (
    source TEXT NOT NULL, symbol TEXT NOT NULL, timespan TEXT NOT NULL, ts INTEGER NOT NULL,
    open TEXT NOT NULL, high TEXT NOT NULL, low TEXT NOT NULL, close TEXT NOT NULL,
    volume TEXT NOT NULL,
    PRIMARY KEY (source, symbol, timespan, ts)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS splits (
    source TEXT NOT NULL, symbol TEXT NOT NULL, ts INTEGER NOT NULL, ratio TEXT NOT NULL,
    PRIMARY KEY (source, symbol, ts)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS dividends (
    source TEXT NOT NULL, symbol TEXT NOT NULL, ts INTEGER NOT NULL, amount TEXT NOT NULL,
    PRIMARY KEY (source, symbol, ts)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS series_meta (
    source TEXT NOT NULL, symbol TEXT NOT NULL, timespan TEXT NOT NULL,
    first_ts INTEGER NOT NULL, last_ts INTEGER NOT NULL, bar_count INTEGER NOT NULL,
    requested_from INTEGER, fetched_at INTEGER NOT NULL,
    PRIMARY KEY (source, symbol, timespan)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS data_issues (
    source TEXT NOT NULL, symbol TEXT NOT NULL, timespan TEXT NOT NULL,
    kind TEXT NOT NULL, ts INTEGER, detail TEXT NOT NULL, detected_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_issues ON data_issues (source, symbol, timespan);
CREATE TABLE IF NOT EXISTS universe_symbols (
    symbol TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL,
    sector TEXT, sub_industry TEXT, excluded INTEGER NOT NULL DEFAULT 0,
    updated_at INTEGER NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS universe_membership (
    symbol TEXT NOT NULL, tag TEXT NOT NULL, member_from INTEGER NOT NULL,
    member_to INTEGER, source TEXT NOT NULL,
    PRIMARY KEY (symbol, tag, member_from)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS universe_snapshots (
    taken_at INTEGER NOT NULL, source TEXT NOT NULL, member_count INTEGER NOT NULL
);
"""


def _to_epoch(value: datetime) -> int:
    """Convert an aware datetime to whole epoch seconds."""
    return int(value.timestamp())


def _from_epoch(value: int) -> datetime:
    """Convert epoch seconds to an aware UTC datetime."""
    return datetime.fromtimestamp(value, tz=UTC)


def _day_to_epoch(day: date) -> int:
    """Convert a calendar day to epoch seconds at 00:00 UTC."""
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())


def _epoch_to_day(value: int) -> date:
    """Convert epoch seconds to a calendar day in UTC."""
    return datetime.fromtimestamp(value, tz=UTC).date()


class MarketDB:
    """Handle on the market-data SQLite file."""

    def __init__(self, path: Path) -> None:
        """Open, creating the file and schema if needed.

        Args:
            path: Database file, or ``:memory:`` for a throwaway store.

        Raises:
            DataQualityError: If the file was written by a newer schema version.
        """
        if str(path) != ':memory:':
            path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path))
        version = int(self._conn.execute('PRAGMA user_version').fetchone()[0])
        if version > SCHEMA_VERSION:
            self._conn.close()
            raise DataQualityError(
                f'{path} uses schema v{version}, newer than this program (v{SCHEMA_VERSION})'
            )
        self._conn.executescript(_SCHEMA)
        self._conn.execute(f'PRAGMA user_version = {SCHEMA_VERSION}')
        self._conn.commit()

    @classmethod
    def in_dir(cls, directory: Path) -> MarketDB:
        """Open the store inside a data directory.

        Args:
            directory: Folder holding downloaded data.

        Returns:
            The database handle.
        """
        return cls(directory / DB_FILENAME)

    def close(self) -> None:
        """Close the connection."""
        self._conn.close()

    def __enter__(self) -> MarketDB:
        """Return self for use in a ``with`` block."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the connection on leaving the block."""
        self.close()

    # ----------------------------------------------------------------- #
    # Bars
    # ----------------------------------------------------------------- #

    def upsert_bars(self, source: str, symbol: str, timespan: Timespan, bars: Iterable[Bar]) -> int:
        """Insert bars, replacing any with the same timestamp.

        Args:
            source: Data source name.
            symbol: Instrument ticker.
            timespan: Bar interval.
            bars: As-traded bars.

        Returns:
            How many rows were written.
        """
        rows = [
            (
                source,
                symbol,
                timespan.value,
                _to_epoch(bar.timestamp),
                str(bar.open),
                str(bar.high),
                str(bar.low),
                str(bar.close),
                str(bar.volume),
            )
            for bar in bars
        ]
        with self._conn:
            self._conn.executemany('INSERT OR REPLACE INTO bars VALUES (?,?,?,?,?,?,?,?,?)', rows)
        return len(rows)

    def read_bars(
        self,
        source: str,
        symbol: str,
        timespan: Timespan,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> list[Bar]:
        """Read stored as-traded bars, oldest first.

        Args:
            source: Data source name.
            symbol: Instrument ticker.
            timespan: Bar interval.
            start: Earliest timestamp to include.
            end: Latest timestamp to include.

        Returns:
            The bars in the range.
        """
        query = (
            'SELECT ts, open, high, low, close, volume FROM bars '
            'WHERE source=? AND symbol=? AND timespan=?'
        )
        args: list[object] = [source, symbol, timespan.value]
        if start is not None:
            query += ' AND ts>=?'
            args.append(_to_epoch(start))
        if end is not None:
            query += ' AND ts<=?'
            args.append(_to_epoch(end))
        query += ' ORDER BY ts'
        return [
            Bar(
                symbol=symbol,
                timestamp=_from_epoch(ts),
                open=Decimal(o),
                high=Decimal(h),
                low=Decimal(lo),
                close=Decimal(c),
                volume=Decimal(v),
                timespan=timespan,
            )
            for ts, o, h, lo, c, v in self._conn.execute(query, args)
        ]

    def bar_range(
        self, source: str, symbol: str, timespan: Timespan
    ) -> tuple[datetime, datetime, int] | None:
        """Return the first timestamp, last timestamp and count of stored bars.

        Args:
            source: Data source name.
            symbol: Instrument ticker.
            timespan: Bar interval.

        Returns:
            ``(first, last, count)``, or ``None`` when nothing is stored.
        """
        first, last, count = self._conn.execute(
            'SELECT MIN(ts), MAX(ts), COUNT(*) FROM bars '
            'WHERE source=? AND symbol=? AND timespan=?',
            (source, symbol, timespan.value),
        ).fetchone()
        if not count:
            return None
        return _from_epoch(first), _from_epoch(last), int(count)

    # ----------------------------------------------------------------- #
    # Corporate events
    # ----------------------------------------------------------------- #

    def upsert_splits(self, source: str, symbol: str, events: Iterable[CorporateEvent]) -> None:
        """Store split events, replacing any on the same date.

        Args:
            source: Data source name.
            symbol: Instrument ticker.
            events: Splits with ``value`` as the share ratio.
        """
        rows = [(source, symbol, _to_epoch(e.timestamp), str(e.value)) for e in events]
        with self._conn:
            self._conn.executemany('INSERT OR REPLACE INTO splits VALUES (?,?,?,?)', rows)

    def upsert_dividends(self, source: str, symbol: str, events: Iterable[CorporateEvent]) -> None:
        """Store dividend events, replacing any on the same date.

        Args:
            source: Data source name.
            symbol: Instrument ticker.
            events: Dividends with ``value`` as the as-traded cash amount per share.
        """
        rows = [(source, symbol, _to_epoch(e.timestamp), str(e.value)) for e in events]
        with self._conn:
            self._conn.executemany('INSERT OR REPLACE INTO dividends VALUES (?,?,?,?)', rows)

    def read_splits(self, source: str, symbol: str) -> list[CorporateEvent]:
        """Read split events, oldest first.

        Args:
            source: Data source name.
            symbol: Instrument ticker.

        Returns:
            The stored splits.
        """
        return self._read_events('splits', 'ratio', source, symbol)

    def read_dividends(self, source: str, symbol: str) -> list[CorporateEvent]:
        """Read dividend events, oldest first.

        Args:
            source: Data source name.
            symbol: Instrument ticker.

        Returns:
            The stored dividends.
        """
        return self._read_events('dividends', 'amount', source, symbol)

    def _read_events(
        self, table: str, column: str, source: str, symbol: str
    ) -> list[CorporateEvent]:
        """Read one event table for a symbol."""
        rows = self._conn.execute(
            f'SELECT ts, {column} FROM {table} WHERE source=? AND symbol=? ORDER BY ts',
            (source, symbol),
        )
        return [CorporateEvent(_from_epoch(ts), Decimal(value)) for ts, value in rows]

    # ----------------------------------------------------------------- #
    # Series metadata
    # ----------------------------------------------------------------- #

    def set_meta(self, meta: SeriesMeta) -> None:
        """Insert or replace a series' bookkeeping row.

        Args:
            meta: The row to store.
        """
        with self._conn:
            self._conn.execute(
                'INSERT OR REPLACE INTO series_meta VALUES (?,?,?,?,?,?,?,?)',
                (
                    meta.source,
                    meta.symbol,
                    meta.timespan.value,
                    _to_epoch(meta.first_ts),
                    _to_epoch(meta.last_ts),
                    meta.bar_count,
                    None if meta.requested_from is None else _to_epoch(meta.requested_from),
                    _to_epoch(meta.fetched_at),
                ),
            )

    def get_meta(self, source: str, symbol: str, timespan: Timespan) -> SeriesMeta | None:
        """Look up one series' bookkeeping row.

        Args:
            source: Data source name.
            symbol: Instrument ticker.
            timespan: Bar interval.

        Returns:
            The row, or ``None`` if the series was never stored.
        """
        rows = self.list_series(source=source, symbol=symbol, timespan=timespan)
        return rows[0] if rows else None

    def list_series(
        self,
        *,
        source: str | None = None,
        symbol: str | None = None,
        timespan: Timespan | None = None,
    ) -> list[SeriesMeta]:
        """List stored series, optionally filtered.

        Args:
            source: Restrict to one source.
            symbol: Restrict to one symbol.
            timespan: Restrict to one interval.

        Returns:
            Matching rows ordered by symbol.
        """
        query = (
            'SELECT source, symbol, timespan, first_ts, last_ts, bar_count, requested_from, '
            'fetched_at FROM series_meta WHERE 1=1'
        )
        args: list[object] = []
        for column, value in (('source', source), ('symbol', symbol)):
            if value is not None:
                query += f' AND {column}=?'
                args.append(value)
        if timespan is not None:
            query += ' AND timespan=?'
            args.append(timespan.value)
        query += ' ORDER BY symbol, timespan'
        return [
            SeriesMeta(
                source=src,
                symbol=sym,
                timespan=Timespan(span),
                first_ts=_from_epoch(first),
                last_ts=_from_epoch(last),
                bar_count=int(count),
                requested_from=None if req is None else _from_epoch(req),
                fetched_at=_from_epoch(fetched),
            )
            for src, sym, span, first, last, count, req, fetched in self._conn.execute(query, args)
        ]

    # ----------------------------------------------------------------- #
    # Data-quality findings
    # ----------------------------------------------------------------- #

    def replace_issues(
        self,
        source: str,
        symbol: str,
        timespan: Timespan,
        issues: Sequence[Issue],
        *,
        detected_at: datetime,
    ) -> None:
        """Replace a series' recorded findings with a fresh set.

        Args:
            source: Data source name.
            symbol: Instrument ticker.
            timespan: Bar interval.
            issues: The current findings.
            detected_at: When the check ran.
        """
        with self._conn:
            self._conn.execute(
                'DELETE FROM data_issues WHERE source=? AND symbol=? AND timespan=?',
                (source, symbol, timespan.value),
            )
            self._conn.executemany(
                'INSERT INTO data_issues VALUES (?,?,?,?,?,?,?)',
                [
                    (
                        source,
                        symbol,
                        timespan.value,
                        issue.kind,
                        None if issue.timestamp is None else _to_epoch(issue.timestamp),
                        issue.detail,
                        _to_epoch(detected_at),
                    )
                    for issue in issues
                ],
            )

    def read_issues(
        self, source: str, symbol: str | None = None, timespan: Timespan | None = None
    ) -> list[tuple[str, str, Issue]]:
        """Read recorded findings.

        Args:
            source: Data source name.
            symbol: Restrict to one symbol.
            timespan: Restrict to one interval.

        Returns:
            ``(symbol, timespan, issue)`` tuples.
        """
        query = 'SELECT symbol, timespan, kind, ts, detail FROM data_issues WHERE source=?'
        args: list[object] = [source]
        if symbol is not None:
            query += ' AND symbol=?'
            args.append(symbol)
        if timespan is not None:
            query += ' AND timespan=?'
            args.append(timespan.value)
        query += ' ORDER BY symbol, ts'
        return [
            (sym, span, Issue(kind, None if ts is None else _from_epoch(ts), detail))
            for sym, span, kind, ts, detail in self._conn.execute(query, args)
        ]

    # ----------------------------------------------------------------- #
    # Universe reference data
    # ----------------------------------------------------------------- #

    def upsert_universe_symbol(self, record: SymbolRecord, *, updated_at: datetime) -> None:
        """Insert or replace one instrument's reference record.

        Args:
            record: The instrument.
            updated_at: When it was last refreshed.
        """
        with self._conn:
            self._conn.execute(
                'INSERT OR REPLACE INTO universe_symbols VALUES (?,?,?,?,?,?,?)',
                (
                    record.symbol,
                    record.name,
                    record.kind.value,
                    record.sector,
                    record.sub_industry,
                    int(record.excluded),
                    _to_epoch(updated_at),
                ),
            )

    def set_universe_exclusions(self, symbols: Iterable[str]) -> None:
        """Mark exactly the given symbols as excluded, clearing the flag elsewhere.

        Args:
            symbols: Canonical tickers barred from trading.
        """
        barred = list(symbols)
        with self._conn:
            self._conn.execute('UPDATE universe_symbols SET excluded = 0')
            self._conn.executemany(
                'UPDATE universe_symbols SET excluded = 1 WHERE symbol = ?',
                [(symbol,) for symbol in barred],
            )

    def read_universe_symbols(self) -> list[SymbolRecord]:
        """Read every instrument in the universe.

        Returns:
            The records, ordered by symbol.
        """
        return [
            SymbolRecord(
                symbol=symbol,
                name=name,
                kind=InstrumentKind(kind),
                sector=sector,
                sub_industry=sub_industry,
                excluded=bool(excluded),
            )
            for symbol, name, kind, sector, sub_industry, excluded in self._conn.execute(
                'SELECT symbol, name, kind, sector, sub_industry, excluded '
                'FROM universe_symbols ORDER BY symbol'
            )
        ]

    def add_membership(self, membership: Membership) -> None:
        """Insert or replace a membership interval.

        Args:
            membership: The interval.
        """
        with self._conn:
            self._conn.execute(
                'INSERT OR REPLACE INTO universe_membership VALUES (?,?,?,?,?)',
                (
                    membership.symbol,
                    membership.tag,
                    _day_to_epoch(membership.member_from),
                    None if membership.member_to is None else _day_to_epoch(membership.member_to),
                    membership.source,
                ),
            )

    def read_memberships(self, *, source: str | None = None) -> list[Membership]:
        """Read membership intervals.

        Args:
            source: Restrict to intervals from one source.

        Returns:
            The intervals, ordered by symbol, tag and start.
        """
        query = 'SELECT symbol, tag, member_from, member_to, source FROM universe_membership'
        args: list[object] = []
        if source is not None:
            query += ' WHERE source = ?'
            args.append(source)
        query += ' ORDER BY symbol, tag, member_from'
        return [
            Membership(
                symbol=symbol,
                tag=tag,
                member_from=_epoch_to_day(start),
                member_to=None if end is None else _epoch_to_day(end),
                source=src,
            )
            for symbol, tag, start, end, src in self._conn.execute(query, args)
        ]

    def close_membership(self, membership: Membership, ended: date) -> None:
        """End an open interval on a given day.

        Args:
            membership: The interval to end.
            ended: First day the symbol is no longer a member.
        """
        with self._conn:
            self._conn.execute(
                'UPDATE universe_membership SET member_to = ? '
                'WHERE symbol = ? AND tag = ? AND member_from = ?',
                (
                    _day_to_epoch(ended),
                    membership.symbol,
                    membership.tag,
                    _day_to_epoch(membership.member_from),
                ),
            )

    def add_universe_snapshot(self, taken_at: datetime, source: str, count: int) -> None:
        """Record that a source was read, for the audit trail.

        Args:
            taken_at: When the snapshot was taken.
            source: Which source.
            count: How many members it listed.
        """
        with self._conn:
            self._conn.execute(
                'INSERT INTO universe_snapshots VALUES (?,?,?)',
                (_to_epoch(taken_at), source, count),
            )

    def read_universe_snapshots(self) -> list[tuple[datetime, str, int]]:
        """Read the snapshot audit trail, oldest first.

        Returns:
            ``(taken_at, source, member_count)`` rows.
        """
        return [
            (_from_epoch(taken), source, int(count))
            for taken, source, count in self._conn.execute(
                'SELECT taken_at, source, member_count FROM universe_snapshots ORDER BY taken_at'
            )
        ]
