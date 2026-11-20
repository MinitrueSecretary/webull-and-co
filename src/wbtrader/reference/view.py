"""Read-only view of the universe, queried by date.

Built once from the store and handed to the engine and the strategy. Membership
is point-in-time: asking who was in a group on a given day uses the recorded
join and leave dates, never today's list.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime

from wbtrader.data.db import MarketDB
from wbtrader.reference.models import InstrumentKind, Membership, SymbolRecord
from wbtrader.reference.symbols import canonical

TOKEN_PREFIX = '@'
"""A symbol entry like ``@sp500`` stands for every symbol ever in that group."""


def _as_day(when: date | datetime) -> date:
    """Reduce a date or datetime to a calendar day."""
    return when.date() if isinstance(when, datetime) else when


class ReferenceData:
    """Sector, kind and point-in-time membership for the trading universe."""

    def __init__(self, symbols: Iterable[SymbolRecord], memberships: Iterable[Membership]) -> None:
        """Initialise the view.

        Args:
            symbols: Instrument records.
            memberships: Membership intervals.
        """
        self._symbols: dict[str, SymbolRecord] = {record.symbol: record for record in symbols}
        self._memberships: dict[str, list[Membership]] = {}
        for membership in memberships:
            self._memberships.setdefault(membership.symbol, []).append(membership)

    @classmethod
    def load(cls, db: MarketDB) -> ReferenceData:
        """Read the universe from the store.

        Args:
            db: The market-data store.

        Returns:
            The view; empty if no refresh has been run.
        """
        return cls(db.read_universe_symbols(), db.read_memberships())

    @property
    def is_empty(self) -> bool:
        """Whether no universe has been loaded."""
        return not self._symbols

    def get(self, symbol: str) -> SymbolRecord | None:
        """Look up an instrument.

        Args:
            symbol: Ticker in any common style.

        Returns:
            The record, or ``None`` if unknown.
        """
        return self._symbols.get(canonical(symbol))

    def sector_of(self, symbol: str) -> str | None:
        """Return an instrument's sector, for the per-sector position cap.

        Args:
            symbol: Ticker in any common style.

        Returns:
            The sector, or ``None`` if the symbol or its sector is unknown.
        """
        record = self.get(symbol)
        return record.sector if record else None

    def kind_of(self, symbol: str) -> InstrumentKind | None:
        """Return an instrument's kind, or ``None`` if unknown.

        Args:
            symbol: Ticker in any common style.
        """
        record = self.get(symbol)
        return record.kind if record else None

    def tags_of(self, symbol: str) -> frozenset[str]:
        """Return every group the symbol has ever belonged to.

        Args:
            symbol: Ticker in any common style.
        """
        return frozenset(m.tag for m in self._memberships.get(canonical(symbol), ()))

    def is_member(self, symbol: str, on: date | datetime, tag: str | None = None) -> bool:
        """Whether a symbol belonged to a group on a given day.

        Excluded symbols are never members of anything.

        Args:
            symbol: Ticker in any common style.
            on: The day to test.
            tag: Restrict to one group; ``None`` means any group.

        Returns:
            ``True`` if a membership interval covers the day.
        """
        key = canonical(symbol)
        record = self._symbols.get(key)
        if record is None or record.excluded:
            return False
        day = _as_day(on)
        wanted = tag.lower() if tag else None
        return any(
            m.covers(day) and (wanted is None or m.tag == wanted)
            for m in self._memberships.get(key, ())
        )

    def members(self, on: date | datetime, tags: Sequence[str] | None = None) -> list[str]:
        """List the symbols in any of the given groups on a day.

        Args:
            on: The day to test.
            tags: Groups to include; ``None`` means every group.

        Returns:
            Sorted tickers.
        """
        wanted = {tag.lower() for tag in tags} if tags is not None else None
        day = _as_day(on)
        found: list[str] = []
        for symbol, record in self._symbols.items():
            if record.excluded:
                continue
            if any(
                m.covers(day) and (wanted is None or m.tag in wanted)
                for m in self._memberships.get(symbol, ())
            ):
                found.append(symbol)
        return sorted(found)

    def symbols_ever(self, tags: Sequence[str] | None = None) -> list[str]:
        """List every symbol that has ever been in any of the groups.

        This is what to download price data for: a backtest needs the history of
        names that have since left, not just today's members.

        Args:
            tags: Groups to include; ``None`` means every group.

        Returns:
            Sorted tickers, excluding barred symbols.
        """
        wanted = {tag.lower() for tag in tags} if tags is not None else None
        return sorted(
            symbol
            for symbol, record in self._symbols.items()
            if not record.excluded
            and any(wanted is None or m.tag in wanted for m in self._memberships.get(symbol, ()))
        )

    def expand(self, entries: Iterable[str]) -> list[str]:
        """Expand ``@tag`` tokens into symbols, leaving plain tickers alone.

        Args:
            entries: Tickers and/or tokens such as ``@sp500``.

        Returns:
            Canonical tickers, de-duplicated, in first-seen order.

        Raises:
            ValueError: If a token names a group with no members.
        """
        out: list[str] = []
        for entry in entries:
            if entry.startswith(TOKEN_PREFIX):
                tag = entry[len(TOKEN_PREFIX) :].lower()
                found = self.symbols_ever([tag])
                if not found:
                    raise ValueError(
                        f'No symbols are tagged {tag!r}; run `wbtrader universe refresh`'
                    )
                out.extend(found)
            else:
                out.append(canonical(entry))
        return list(dict.fromkeys(out))

    def sector_counts(self, symbols: Iterable[str]) -> Mapping[str, int]:
        """Count symbols per sector, for diagnostics.

        Args:
            symbols: Tickers to count.

        Returns:
            Sector (or ``'?'`` when unknown) to count.
        """
        counts: dict[str, int] = {}
        for symbol in symbols:
            sector = self.sector_of(symbol) or '?'
            counts[sector] = counts.get(sector, 0) + 1
        return counts
