"""Records describing the trading universe."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum

UNKNOWN_START = date(1900, 1, 1)
"""Stand-in start for a membership whose true start date is not known: it is
treated as having always been a member."""


class InstrumentKind(StrEnum):
    """What sort of instrument a symbol is."""

    STOCK = 'STOCK'
    ETF = 'ETF'
    LEVERAGED_ETF = 'LEVERAGED_ETF'
    INVERSE_ETF = 'INVERSE_ETF'

    @property
    def tradable(self) -> bool:
        """Whether the strategy may trade it; leveraged and inverse funds are not."""
        return self in (InstrumentKind.STOCK, InstrumentKind.ETF)


@dataclass(frozen=True, slots=True)
class SymbolRecord:
    """One instrument in the universe.

    Attributes:
        symbol: Canonical (Yahoo-style) ticker, e.g. ``'BRK-B'``.
        name: Company or fund name.
        kind: Instrument type.
        sector: GICS sector for stocks, or a label such as ``'Broad Market'`` for
            ETFs with no sector of their own, so per-sector caps still apply.
        sub_industry: GICS sub-industry, when known.
        excluded: Whether the symbol is barred from trading, by configuration or
            because it is a leveraged or inverse fund.
    """

    symbol: str
    name: str
    kind: InstrumentKind
    sector: str | None
    sub_industry: str | None = None
    excluded: bool = False


@dataclass(frozen=True, slots=True)
class Membership:
    """A period during which a symbol belonged to a tagged group.

    Attributes:
        symbol: Canonical ticker.
        tag: Group, such as ``'sp500'``, ``'etf'`` or ``'defensive'``.
        member_from: First day of membership; :data:`UNKNOWN_START` when unknown.
        member_to: First day *not* a member, or ``None`` while still a member.
        source: Where the interval came from: ``'wikipedia'``, ``'config'`` or
            ``'csv'``. Only ``wikipedia`` and ``config`` intervals are closed
            automatically when a symbol disappears from their source.
    """

    symbol: str
    tag: str
    member_from: date
    member_to: date | None
    source: str

    def covers(self, day: date) -> bool:
        """Whether the membership includes a given day.

        Args:
            day: The calendar day to test.

        Returns:
            ``True`` if ``member_from <= day`` and the interval has not ended.
        """
        return self.member_from <= day and (self.member_to is None or day < self.member_to)
