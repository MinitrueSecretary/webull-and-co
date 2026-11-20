"""Bringing the stored universe up to date.

Two sources feed it, and they are reconciled differently:

* **Wikipedia (S&P 500).** Joiners get a membership starting on their "date added".
  A symbol that has *disappeared* since the last refresh gets its membership
  closed on the snapshot date. Refreshing regularly therefore builds a true
  point-in-time record of removals from today onward, which a single scrape of
  today's list cannot give.
* **``universe.yaml``.** ETFs and manual extras are mirrored exactly: ones removed
  from the file have their memberships closed.

Intervals imported from a CSV are never closed automatically.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

from wbtrader.data.db import MarketDB
from wbtrader.reference.config import UniverseConfig
from wbtrader.reference.models import UNKNOWN_START, InstrumentKind, Membership, SymbolRecord
from wbtrader.reference.sources import Constituent

logger = logging.getLogger(__name__)

SP500_TAG = 'sp500'
WIKIPEDIA = 'wikipedia'
CONFIG = 'config'
CSV = 'csv'


@dataclass(slots=True)
class RefreshReport:
    """What a refresh changed.

    Attributes:
        joined: Symbols newly added to the S&P 500 group.
        removed: Symbols whose S&P 500 membership was closed.
        total_sp500: Constituents in the snapshot.
        config_symbols: ETFs and extras applied from the config file.
    """

    joined: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    total_sp500: int = 0
    config_symbols: int = 0


def refresh_universe(
    db: MarketDB,
    constituents: Sequence[Constituent] | None,
    config: UniverseConfig,
    *,
    now: datetime | None = None,
) -> RefreshReport:
    """Reconcile the stored universe with a fresh snapshot and the config file.

    Args:
        db: The market-data store.
        constituents: The current S&P 500 constituents, or ``None`` to apply only
            the config file and leave index membership untouched.
        config: The parsed ``universe.yaml``.
        now: Current time; injectable for tests.

    Returns:
        A report of joiners and leavers.
    """
    moment = now or datetime.now(UTC)
    today = moment.date()
    report = RefreshReport()

    if constituents is not None:
        _apply_sp500(db, constituents, today, moment, report)
    _apply_config(db, config, today, moment, report)
    _apply_exclusions(db, config)
    return report


def _apply_sp500(
    db: MarketDB,
    constituents: Sequence[Constituent],
    today: date,
    moment: datetime,
    report: RefreshReport,
) -> None:
    """Record joiners and leavers of the S&P 500 group."""
    current = {c.symbol: c for c in constituents}
    open_now = {
        m.symbol: m
        for m in db.read_memberships(source=WIKIPEDIA)
        if m.tag == SP500_TAG and m.member_to is None
    }

    for symbol, row in current.items():
        db.upsert_universe_symbol(
            SymbolRecord(
                symbol=symbol,
                name=row.name,
                kind=InstrumentKind.STOCK,
                sector=row.sector,
                sub_industry=row.sub_industry,
            ),
            updated_at=moment,
        )
        if symbol not in open_now:
            db.add_membership(
                Membership(symbol, SP500_TAG, row.date_added or UNKNOWN_START, None, WIKIPEDIA)
            )
            report.joined.append(symbol)

    for symbol, membership in open_now.items():
        if symbol not in current:
            db.close_membership(membership, today)
            report.removed.append(symbol)

    db.add_universe_snapshot(moment, WIKIPEDIA, len(current))
    report.total_sp500 = len(current)
    logger.info(
        'S&P 500 refresh: %d members, %d joined, %d removed',
        len(current),
        len(report.joined),
        len(report.removed),
    )


def _apply_config(
    db: MarketDB,
    config: UniverseConfig,
    today: date,
    moment: datetime,
    report: RefreshReport,
) -> None:
    """Mirror the ETFs and extras from ``universe.yaml``."""
    wanted: set[tuple[str, str]] = set()

    for etf in config.etfs:
        db.upsert_universe_symbol(
            SymbolRecord(
                symbol=etf.symbol,
                name=etf.name,
                kind=etf.kind,
                sector=etf.sector,
                excluded=not etf.kind.tradable,
            ),
            updated_at=moment,
        )
        for tag in dict.fromkeys(['etf', *etf.tags]):
            wanted.add((etf.symbol, tag))

    for extra in config.extras:
        existing = next((r for r in db.read_universe_symbols() if r.symbol == extra.symbol), None)
        db.upsert_universe_symbol(
            SymbolRecord(
                symbol=extra.symbol,
                name=extra.name or (existing.name if existing else ''),
                kind=InstrumentKind.STOCK,
                sector=extra.sector,
                sub_industry=existing.sub_industry if existing else None,
            ),
            updated_at=moment,
        )
        for tag in dict.fromkeys(['extra', *extra.tags]):
            wanted.add((extra.symbol, tag))

    starts = {x.symbol: x.member_from or UNKNOWN_START for x in config.extras}
    present = {
        (m.symbol, m.tag): m for m in db.read_memberships(source=CONFIG) if m.member_to is None
    }
    for symbol, tag in wanted:
        if (symbol, tag) not in present:
            db.add_membership(
                Membership(symbol, tag, starts.get(symbol, UNKNOWN_START), None, CONFIG)
            )
    for key, membership in present.items():
        if key not in wanted:
            db.close_membership(membership, today)
    report.config_symbols = len({symbol for symbol, _ in wanted})


def _apply_exclusions(db: MarketDB, config: UniverseConfig) -> None:
    """Flag barred symbols: those listed in the config plus leveraged/inverse funds."""
    barred = set(config.exclude)
    barred.update(
        record.symbol for record in db.read_universe_symbols() if not record.kind.tradable
    )
    db.set_universe_exclusions(barred)
