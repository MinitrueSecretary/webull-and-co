"""Importing historical membership from a CSV file.

Wikipedia only lists today's S&P 500. If you have a historical-membership dataset,
this brings it in, which is what removes survivorship bias from a backtest.

Format (header required)::

    symbol,start,end,sector,name
    AAPL,1982-11-30,,Information Technology,Apple Inc.
    LEH,1995-01-01,2008-09-15,Financials,Lehman Brothers

``end`` is the first day the symbol was *not* a member, and may be blank.
``sector`` and ``name`` are optional, but a symbol with no sector is blocked by
the sector cap, so supply one for names that are not already known.
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

from wbtrader.core.errors import DataQualityError
from wbtrader.core.models import utc_now
from wbtrader.data.db import MarketDB
from wbtrader.reference.models import InstrumentKind, Membership, SymbolRecord
from wbtrader.reference.refresh import CSV, SP500_TAG
from wbtrader.reference.symbols import canonical


def import_membership_csv(db: MarketDB, path: Path, *, tag: str = SP500_TAG) -> int:
    """Load membership intervals from a CSV file.

    Args:
        db: The market-data store.
        path: The CSV file.
        tag: Group the intervals belong to.

    Returns:
        How many intervals were imported.

    Raises:
        DataQualityError: If the header lacks a required column, or a row has a
            bad date or an end before its start. Nothing is imported in that case.
    """
    with path.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {'symbol', 'start'} <= set(reader.fieldnames):
            raise DataQualityError(f'{path} needs at least the columns symbol,start')
        rows = list(reader)

    known = {record.symbol: record for record in db.read_universe_symbols()}
    parsed: list[tuple[Membership, SymbolRecord | None]] = []
    for number, row in enumerate(rows, start=2):
        symbol = canonical(row['symbol'])
        try:
            start = date.fromisoformat(row['start'].strip())
            end_text = (row.get('end') or '').strip()
            end = date.fromisoformat(end_text) if end_text else None
        except ValueError as exc:
            raise DataQualityError(f'{path} line {number}: bad date ({exc})') from exc
        if end is not None and end <= start:
            raise DataQualityError(f'{path} line {number}: end {end} is not after start {start}')

        record: SymbolRecord | None = None
        if symbol not in known:
            record = SymbolRecord(
                symbol=symbol,
                name=(row.get('name') or '').strip(),
                kind=InstrumentKind.STOCK,
                sector=(row.get('sector') or '').strip() or None,
            )
        parsed.append((Membership(symbol, tag.lower(), start, end, CSV), record))

    now = utc_now()
    for membership, record in parsed:
        if record is not None:
            db.upsert_universe_symbol(record, updated_at=now)
            known[record.symbol] = record
        db.add_membership(membership)
    return len(parsed)
