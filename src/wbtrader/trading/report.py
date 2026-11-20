"""Trade-by-trade backtest report.

Turns the round trips a backtest produced into a flat table for spreadsheets or
pandas, with the fields that help explain *why* a model made or lost money:
holding time, how far each trade went for and against it, commission drag, and
the strategy's stated reason for entering and exiting.

Positions still open when the replay ended are included as ``OPEN`` rows, valued
at their last marked price, so the report reconciles with the headline equity.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from wbtrader.core.enums import Side
from wbtrader.core.models import ZERO, BacktestStats, ClosedTrade, Position

COLUMNS: tuple[str, ...] = (
    'trade_id',
    'symbol',
    'direction',
    'status',
    'quantity',
    'opened_at',
    'closed_at',
    'holding_hours',
    'entry_price',
    'exit_price',
    'entry_value',
    'gross_pnl',
    'entry_commission',
    'exit_commission',
    'total_commission',
    'dividends',
    'net_pnl',
    'return_pct',
    'max_favourable_pct',
    'max_adverse_pct',
    'cumulative_net_pnl',
    'entry_reason',
    'exit_reason',
)
"""Output columns, in order."""

SUPPORTED_SUFFIXES = ('.csv', '.json')


@dataclass(frozen=True, slots=True)
class TradeRow:
    """One line of the report: a closed round trip or a still-open position."""

    trade_id: int
    symbol: str
    direction: str
    status: str
    quantity: Decimal
    opened_at: datetime | None
    closed_at: datetime | None
    entry_price: Decimal
    exit_price: Decimal
    gross_pnl: Decimal
    entry_commission: Decimal
    exit_commission: Decimal
    dividends: Decimal
    max_favourable_pct: float
    max_adverse_pct: float
    cumulative_net_pnl: Decimal
    entry_reason: str
    exit_reason: str

    @property
    def total_commission(self) -> Decimal:
        """Commission paid on this trade so far."""
        return self.entry_commission + self.exit_commission

    @property
    def net_pnl(self) -> Decimal:
        """Profit plus dividends received, after commission."""
        return self.gross_pnl + self.dividends - self.total_commission

    @property
    def entry_value(self) -> Decimal:
        """Cost of the quantity at the entry price."""
        return self.quantity * self.entry_price

    @property
    def return_pct(self) -> float:
        """Net return on the entry value, in percent."""
        if self.entry_value <= ZERO:
            return 0.0
        return float(self.net_pnl / self.entry_value * 100)

    @property
    def holding_hours(self) -> float | None:
        """Hours between open and close; ``None`` when either time is unknown."""
        if self.opened_at is None or self.closed_at is None:
            return None
        return (self.closed_at - self.opened_at).total_seconds() / 3600.0

    def as_record(self) -> dict[str, str | int | float | None]:
        """Return the row as plain values keyed by :data:`COLUMNS`."""
        hours = self.holding_hours
        return {
            'trade_id': self.trade_id,
            'symbol': self.symbol,
            'direction': self.direction,
            'status': self.status,
            'quantity': _num(self.quantity),
            'opened_at': self.opened_at.isoformat() if self.opened_at else None,
            'closed_at': self.closed_at.isoformat() if self.closed_at else None,
            'holding_hours': round(hours, 2) if hours is not None else None,
            'entry_price': _num(self.entry_price),
            'exit_price': _num(self.exit_price),
            'entry_value': _num(self.entry_value),
            'gross_pnl': _num(self.gross_pnl),
            'entry_commission': _num(self.entry_commission),
            'exit_commission': _num(self.exit_commission),
            'total_commission': _num(self.total_commission),
            'dividends': _num(self.dividends),
            'net_pnl': _num(self.net_pnl),
            'return_pct': round(self.return_pct, 4),
            'max_favourable_pct': round(self.max_favourable_pct, 4),
            'max_adverse_pct': round(self.max_adverse_pct, 4),
            'cumulative_net_pnl': _num(self.cumulative_net_pnl),
            'entry_reason': self.entry_reason,
            'exit_reason': self.exit_reason,
        }


def _num(value: Decimal) -> float:
    """Round money to cents-of-a-cent precision for output."""
    return float(round(value, 6))


def _direction(side: Side) -> str:
    """Name the direction of a position from the side that opened it."""
    return 'LONG' if side is Side.BUY else 'SHORT'


def _closed_row(trade_id: int, trade: ClosedTrade, cumulative: Decimal) -> TradeRow:
    """Build a report row from a closed round trip."""
    return TradeRow(
        trade_id=trade_id,
        symbol=trade.symbol,
        direction=_direction(trade.side),
        status='CLOSED',
        quantity=trade.quantity,
        opened_at=trade.opened_at,
        closed_at=trade.closed_at,
        entry_price=trade.entry_price,
        exit_price=trade.exit_price,
        gross_pnl=trade.profit,
        entry_commission=trade.entry_commission,
        exit_commission=trade.exit_commission,
        dividends=trade.dividends,
        max_favourable_pct=trade.max_favourable_pct,
        max_adverse_pct=trade.max_adverse_pct,
        cumulative_net_pnl=cumulative,
        entry_reason=trade.entry_reason,
        exit_reason=trade.exit_reason,
    )


def _open_row(trade_id: int, position: Position, cumulative: Decimal) -> TradeRow:
    """Build a report row from a position that was still open at the end."""
    quantity = abs(position.quantity)
    entry = position.average_price
    is_long = position.is_long
    mark = position.last_price
    gross = (mark - entry) * quantity * (1 if is_long else -1)
    if is_long:
        favourable, adverse = position.peak_price - entry, entry - position.trough_price
    else:
        favourable, adverse = entry - position.trough_price, position.peak_price - entry
    return TradeRow(
        trade_id=trade_id,
        symbol=position.symbol,
        direction='LONG' if is_long else 'SHORT',
        status='OPEN',
        quantity=quantity,
        opened_at=position.opened_at,
        closed_at=None,
        entry_price=entry,
        exit_price=mark,
        gross_pnl=gross,
        entry_commission=position.open_commission,
        exit_commission=ZERO,
        dividends=position.dividends,
        max_favourable_pct=float(max(favourable, ZERO) / entry * 100) if entry > ZERO else 0.0,
        max_adverse_pct=float(max(adverse, ZERO) / entry * 100) if entry > ZERO else 0.0,
        cumulative_net_pnl=cumulative + gross + position.dividends - position.open_commission,
        entry_reason=position.entry_reason,
        exit_reason='',
    )


def build_rows(stats: BacktestStats) -> list[TradeRow]:
    """Assemble report rows, closed trades first in closing order, then open ones.

    Args:
        stats: Statistics from :func:`~wbtrader.trading.backtest.run_backtest`.

    Returns:
        One row per trade, with a running net P&L.
    """
    rows: list[TradeRow] = []
    cumulative = ZERO
    for trade in stats.trades:
        cumulative += trade.net_profit
        rows.append(_closed_row(len(rows) + 1, trade, cumulative))
    for position in stats.open_positions:
        row = _open_row(len(rows) + 1, position, cumulative)
        cumulative = row.cumulative_net_pnl
        rows.append(row)
    return rows


def write_report(stats: BacktestStats, path: Path) -> int:
    """Write the trade report to ``path``; the format follows the file suffix.

    Args:
        stats: Statistics from a completed backtest.
        path: Destination, ending in ``.csv`` or ``.json``.

    Returns:
        The number of trades written.

    Raises:
        ValueError: If the suffix is not one of :data:`SUPPORTED_SUFFIXES`.
    """
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f'Unsupported report format {path.suffix!r}; use .csv or .json')

    records = [row.as_record() for row in build_rows(stats)]
    path.parent.mkdir(parents=True, exist_ok=True)

    if suffix == '.json':
        path.write_text(json.dumps(records, indent=2) + '\n', encoding='utf-8')
    else:
        with path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(_blank_none(record) for record in records)
    return len(records)


def _blank_none(record: dict[str, str | int | float | None]) -> dict[str, str | int | float]:
    """Replace ``None`` with an empty cell for CSV output."""
    return {key: ('' if value is None else value) for key, value in record.items()}
