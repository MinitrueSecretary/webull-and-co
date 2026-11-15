"""Trade-by-trade backtest report."""

from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path

import pytest

from conftest import make_series
from wbtrader.core.config import AppConfig, DataConfig, PaperConfig, RiskConfig
from wbtrader.core.enums import Timespan
from wbtrader.core.models import BacktestStats
from wbtrader.strategy.sma_crossover import SmaCrossoverStrategy
from wbtrader.trading.backtest import run_backtest
from wbtrader.trading.report import COLUMNS, build_rows, write_report


@pytest.fixture
def stats() -> BacktestStats:
    """A backtest with costs, so every report column carries real values."""
    config = AppConfig(
        paper=PaperConfig(
            starting_cash=Decimal('100000'),
            slippage_bps=Decimal('0'),
            commission_pct=Decimal('0.10'),
        ),
        data=DataConfig(timespan=Timespan.D, warmup_bars=5),
        risk=RiskConfig(
            max_order_notional=None,
            max_position_notional=None,
            max_gross_exposure=None,
            max_open_orders=None,
            max_orders_per_day=None,
            max_daily_loss=None,
        ),
    )
    closes = [100.0 + 20.0 * ((i // 15) % 2) + (i % 5) for i in range(120)]
    strategy = SmaCrossoverStrategy(fast_period=3, slow_period=8)
    return run_backtest(strategy, {'TEST': make_series(closes)}, config)


class TestRows:
    def test_every_closed_trade_becomes_a_row(self, stats: BacktestStats) -> None:
        rows = build_rows(stats)
        closed = [row for row in rows if row.status == 'CLOSED']

        assert stats.trades
        assert len(closed) == len(stats.trades)
        assert [row.trade_id for row in rows] == list(range(1, len(rows) + 1))

    def test_net_pnl_is_gross_less_commission(self, stats: BacktestStats) -> None:
        for row in build_rows(stats):
            assert row.net_pnl == row.gross_pnl - row.total_commission
            assert row.total_commission > Decimal('0')

    def test_report_commission_reconciles_with_the_headline_figure(
        self, stats: BacktestStats
    ) -> None:
        total = sum((row.total_commission for row in build_rows(stats)), Decimal('0'))
        assert total == stats.total_commission

    def test_cumulative_pnl_ends_at_the_equity_change(self, stats: BacktestStats) -> None:
        last = build_rows(stats)[-1]
        assert last.cumulative_net_pnl == stats.ending_equity - stats.starting_equity

    def test_entry_reasons_come_from_the_strategy(self, stats: BacktestStats) -> None:
        assert all(row.entry_reason for row in build_rows(stats))


class TestWriteReport:
    def test_csv_has_the_documented_columns(self, stats: BacktestStats, tmp_path: Path) -> None:
        path = tmp_path / 'sub' / 'trades.csv'
        written = write_report(stats, path)

        with path.open(newline='') as handle:
            reader = csv.DictReader(handle)
            records = list(reader)
        assert reader.fieldnames == list(COLUMNS)
        assert len(records) == written

    def test_json_round_trips(self, stats: BacktestStats, tmp_path: Path) -> None:
        path = tmp_path / 'trades.json'
        written = write_report(stats, path)

        records = json.loads(path.read_text())
        assert len(records) == written
        assert set(records[0]) == set(COLUMNS)

    def test_unknown_suffix_is_rejected(self, stats: BacktestStats, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match='Unsupported report format'):
            write_report(stats, tmp_path / 'trades.txt')
