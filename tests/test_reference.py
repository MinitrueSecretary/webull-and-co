"""Universe reference data: parsing, refreshing, point-in-time membership, wiring."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest
import yaml

from conftest import make_bar
from wbtrader.broker.paper_broker import PaperBroker
from wbtrader.core.config import AppConfig, PaperConfig, RiskConfig
from wbtrader.core.enums import SignalAction, Timespan
from wbtrader.core.errors import DataQualityError
from wbtrader.core.models import Bar, Signal
from wbtrader.data.db import MarketDB
from wbtrader.reference.config import UniverseConfig, load_universe_config
from wbtrader.reference.history import import_membership_csv
from wbtrader.reference.models import UNKNOWN_START, InstrumentKind, Membership, SymbolRecord
from wbtrader.reference.refresh import refresh_universe
from wbtrader.reference.sources import Constituent, parse_sp500_html
from wbtrader.reference.symbols import canonical, venue_symbol
from wbtrader.reference.view import ReferenceData
from wbtrader.strategy.base import Strategy, StrategyContext
from wbtrader.trading.backtest import ReplayFeed
from wbtrader.trading.engine import TradingEngine
from wbtrader.trading.portfolio import Portfolio

T0 = datetime(2024, 6, 1, tzinfo=UTC)
T1 = datetime(2024, 7, 1, tzinfo=UTC)


def row(symbol: str, sector: str = 'Tech', added: date | None = date(2010, 1, 4)) -> Constituent:
    return Constituent(symbol, f'{symbol} Inc', sector, 'Software', added)


def db() -> MarketDB:
    return MarketDB(Path(':memory:'))


class TestSymbols:
    def test_canonical_uses_the_yahoo_style(self) -> None:
        assert canonical(' brk.b ') == 'BRK-B'
        assert canonical('BF/B') == 'BF-B'
        assert canonical('AAPL') == 'AAPL'

    def test_venue_symbol_passes_through_until_webull_is_verified(self) -> None:
        assert venue_symbol('BRK.B', 'webull') == 'BRK-B'


class TestUniverseConfig:
    def test_the_shipped_file_is_valid(self) -> None:
        config = load_universe_config(Path('config/universe.yaml'))
        symbols = {e.symbol for e in config.etfs}
        assert {'SPY', 'XLK', 'SGOV', 'GLD'} <= symbols
        assert all(e.sector for e in config.etfs)

    def test_missing_file_is_an_empty_universe(self, tmp_path: Path) -> None:
        assert load_universe_config(tmp_path / 'nope.yaml') == UniverseConfig()

    def test_symbols_and_tags_are_normalised(self, tmp_path: Path) -> None:
        path = tmp_path / 'u.yaml'
        path.write_text(
            yaml.safe_dump(
                {'etfs': [{'symbol': 'brk.b', 'sector': 'X', 'tags': [' Broad ', 'broad']}]}
            )
        )
        entry = load_universe_config(path).etfs[0]
        assert entry.symbol == 'BRK-B' and entry.tags == ['broad']

    def test_duplicate_symbols_are_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / 'u.yaml'
        path.write_text(
            yaml.safe_dump(
                {
                    'etfs': [{'symbol': 'AAA', 'sector': 'X'}],
                    'extras': [{'symbol': 'AAA', 'sector': 'X'}],
                }
            )
        )
        with pytest.raises(ValueError, match='more than once'):
            load_universe_config(path)

    def test_an_etf_cannot_be_a_stock(self, tmp_path: Path) -> None:
        path = tmp_path / 'u.yaml'
        path.write_text(
            yaml.safe_dump({'etfs': [{'symbol': 'AAA', 'sector': 'X', 'kind': 'STOCK'}]})
        )
        with pytest.raises(ValueError, match='STOCK'):
            load_universe_config(path)

    def test_a_non_mapping_file_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / 'u.yaml'
        path.write_text('- just\n- a list\n')
        with pytest.raises(ValueError, match='mapping'):
            load_universe_config(path)


def sp_html(rows: int = 500, sectors: int = 11, *, drop: str | None = None) -> str:
    frame = pd.DataFrame(
        {
            'Symbol': [f'S{i}' for i in range(rows)],
            'Security': [f'Company {i}' for i in range(rows)],
            'GICS Sector': [f'Sector {i % sectors}' for i in range(rows)],
            'GICS Sub-Industry': ['Software'] * rows,
            'Date added': ['2010-01-04'] * rows,
        }
    )
    frame.loc[0, 'Symbol'] = 'BRK.B'
    frame.loc[1, 'Date added'] = 'not a date'
    if drop:
        frame = frame.drop(columns=[drop])
    return str(frame.to_html(index=False))


class TestSp500Parser:
    def test_parses_rows_dates_and_symbols(self) -> None:
        rows = parse_sp500_html(sp_html())
        assert len(rows) == 500
        assert rows[0].symbol == 'BRK-B'  # normalised
        assert rows[0].date_added == date(2010, 1, 4)
        assert rows[1].date_added is None  # unreadable date -> unknown, not a crash
        assert rows[2].sector == 'Sector 2'

    def test_missing_column_fails_loudly(self) -> None:
        with pytest.raises(DataQualityError, match='not found'):
            parse_sp500_html(sp_html(drop='GICS Sector'))

    def test_a_short_table_is_rejected(self) -> None:
        with pytest.raises(DataQualityError, match='only 100 rows'):
            parse_sp500_html(sp_html(rows=100))

    def test_too_few_sectors_is_rejected(self) -> None:
        with pytest.raises(DataQualityError, match='sectors'):
            parse_sp500_html(sp_html(sectors=3))

    def test_a_page_with_no_tables_is_rejected(self) -> None:
        with pytest.raises(DataQualityError, match='No tables'):
            parse_sp500_html('<html><body><p>nothing here</p></body></html>')

    def test_duplicate_symbols_are_rejected(self) -> None:
        html = sp_html().replace('>S5<', '>S6<', 1)
        with pytest.raises(DataQualityError, match='twice'):
            parse_sp500_html(html)


class TestRefresh:
    def test_first_snapshot_records_members_from_their_date_added(self) -> None:
        with db() as store:
            report = refresh_universe(
                store,
                [row('AAA', added=date(2005, 3, 1)), row('BBB', added=None)],
                UniverseConfig(),
                now=T0,
            )
            assert report.joined == ['AAA', 'BBB'] and report.total_sp500 == 2
            starts = {m.symbol: m.member_from for m in store.read_memberships()}
        assert starts == {'AAA': date(2005, 3, 1), 'BBB': UNKNOWN_START}

    def test_a_vanished_symbol_gets_its_membership_closed(self) -> None:
        with db() as store:
            refresh_universe(store, [row('AAA'), row('BBB')], UniverseConfig(), now=T0)
            report = refresh_universe(store, [row('AAA'), row('CCC')], UniverseConfig(), now=T1)
            assert report.removed == ['BBB'] and report.joined == ['CCC']
            ended = {m.symbol: m.member_to for m in store.read_memberships()}
        assert ended == {'AAA': None, 'BBB': date(2024, 7, 1), 'CCC': None}

    def test_a_returning_symbol_gets_a_new_interval(self) -> None:
        with db() as store:
            refresh_universe(store, [row('AAA'), row('BBB')], UniverseConfig(), now=T0)
            refresh_universe(store, [row('AAA')], UniverseConfig(), now=T1)
            later = datetime(2024, 9, 1, tzinfo=UTC)
            refresh_universe(
                store,
                [row('AAA'), row('BBB', added=date(2024, 8, 15))],
                UniverseConfig(),
                now=later,
            )
            intervals = [m for m in store.read_memberships() if m.symbol == 'BBB']
        assert [(m.member_from, m.member_to) for m in intervals] == [
            (date(2010, 1, 4), date(2024, 7, 1)),
            (date(2024, 8, 15), None),
        ]

    def test_a_repeat_refresh_changes_nothing(self) -> None:
        with db() as store:
            refresh_universe(store, [row('AAA')], UniverseConfig(), now=T0)
            report = refresh_universe(store, [row('AAA')], UniverseConfig(), now=T1)
            assert report.joined == [] and report.removed == []
            assert len(store.read_memberships()) == 1
            assert len(store.read_universe_snapshots()) == 2

    def test_config_etfs_and_extras_are_applied_with_tags(self) -> None:
        config = UniverseConfig.model_validate(
            {
                'etfs': [{'symbol': 'SPY', 'sector': 'Broad Market', 'tags': ['benchmark']}],
                'extras': [{'symbol': 'ASML', 'sector': 'Information Technology'}],
            }
        )
        with db() as store:
            report = refresh_universe(store, None, config, now=T0)
            ref = ReferenceData.load(store)
        assert report.config_symbols == 2
        assert ref.tags_of('SPY') == {'etf', 'benchmark'}
        assert ref.tags_of('ASML') == {'extra'}
        assert ref.sector_of('SPY') == 'Broad Market'

    def test_removing_an_etf_from_the_config_closes_it(self) -> None:
        both = UniverseConfig.model_validate(
            {'etfs': [{'symbol': 'AAA', 'sector': 'X'}, {'symbol': 'BBB', 'sector': 'X'}]}
        )
        one = UniverseConfig.model_validate({'etfs': [{'symbol': 'AAA', 'sector': 'X'}]})
        with db() as store:
            refresh_universe(store, None, both, now=T0)
            refresh_universe(store, None, one, now=T1)
            ref = ReferenceData.load(store)
        assert ref.is_member('AAA', date(2024, 8, 1)) and not ref.is_member('BBB', date(2024, 8, 1))
        assert ref.is_member('BBB', date(2024, 6, 15))

    def test_config_only_refresh_leaves_index_membership_alone(self) -> None:
        with db() as store:
            refresh_universe(store, [row('AAA')], UniverseConfig(), now=T0)
            refresh_universe(store, None, UniverseConfig(), now=T1)
            assert store.read_memberships()[0].member_to is None

    def test_leveraged_funds_and_listed_exclusions_are_barred(self) -> None:
        config = UniverseConfig.model_validate(
            {
                'etfs': [{'symbol': 'TQQQ', 'sector': 'Broad Market', 'kind': 'LEVERAGED_ETF'}],
                'exclude': ['bbb'],
            }
        )
        with db() as store:
            refresh_universe(store, [row('AAA'), row('BBB')], config, now=T0)
            ref = ReferenceData.load(store)
        day = date(2024, 6, 2)
        assert not ref.is_member('TQQQ', day) and not ref.is_member('BBB', day)
        assert ref.is_member('AAA', day)
        assert 'TQQQ' not in ref.symbols_ever() and 'BBB' not in ref.symbols_ever()

    def test_config_sector_overrides_the_index_sector_for_an_extra(self) -> None:
        config = UniverseConfig.model_validate(
            {'extras': [{'symbol': 'AAA', 'sector': 'Override'}]}
        )
        with db() as store:
            refresh_universe(store, [row('AAA', sector='Tech')], config, now=T0)
            assert ReferenceData.load(store).sector_of('AAA') == 'Override'


def reference(
    memberships: Sequence[Membership], symbols: Sequence[SymbolRecord] | None = None
) -> ReferenceData:
    names = {m.symbol for m in memberships}
    records = symbols or [SymbolRecord(s, s, InstrumentKind.STOCK, 'Tech') for s in sorted(names)]
    return ReferenceData(records, memberships)


class TestPointInTimeView:
    ref = reference(
        [
            Membership('NEW', 'sp500', date(2015, 1, 1), None, 'wikipedia'),
            Membership('GONE', 'sp500', date(2000, 1, 1), date(2012, 6, 1), 'csv'),
            Membership('SPY', 'etf', UNKNOWN_START, None, 'config'),
        ]
    )

    def test_membership_is_checked_against_the_date(self) -> None:
        assert not self.ref.is_member('NEW', date(2014, 12, 31))
        assert self.ref.is_member('NEW', date(2015, 1, 1))
        assert self.ref.is_member('GONE', date(2012, 5, 31))
        assert not self.ref.is_member('GONE', date(2012, 6, 1))  # first day out

    def test_datetimes_are_accepted(self) -> None:
        assert self.ref.is_member('NEW', datetime(2020, 1, 1, 15, 30, tzinfo=UTC))

    def test_tag_filter(self) -> None:
        assert self.ref.is_member('SPY', date(2020, 1, 1), tag='etf')
        assert not self.ref.is_member('SPY', date(2020, 1, 1), tag='sp500')

    def test_members_on_a_date(self) -> None:
        assert self.ref.members(date(2011, 1, 1)) == ['GONE', 'SPY']
        assert self.ref.members(date(2013, 1, 1)) == ['SPY']
        assert self.ref.members(date(2020, 1, 1), ['sp500']) == ['NEW']
        assert self.ref.members(date(2020, 1, 1)) == ['NEW', 'SPY']

    def test_symbols_ever_includes_names_that_have_since_left(self) -> None:
        assert self.ref.symbols_ever(['sp500']) == ['GONE', 'NEW']

    def test_unknown_symbols_are_not_members(self) -> None:
        assert not self.ref.is_member('NOPE', date(2020, 1, 1))
        assert self.ref.sector_of('NOPE') is None

    def test_lookups_normalise_the_symbol(self) -> None:
        ref = reference(
            [Membership('BRK-B', 'sp500', UNKNOWN_START, None, 'wikipedia')],
            [SymbolRecord('BRK-B', 'Berkshire', InstrumentKind.STOCK, 'Financials')],
        )
        assert ref.sector_of('brk.b') == 'Financials' and ref.is_member('BRK.B', date(2020, 1, 1))

    def test_expand_tokens(self) -> None:
        assert self.ref.expand(['@sp500', 'spy', 'new']) == ['GONE', 'NEW', 'SPY']

    def test_an_unknown_token_is_an_error(self) -> None:
        with pytest.raises(ValueError, match='tagged'):
            self.ref.expand(['@nothing'])

    def test_empty_reference(self) -> None:
        assert ReferenceData([], []).is_empty and not self.ref.is_empty


class TestHistoryImport:
    def write(self, tmp_path: Path, body: str) -> Path:
        path = tmp_path / 'h.csv'
        path.write_text(body)
        return path

    def test_imports_intervals_and_creates_unknown_symbols(self, tmp_path: Path) -> None:
        path = self.write(
            tmp_path,
            'symbol,start,end,sector,name\nLEH,1995-01-01,2008-09-15,Financials,Lehman\nAAA,2001-01-01,,,\n',
        )
        with db() as store:
            assert import_membership_csv(store, path) == 2
            ref = ReferenceData.load(store)
        assert ref.is_member('LEH', date(2007, 1, 1)) and not ref.is_member('LEH', date(2009, 1, 1))
        assert ref.sector_of('LEH') == 'Financials'
        assert ref.sector_of('AAA') is None  # no sector given

    @pytest.mark.parametrize(
        ('body', 'message'),
        [
            ('symbol,start,end\nAAA,2020-13-45,\n', 'bad date'),
            ('symbol,start,end\nAAA,2020-01-01,2019-01-01\n', 'not after start'),
            ('ticker,begin\nAAA,2020-01-01\n', 'symbol,start'),
        ],
    )
    def test_a_bad_file_imports_nothing(self, tmp_path: Path, body: str, message: str) -> None:
        good = 'symbol,start,end\nOK,2000-01-01,\n'
        path = self.write(tmp_path, good + body.split('\n', 1)[1] if 'ticker' not in body else body)
        with db() as store, pytest.raises(DataQualityError, match=message):
            import_membership_csv(store, path)
        with db() as store:
            assert store.read_memberships() == []

    def test_imported_intervals_are_not_closed_by_a_later_refresh(self, tmp_path: Path) -> None:
        path = self.write(tmp_path, 'symbol,start,end\nOLD,2000-01-01,\n')
        with db() as store:
            import_membership_csv(store, path)
            refresh_universe(store, [row('AAA')], UniverseConfig(), now=T0)
            old = [m for m in store.read_memberships() if m.symbol == 'OLD']
        assert old[0].member_to is None


class TestSchemaMigration:
    def test_a_v1_database_gains_the_universe_tables_and_keeps_its_bars(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / 'market.db'
        with MarketDB(path) as store:
            store.upsert_bars('s', 'AAA', Timespan.D, [make_bar(5, symbol='AAA')])
        conn = sqlite3.connect(path)
        for table in ('universe_symbols', 'universe_membership', 'universe_snapshots'):
            conn.execute(f'DROP TABLE {table}')
        conn.execute('PRAGMA user_version = 1')
        conn.commit()
        conn.close()

        with MarketDB(path) as store:
            assert store.read_universe_symbols() == []
            assert len(store.read_bars('s', 'AAA', Timespan.D)) == 1
        conn = sqlite3.connect(path)
        assert conn.execute('PRAGMA user_version').fetchone()[0] == 2
        conn.close()


class Probe(Strategy):
    """Enters whatever it is told to, and records what the reference says."""

    name = 'probe'

    def __init__(self, enter: Sequence[str]) -> None:
        super().__init__()
        self._enter = list(enter)
        self._done = False
        self.sectors: dict[str, str | None] = {}

    def on_bars(self, bars: Mapping[str, Bar], ctx: StrategyContext) -> list[Signal]:
        if ctx.reference is not None:
            self.sectors = {s: ctx.reference.sector_of(s) for s in bars}
        if self._done:
            return []
        self._done = True
        return [
            Signal(symbol=s, action=SignalAction.ENTER_LONG, target_quantity=Decimal(5))
            for s in self._enter
        ]


class TestEngineWiring:
    def run(self, ref: ReferenceData | None, cap: int | None) -> tuple[TradingEngine, Probe]:
        cfg = AppConfig(
            paper=PaperConfig(starting_cash=Decimal(100_000), slippage_bps=Decimal(0)),
            risk=RiskConfig(
                max_order_notional=None,
                max_position_notional=None,
                max_gross_exposure=None,
                max_open_orders=None,
                max_orders_per_day=None,
                max_daily_loss=None,
                max_per_sector=cap,
            ),
        )
        series = {
            s: [make_bar(50, symbol=s, index=i) for i in range(6)] for s in ('AAA', 'BBB', 'CCC')
        }
        feed = ReplayFeed(series, 0)
        strategy = Probe(['AAA', 'BBB', 'CCC'])
        engine = TradingEngine(
            strategy=strategy,
            feed=feed,
            broker=PaperBroker(cfg.paper),
            portfolio=Portfolio(cash=cfg.paper.starting_cash),
            config=cfg,
            reference=ref,
        )
        engine.set_context(StrategyContext(engine.portfolio, {}, symbols=feed.symbols))
        engine.run(install_signal_handlers=False)
        return engine, strategy

    def reference(self) -> ReferenceData:
        return ReferenceData(
            [
                SymbolRecord('AAA', 'a', InstrumentKind.STOCK, 'Tech'),
                SymbolRecord('BBB', 'b', InstrumentKind.STOCK, 'Tech'),
                SymbolRecord('CCC', 'c', InstrumentKind.STOCK, None),
            ],
            [],
        )

    def test_the_strategy_sees_the_reference(self) -> None:
        _, strategy = self.run(self.reference(), None)
        assert strategy.sectors == {'AAA': 'Tech', 'BBB': 'Tech', 'CCC': None}

    def test_the_reference_supplies_sectors_to_the_sector_cap(self) -> None:
        engine, _ = self.run(self.reference(), 1)
        held = {s for s in ('AAA', 'BBB', 'CCC') if engine.portfolio.quantity_of(s) > 0}
        # AAA fills the Tech slot; BBB is over the cap; CCC has no sector so is blocked.
        assert held == {'AAA'}

    def test_without_a_reference_the_cap_blocks_everything_as_unknown(self) -> None:
        engine, _ = self.run(None, 1)
        assert all(engine.portfolio.quantity_of(s) == 0 for s in ('AAA', 'BBB', 'CCC'))
