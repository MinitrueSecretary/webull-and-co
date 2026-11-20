"""Command-line interface.

Commands, in the order you would normally reach for them:

* ``strategies`` — list what is registered
* ``fetch``      — download OHLCV bars (Webull or yfinance) into the ``data`` folder
* ``backtest``   — replay history; uses stored bars first, fetching only on a miss
* ``accounts`` / ``quote`` / ``positions`` — read-only sanity checks
* ``run``        — trade, in paper mode unless ``--live`` is passed
* ``flatten``    — close every open position
"""

from __future__ import annotations

import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from wbtrader import __version__
from wbtrader.api.client import WebullClient
from wbtrader.broker.base import build_broker
from wbtrader.broker.serialise import new_client_order_id
from wbtrader.broker.webull_broker import WebullBroker
from wbtrader.core.config import AppConfig, StrategyConfig, load_config, load_settings
from wbtrader.core.enums import Category, OrderType, Side, Timespan
from wbtrader.core.errors import WbTraderError
from wbtrader.core.logging_setup import configure_logging
from wbtrader.core.models import BacktestStats, OrderRequest
from wbtrader.data.adjust import PriceView
from wbtrader.data.cache import DataSource, load_bars_multi, read_series, warmup_start
from wbtrader.data.db import MarketDB
from wbtrader.data.feed import build_feed
from wbtrader.data.store import DEFAULT_DATA_DIR, write_bars
from wbtrader.data.update import YAHOO, update_symbols
from wbtrader.data.validate import soft_findings
from wbtrader.reference.config import DEFAULT_UNIVERSE_PATH, load_universe_config
from wbtrader.reference.history import import_membership_csv
from wbtrader.reference.refresh import refresh_universe
from wbtrader.reference.sources import fetch_sp500
from wbtrader.reference.view import ReferenceData
from wbtrader.strategy.base import Strategy, StrategyContext
from wbtrader.strategy.registry import available, get_strategy
from wbtrader.trading.backtest import format_stats, run_backtest
from wbtrader.trading.comparison import build_comparison, format_comparison
from wbtrader.trading.engine import TradingEngine
from wbtrader.trading.portfolio import Portfolio
from wbtrader.trading.report import SUPPORTED_SUFFIXES, write_report

app = typer.Typer(
    name='wbtrader',
    help='Algorithmic trading on the Webull OpenAPI.',
    no_args_is_help=True,
    add_completion=False,
    context_settings={'help_option_names': ['-h', '--help']},
)

data_app = typer.Typer(
    help='Maintain the local market-data store.',
    no_args_is_help=True,
    context_settings={'help_option_names': ['-h', '--help']},
)
app.add_typer(data_app, name='data')

universe_app = typer.Typer(
    help='Maintain the trading universe: constituents, sectors, ETFs.',
    no_args_is_help=True,
    context_settings={'help_option_names': ['-h', '--help']},
)
app.add_typer(universe_app, name='universe')

logger = logging.getLogger(__name__)

_TOLERANT_ABOVE = 12
"""Symbol lists longer than this skip unloadable symbols instead of aborting."""

ConfigOption = Annotated[
    Path | None,
    typer.Option('--config', '-c', help='Path to the YAML config file.'),
]
LogLevelOption = Annotated[
    str | None,
    typer.Option('--log-level', help='Console log level: DEBUG, INFO, WARNING, ERROR.'),
]

DataSourceOption = Annotated[
    DataSource,
    typer.Option('--source', help='Where to fetch bars from when not stored locally.'),
]
DataDirOption = Annotated[
    Path,
    typer.Option('--data-dir', help='Folder holding downloaded bars.'),
]
BacktestStartOption = Annotated[
    datetime | None,
    typer.Option(
        '--start',
        formats=['%Y-%m-%d'],
        help=(
            'First date to trade (YYYY-MM-DD). Earlier bars are loaded automatically '
            "as warm-up for the strategy's lookbacks. Overrides --count."
        ),
    ),
]
StartOption = Annotated[
    datetime | None,
    typer.Option(
        '--start',
        formats=['%Y-%m-%d'],
        help='Earliest date to load (YYYY-MM-DD). Overrides --count.',
    ),
]


def _as_utc(value: datetime | None) -> datetime | None:
    """Treat a naive command-line date as UTC midnight."""
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _bootstrap(config_path: Path | None, log_level: str | None) -> AppConfig:
    """Load config and set up logging before any SDK client is built.

    Args:
        config_path: Optional config file override.
        log_level: Optional console log level override.

    Returns:
        The validated application configuration.
    """
    config = load_config(config_path)
    configure_logging(log_level or config.log_level, log_file=Path('logs/wbtrader.log'))
    return config


def _client() -> WebullClient:
    """Build an authenticated client from the environment.

    Returns:
        The client.

    Raises:
        typer.Exit: If credentials are missing.
    """
    settings = load_settings()
    try:
        settings.require_credentials()
    except ValueError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    return WebullClient(settings)


def _comparison_text(
    stats: BacktestStats,
    *,
    source: DataSource,
    data_dir: Path,
    timespan: Timespan,
    risk_free: str,
) -> str:
    """Build the benchmark comparison, fetching SPY, IEF and the risk-free series as needed.

    Args:
        stats: The completed backtest.
        source: Where bars come from; adjusted benchmarks need the yfinance store.
        data_dir: Folder holding the market-data store.
        timespan: Bar interval.
        risk_free: Ticker of the risk-free yield series.

    Returns:
        The comparison report, or a one-line explanation if it cannot be built.
    """
    if not stats.equity_curve:
        return ''
    if source is not DataSource.YFINANCE:
        return '\nBenchmark comparison needs --source yfinance (dividend-adjusted prices).'

    wanted = ['SPY', 'IEF', risk_free]
    failures: dict[str, str] = {}
    try:
        loaded = load_bars_multi(
            wanted,
            source=source,
            data_dir=data_dir,
            timespan=timespan,
            start=stats.equity_curve[0][0],
            view=PriceView.TOTAL_RETURN,
            failures=failures,
        )
    except WbTraderError as exc:
        return f'\nBenchmark comparison skipped: {exc}'

    series = {sym: [(b.timestamp, float(b.close)) for b in bars] for sym, bars in loaded.items()}
    comparison = build_comparison(
        stats,
        {name: series.get(name, []) for name in ('SPY', 'IEF')},
        risk_free_yields_pct=series.get(risk_free.upper()) or None,
        periods_per_year=timespan.bars_per_year,
    )
    for symbol, reason in failures.items():
        comparison.notes.append(f'{symbol} could not be loaded ({reason}).')
    return format_comparison(comparison)


def _load_reference(data_dir: Path) -> ReferenceData | None:
    """Load the stored universe, if a refresh has ever been run.

    Args:
        data_dir: Folder holding the market-data store.

    Returns:
        The reference data, or ``None`` when no universe is stored.
    """
    with MarketDB.in_dir(data_dir) as db:
        reference = ReferenceData.load(db)
    return None if reference.is_empty else reference


def _resolve_strategy(
    config: AppConfig,
    name: str,
    symbols_csv: str | None,
    reference: ReferenceData | None = None,
) -> tuple[Strategy, StrategyConfig]:
    """Build a strategy instance from config, with optional symbol override.

    Falls back to registry defaults when the strategy has no config block, so a
    freshly written strategy is runnable before it is configured.

    Args:
        config: Application configuration.
        name: Strategy name, either a config key or a registry name.
        symbols_csv: Comma-separated symbol override from the command line.
        reference: Universe data, used to expand ``@tag`` entries such as ``@sp500``.

    Returns:
        The instantiated strategy and the configuration used to build it.

    Raises:
        typer.Exit: If no symbols can be determined, or a token cannot be expanded.
    """
    entry = config.strategies.get(name)
    if entry is None:
        entry = StrategyConfig(strategy=name, symbols=[])

    if symbols_csv:
        symbols = [s.strip().upper() for s in symbols_csv.split(',') if s.strip()]
        entry = entry.model_copy(update={'symbols': symbols})

    if any(s.startswith('@') for s in entry.symbols):
        if reference is None:
            typer.secho(
                'Symbols use an @tag but no universe is stored; run `wbtrader universe refresh`.',
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=2)
        try:
            entry = entry.model_copy(update={'symbols': reference.expand(entry.symbols)})
        except ValueError as exc:
            typer.secho(str(exc), fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2) from exc

    if not entry.symbols:
        typer.secho(
            f'No symbols for {name!r}. Pass --symbols AAPL,MSFT or add them to the config.',
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=2)

    strategy_cls = get_strategy(entry.strategy)
    return strategy_cls.from_params(entry.params, name=name), entry


# --------------------------------------------------------------------------- #
# Informational
# --------------------------------------------------------------------------- #


@app.command()
def version() -> None:
    """Print the wbtrader version."""
    typer.echo(f'wbtrader {__version__}')


def _print_strategies() -> None:
    """Print every registered strategy with the first line of its docstring."""
    names = available()
    if not names:
        typer.echo('No strategies registered.')
        return
    typer.echo('Registered strategies:')
    for name in names:
        cls = get_strategy(name)
        summary = (cls.__doc__ or '').strip().splitlines()[0] if cls.__doc__ else ''
        typer.echo(f'  {name:<20} {summary}')


@app.command()
def strategies() -> None:
    """List every registered strategy."""
    _print_strategies()


@app.command()
def accounts(config: ConfigOption = None, log_level: LogLevelOption = None) -> None:
    """List trading accounts, balances and positions. Read-only."""
    _bootstrap(config, log_level)
    client = _client()

    found = client.get_accounts()
    if not found:
        typer.secho('No accounts returned for these credentials.', fg=typer.colors.YELLOW)
        return

    for account in found:
        typer.secho(f'\nAccount {account.account_id}', fg=typer.colors.CYAN, bold=True)
        typer.echo(f'  type={account.account_type or "?"}  currency={account.currency}')

        balance = client.get_balance(account.account_id)
        typer.echo(
            f'  total={balance.total_value:,.2f}  cash={balance.cash_balance:,.2f}  '
            f'buying power={balance.buying_power:,.2f}'
        )

        held = client.get_positions(account.account_id)
        if not held:
            typer.echo('  positions: none')
            continue
        typer.echo('  positions:')
        for position in held:
            typer.echo(
                f'    {position.symbol:<8} qty={position.quantity:<12} '
                f'avg={position.average_price:<12} last={position.last_price}'
            )

    typer.secho(
        '\nPut the account id you want to trade into WEBULL_ACCOUNT_ID in .env',
        fg=typer.colors.GREEN,
    )


@app.command()
def quote(
    symbols: Annotated[str, typer.Argument(help='Comma-separated symbols, e.g. AAPL,MSFT')],
    category: Annotated[Category, typer.Option(help='Instrument category.')] = Category.US_STOCK,
    timespan: Annotated[Timespan, typer.Option(help='Bar interval to sample.')] = Timespan.D,
    bars: Annotated[int, typer.Option(help='How many recent bars to show.')] = 5,
    config: ConfigOption = None,
    log_level: LogLevelOption = None,
) -> None:
    """Show a snapshot and recent bars for one or more symbols. Read-only.

    This is the command to run first against a real account: it exercises the
    signing, the 2FA token flow, and the response parsing all at once.
    """
    _bootstrap(config, log_level)
    client = _client()

    for symbol in (s.strip().upper() for s in symbols.split(',') if s.strip()):
        typer.secho(f'\n{symbol}', fg=typer.colors.CYAN, bold=True)
        try:
            snapshot = client.get_quote(symbol, category=category)
            typer.echo(
                f'  last={snapshot.last_price}  bid={snapshot.bid_price}  '
                f'ask={snapshot.ask_price}  volume={snapshot.volume}'
            )
        except WbTraderError as exc:
            typer.secho(f'  snapshot failed: {exc}', fg=typer.colors.YELLOW)

        try:
            recent = client.get_bars(symbol, category=category, timespan=timespan, count=bars)
        except WbTraderError as exc:
            typer.secho(f'  bars failed: {exc}', fg=typer.colors.YELLOW)
            continue

        if not recent:
            typer.secho('  no bars returned', fg=typer.colors.YELLOW)
            continue
        typer.echo(f'  last {len(recent)} {timespan.value} bars:')
        for bar in recent[-bars:]:
            typer.echo(
                f'    {bar.timestamp:%Y-%m-%d %H:%M}  O={bar.open} H={bar.high} '
                f'L={bar.low} C={bar.close} V={bar.volume}'
            )


@app.command()
def positions(config: ConfigOption = None, log_level: LogLevelOption = None) -> None:
    """Show open positions on the configured account. Read-only."""
    _bootstrap(config, log_level)
    client = _client()
    settings = load_settings()

    try:
        account_id = settings.require_account_id()
    except ValueError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc

    held = client.get_positions(account_id)
    if not held:
        typer.echo('No open positions.')
        return
    for position in held:
        typer.echo(
            f'{position.symbol:<8} qty={position.quantity:<12} '
            f'avg={position.average_price:<12} last={position.last_price:<12} '
            f'unrealised={position.unrealised_pnl:,.2f}'
        )


# --------------------------------------------------------------------------- #
# Data and backtest
# --------------------------------------------------------------------------- #


@app.command()
def fetch(
    symbols: Annotated[str, typer.Argument(help='Comma-separated symbols, e.g. AAPL,MSFT')],
    source: DataSourceOption = DataSource.YFINANCE,
    timespan: Annotated[Timespan, typer.Option(help='Bar interval.')] = Timespan.D,
    count: Annotated[int, typer.Option(help='Bars to download per symbol.')] = 500,
    start: StartOption = None,
    category: Annotated[Category, typer.Option(help='Instrument category.')] = Category.US_STOCK,
    extended_hours: Annotated[
        bool, typer.Option('--extended-hours', help='Include pre/post-market bars.')
    ] = False,
    data_dir: DataDirOption = DEFAULT_DATA_DIR,
    config: ConfigOption = None,
    log_level: LogLevelOption = None,
) -> None:
    """Download OHLCV bars from Webull or yfinance into the data folder.

    Always hits the network and merges the result into any stored series.
    """
    _bootstrap(config, log_level)
    for symbol in (s.strip().upper() for s in symbols.split(',') if s.strip()):
        try:
            bars = load_bars_multi(
                [symbol],
                source=source,
                data_dir=data_dir,
                timespan=timespan,
                count=count,
                start=_as_utc(start),
                category=category,
                extended_hours=extended_hours,
                refresh=True,
                client_factory=_client,
            )[symbol]
        except WbTraderError as exc:
            typer.secho(f'{symbol}: failed: {exc}', fg=typer.colors.RED, err=True)
            continue
        if bars:
            typer.echo(
                f'{symbol}: {len(bars)} bars {bars[0].timestamp:%Y-%m-%d} -> '
                f'{bars[-1].timestamp:%Y-%m-%d} saved under {data_dir / source.value}'
            )
        else:
            typer.secho(f'{symbol}: no bars returned', fg=typer.colors.YELLOW)


@app.command()
def backtest(
    ctx: typer.Context,
    strategy: Annotated[str | None, typer.Option('--strategy', '-s', help='Strategy name.')] = None,
    symbols: Annotated[
        str | None, typer.Option('--symbols', help='Comma-separated symbols to override config.')
    ] = None,
    timespan: Annotated[Timespan, typer.Option(help='Bar interval.')] = Timespan.D,
    count: Annotated[int, typer.Option(help='Historical bars to load per symbol.')] = 500,
    start: BacktestStartOption = None,
    category: Annotated[Category, typer.Option(help='Instrument category.')] = Category.US_STOCK,
    list_strategies: Annotated[
        bool,
        typer.Option('--list-strategies', '-l', help='List available strategies and exit.'),
    ] = False,
    compare: Annotated[
        bool,
        typer.Option(
            '--compare/--no-compare',
            help='Compare with SPY and a 60/40 SPY/IEF mix, by sub-period and year.',
        ),
    ] = True,
    risk_free: Annotated[
        str, typer.Option('--risk-free', help='Ticker of the risk-free yield series, in percent.')
    ] = '^IRX',
    report: Annotated[
        Path | None,
        typer.Option(
            '--report',
            '-r',
            help='Write the trade-by-trade report here (.csv or .json).',
        ),
    ] = None,
    source: DataSourceOption = DataSource.WEBULL,
    data_dir: DataDirOption = DEFAULT_DATA_DIR,
    refresh: Annotated[
        bool, typer.Option('--refresh', help='Ignore stored bars and download fresh ones.')
    ] = False,
    config: ConfigOption = None,
    log_level: LogLevelOption = None,
) -> None:
    """Replay history through the live engine and report performance.

    Uses the same strategy, sizing, risk checks and fill accounting as ``run``,
    so the result describes the real system rather than a separate simulator.
    If a required argument is missing, the full option list is shown, as with
    ``--help``.
    """
    if list_strategies:
        _print_strategies()
        raise typer.Exit

    if strategy is None:
        typer.secho('Missing option --strategy / -s.\n', fg=typer.colors.RED, err=True)
        typer.echo(ctx.get_help())
        raise typer.Exit(code=2)

    if report is not None and report.suffix.lower() not in SUPPORTED_SUFFIXES:
        typer.secho(
            f'Unsupported report format {report.suffix!r}; use .csv or .json',
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=2)

    app_config = _bootstrap(config, log_level)
    reference = _load_reference(data_dir)
    instance, entry = _resolve_strategy(app_config, strategy, symbols, reference)
    # A broad universe will always have a few symbols that cannot be loaded, so
    # tolerate those; an explicit short list failing is more likely a typo.
    tolerant = len(entry.symbols) > _TOLERANT_ABOVE
    failures: dict[str, str] = {}

    replay_start = _as_utc(start)
    load_start = (
        warmup_start(replay_start, timespan, instance.required_history) if replay_start else None
    )
    if replay_start and load_start:
        what = f'bars from {load_start:%Y-%m-%d} (trading from {replay_start:%Y-%m-%d})'
    else:
        what = f'{count} bars'
    names = (
        ', '.join(entry.symbols)
        if len(entry.symbols) <= _TOLERANT_ABOVE
        else (f'{len(entry.symbols)} symbols')
    )
    typer.echo(f'Loading {timespan.value} {what} for {names}...')
    try:
        bars = load_bars_multi(
            entry.symbols,
            source=source,
            data_dir=data_dir,
            timespan=timespan,
            count=count,
            start=load_start,
            category=category,
            refresh=refresh,
            client_factory=_client,
            failures=failures if tolerant else None,
        )
    except WbTraderError as exc:
        typer.secho(f'Could not load bars: {exc}', fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    loaded = {symbol: len(series) for symbol, series in bars.items()}
    if tolerant:
        typer.echo(f'Loaded {sum(1 for n in loaded.values() if n)} symbols with data.')
        if failures:
            sample = ', '.join(sorted(failures)[:8])
            typer.secho(
                f'{len(failures)} symbols could not be loaded and were skipped: {sample}...',
                fg=typer.colors.YELLOW,
            )
    else:
        typer.echo(f'Loaded: {loaded}')
    if not any(loaded.values()):
        typer.secho('No bars were returned; nothing to replay.', fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    try:
        stats = run_backtest(
            instance,
            bars,
            app_config,
            params=entry.params,
            timespan=timespan,
            reference=reference,
            replay_start=replay_start,
        )
    except ValueError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo('')
    typer.echo(format_stats(stats))
    if compare:
        typer.echo(
            _comparison_text(
                stats,
                source=source,
                data_dir=data_dir,
                timespan=timespan,
                risk_free=risk_free,
            )
        )

    if report is not None:
        try:
            written = write_report(stats, report)
        except ValueError as exc:
            typer.secho(str(exc), fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2) from exc
        typer.echo(f'\nTrade report: {written} trades written to {report}')


# --------------------------------------------------------------------------- #
# Market-data store
# --------------------------------------------------------------------------- #


def _symbols_from(symbols: str | None, symbols_file: Path | None) -> list[str]:
    """Collect tickers from a comma-separated string and/or a one-per-line file.

    Args:
        symbols: Comma-separated tickers.
        symbols_file: Text file with one ticker per line; ``#`` starts a comment.

    Returns:
        Upper-cased, de-duplicated tickers in the order given.

    Raises:
        typer.Exit: If neither source names a ticker.
    """
    found: list[str] = []
    if symbols:
        found.extend(s.strip().upper() for s in symbols.split(',') if s.strip())
    if symbols_file is not None:
        for line in symbols_file.read_text(encoding='utf-8').splitlines():
            token = line.split('#', 1)[0].strip().upper()
            if token:
                found.append(token)
    unique = list(dict.fromkeys(found))
    if not unique:
        typer.secho(
            'Give --symbols AAPL,MSFT and/or --symbols-file.', fg=typer.colors.RED, err=True
        )
        raise typer.Exit(code=2)
    return unique


@data_app.command('update')
def data_update(
    symbols: Annotated[
        str | None, typer.Option('--symbols', help='Comma-separated tickers.')
    ] = None,
    symbols_file: Annotated[
        Path | None, typer.Option('--symbols-file', help='File with one ticker per line.')
    ] = None,
    start: Annotated[
        datetime,
        typer.Option(formats=['%Y-%m-%d'], help='Earliest date wanted (YYYY-MM-DD).'),
    ] = datetime(2005, 1, 1),
    timespan: Annotated[Timespan, typer.Option(help='Bar interval.')] = Timespan.D,
    full: Annotated[
        bool, typer.Option('--full', help='Re-download everything from --start.')
    ] = False,
    data_dir: DataDirOption = DEFAULT_DATA_DIR,
    log_level: LogLevelOption = None,
) -> None:
    """Download or refresh Yahoo bars, splits and dividends in bulk.

    Symbols already stored fetch only what is new; new ones fetch from --start.
    """
    configure_logging(log_level or 'INFO', log_file=Path('logs/wbtrader.log'))
    tickers = _symbols_from(symbols, symbols_file)
    typer.echo(f'Updating {len(tickers)} symbols ({timespan.value}) from {start:%Y-%m-%d}...')
    with MarketDB.in_dir(data_dir) as db:
        report = update_symbols(
            db, tickers, start=start.replace(tzinfo=UTC), timespan=timespan, full=full
        )
    typer.echo(
        f'{len(report.updated)} updated, {len(report.unchanged)} already current, '
        f'{len(report.failed)} failed; {report.dropped_bars} bad bars dropped, '
        f'{report.findings} findings (see `wbtrader data validate`).'
    )
    for symbol, reason in report.failed.items():
        typer.secho(f'  {symbol}: {reason}', fg=typer.colors.YELLOW, err=True)
    if report.failed and not report.updated:
        raise typer.Exit(code=1)


@data_app.command('status')
def data_status(
    symbols: Annotated[
        str | None, typer.Option('--symbols', help='Comma-separated tickers; default all.')
    ] = None,
    timespan: Annotated[Timespan, typer.Option(help='Bar interval.')] = Timespan.D,
    data_dir: DataDirOption = DEFAULT_DATA_DIR,
) -> None:
    """Show what is stored: coverage, age, events and recorded findings."""
    wanted = {s.strip().upper() for s in symbols.split(',') if s.strip()} if symbols else None
    with MarketDB.in_dir(data_dir) as db:
        rows = [
            m
            for m in db.list_series(source=YAHOO, timespan=timespan)
            if wanted is None or m.symbol in wanted
        ]
        if not rows:
            typer.echo('Nothing stored yet. Run `wbtrader data update`.')
            return
        today = datetime.now(UTC)
        typer.echo(
            f'{"symbol":<8}{"first":<12}{"last":<12}{"bars":>7}{"age":>6}  splits  divs  issues'
        )
        for meta in rows:
            issues = len(db.read_issues(YAHOO, meta.symbol, timespan))
            typer.echo(
                f'{meta.symbol:<8}{meta.first_ts:%Y-%m-%d}  {meta.last_ts:%Y-%m-%d}  '
                f'{meta.bar_count:>7}{(today - meta.last_ts).days:>5}d  '
                f'{len(db.read_splits(YAHOO, meta.symbol)):>6}  '
                f'{len(db.read_dividends(YAHOO, meta.symbol)):>4}  {issues:>6}'
            )


@data_app.command('validate')
def data_validate(
    symbols: Annotated[
        str | None, typer.Option('--symbols', help='Comma-separated tickers; default all.')
    ] = None,
    timespan: Annotated[Timespan, typer.Option(help='Bar interval.')] = Timespan.D,
    data_dir: DataDirOption = DEFAULT_DATA_DIR,
) -> None:
    """Re-check stored series and list what looks wrong."""
    wanted = {s.strip().upper() for s in symbols.split(',') if s.strip()} if symbols else None
    total = 0
    with MarketDB.in_dir(data_dir) as db:
        calendar = {b.timestamp for b in db.read_bars(YAHOO, 'SPY', timespan)} or None
        for meta in db.list_series(source=YAHOO, timespan=timespan):
            if wanted is not None and meta.symbol not in wanted:
                continue
            bars = db.read_bars(YAHOO, meta.symbol, timespan)
            found = soft_findings(
                bars,
                db.read_splits(YAHOO, meta.symbol),
                reference_stamps=calendar if meta.symbol != 'SPY' else None,
            )
            db.replace_issues(YAHOO, meta.symbol, timespan, found, detected_at=datetime.now(UTC))
            for issue in found:
                when = f'{issue.timestamp:%Y-%m-%d}' if issue.timestamp else '-'
                typer.echo(f'{meta.symbol:<8}{issue.kind:<8}{when:<12}{issue.detail}')
            total += len(found)
    typer.echo(f'{total} findings.')


@data_app.command('export')
def data_export(
    symbol: Annotated[str, typer.Argument(help='Ticker to export.')],
    out: Annotated[Path, typer.Option('--out', '-o', help='CSV file to write.')],
    view: Annotated[PriceView, typer.Option(help='Price basis.')] = PriceView.TOTAL_RETURN,
    timespan: Annotated[Timespan, typer.Option(help='Bar interval.')] = Timespan.D,
    data_dir: DataDirOption = DEFAULT_DATA_DIR,
) -> None:
    """Write one stored series to a CSV file, for inspection."""
    with MarketDB.in_dir(data_dir) as db:
        bars = read_series(db, YAHOO, symbol.upper(), timespan, view)
    if not bars:
        typer.secho(f'No stored {timespan.value} bars for {symbol.upper()}.', fg=typer.colors.RED)
        raise typer.Exit(code=1)
    write_bars(out, bars)
    typer.echo(f'{len(bars)} {view.value} bars written to {out}')


# --------------------------------------------------------------------------- #
# Universe reference data
# --------------------------------------------------------------------------- #

UniverseConfigOption = Annotated[
    Path,
    typer.Option('--universe-config', help='Path to the universe YAML file.'),
]
TagOption = Annotated[
    list[str] | None,
    typer.Option('--tag', '-t', help='Group to include; repeat for several. Default: all.'),
]


@universe_app.command('refresh')
def universe_refresh(
    universe_config: UniverseConfigOption = DEFAULT_UNIVERSE_PATH,
    offline: Annotated[
        bool,
        typer.Option('--offline', help='Apply the config file only; skip the S&P 500 download.'),
    ] = False,
    data_dir: DataDirOption = DEFAULT_DATA_DIR,
) -> None:
    """Refresh S&P 500 membership from Wikipedia and apply the universe config.

    Run it regularly: each refresh records which names have left the index since
    the last one, which is how point-in-time membership accumulates.
    """
    try:
        cfg = load_universe_config(universe_config)
    except ValueError as exc:
        typer.secho(f'{universe_config}: {exc}', fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc

    constituents = None
    if not offline:
        try:
            constituents = fetch_sp500()
        except WbTraderError as exc:
            typer.secho(f'{exc}\nKept the previous snapshot.', fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from exc

    with MarketDB.in_dir(data_dir) as db:
        report = refresh_universe(db, constituents, cfg)
        total = len(ReferenceData.load(db).symbols_ever())
    if constituents is not None:
        typer.echo(
            f'S&P 500: {report.total_sp500} members; {len(report.joined)} new to the store, '
            f'{len(report.removed)} removed since the last refresh.'
        )
        for symbol in report.removed:
            typer.echo(f'  removed: {symbol}')
    typer.echo(
        f'{report.config_symbols} ETFs/extras applied from {universe_config}; '
        f'{total} symbols in all.'
    )


@universe_app.command('show')
def universe_show(
    tag: TagOption = None,
    on: Annotated[
        datetime | None,
        typer.Option(
            '--on', formats=['%Y-%m-%d'], help='Membership as of this date (default: today).'
        ),
    ] = None,
    data_dir: DataDirOption = DEFAULT_DATA_DIR,
) -> None:
    """Summarise the universe: members on a date, by sector."""
    with MarketDB.in_dir(data_dir) as db:
        reference = ReferenceData.load(db)
    if reference.is_empty:
        typer.echo('No universe stored. Run `wbtrader universe refresh`.')
        return
    day = (on or datetime.now(UTC)).date()
    members = reference.members(day, tag)
    typer.echo(f'{len(members)} members on {day}' + (f' in {", ".join(tag)}' if tag else ''))
    for sector, count in sorted(reference.sector_counts(members).items(), key=lambda kv: -kv[1]):
        typer.echo(f'  {sector:<26}{count:>5}')


@universe_app.command('symbols')
def universe_symbols(
    tag: TagOption = None,
    on: Annotated[
        datetime | None,
        typer.Option(
            '--on',
            formats=['%Y-%m-%d'],
            help='Only members on this date. Default: every symbol ever a member.',
        ),
    ] = None,
    data_dir: DataDirOption = DEFAULT_DATA_DIR,
) -> None:
    """Print tickers, one per line; pipe into `data update --symbols-file`."""
    with MarketDB.in_dir(data_dir) as db:
        reference = ReferenceData.load(db)
    found = reference.members(on, tag) if on else reference.symbols_ever(tag)
    for symbol in found:
        typer.echo(symbol)


@universe_app.command('import-history')
def universe_import_history(
    file: Annotated[Path, typer.Argument(help='CSV with columns symbol,start,end[,sector,name].')],
    tag: Annotated[str, typer.Option(help='Group the intervals belong to.')] = 'sp500',
    data_dir: DataDirOption = DEFAULT_DATA_DIR,
) -> None:
    """Import historical membership intervals, to remove survivorship bias."""
    try:
        with MarketDB.in_dir(data_dir) as db:
            count = import_membership_csv(db, file, tag=tag)
    except (WbTraderError, OSError) as exc:
        typer.secho(f'{file}: {exc}', fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f'{count} membership intervals imported into {tag!r}.')


@universe_app.command('status')
def universe_status(
    tag: TagOption = None,
    timespan: Annotated[Timespan, typer.Option(help='Bar interval to check.')] = Timespan.D,
    data_dir: DataDirOption = DEFAULT_DATA_DIR,
) -> None:
    """Compare the universe with what price data is stored."""
    with MarketDB.in_dir(data_dir) as db:
        reference = ReferenceData.load(db)
        wanted = reference.symbols_ever(tag)
        stored = {m.symbol: m for m in db.list_series(source=YAHOO, timespan=timespan)}
    if not wanted:
        typer.echo('No universe stored. Run `wbtrader universe refresh`.')
        return
    missing = [s for s in wanted if s not in stored]
    unknown_sector = [s for s in wanted if reference.sector_of(s) is None]
    typer.echo(
        f'{len(wanted)} symbols in the universe; {len(wanted) - len(missing)} have price data.'
    )
    if missing:
        typer.secho(
            f'{len(missing)} missing; run `wbtrader universe symbols | wbtrader data update '
            f'--symbols-file /dev/stdin`. First: {", ".join(missing[:10])}',
            fg=typer.colors.YELLOW,
        )
    if unknown_sector:
        typer.secho(
            f'{len(unknown_sector)} have no sector and will be blocked by the sector cap: '
            f'{", ".join(unknown_sector[:10])}',
            fg=typer.colors.YELLOW,
        )


# --------------------------------------------------------------------------- #
# Live / paper trading
# --------------------------------------------------------------------------- #


@app.command()
def run(
    strategy: Annotated[str, typer.Option('--strategy', '-s', help='Strategy name.')],
    symbols: Annotated[
        str | None, typer.Option('--symbols', help='Comma-separated symbols to override config.')
    ] = None,
    mode: Annotated[
        str | None, typer.Option(help='Override execution.mode: "paper" or "live".')
    ] = None,
    feed: Annotated[
        str | None, typer.Option(help='Override data.feed: "polling" or "streaming".')
    ] = None,
    live: Annotated[
        bool,
        typer.Option(
            '--live',
            help='Required, together with mode=live, to send real orders.',
        ),
    ] = False,
    yes: Annotated[
        bool, typer.Option('--yes', '-y', help='Skip the live-trading confirmation prompt.')
    ] = False,
    config: ConfigOption = None,
    log_level: LogLevelOption = None,
) -> None:
    """Trade a strategy against live market data.

    Paper mode is the default. Real orders require **both** ``--mode live`` and
    ``--live``, plus an interactive confirmation unless ``--yes`` is given.
    """
    app_config = _bootstrap(config, log_level)
    if mode:
        app_config = app_config.model_copy(
            update={'execution': app_config.execution.model_copy(update={'mode': mode})}
        )
    if feed:
        app_config = app_config.model_copy(
            update={'data': app_config.data.model_copy(update={'feed': feed})}
        )

    instance, entry = _resolve_strategy(app_config, strategy, symbols)
    client = _client()
    settings = load_settings()

    account_id = ''
    going_live = app_config.execution.is_live and live
    if going_live:
        try:
            account_id = settings.require_account_id()
        except ValueError as exc:
            typer.secho(str(exc), fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2) from exc

        typer.secho(
            f'\nLIVE TRADING: real orders on account {account_id} for {", ".join(entry.symbols)}',
            fg=typer.colors.RED,
            bold=True,
        )
        if not yes and not typer.confirm('Continue?', default=False):
            typer.echo('Aborted.')
            raise typer.Exit(code=1)

    broker = build_broker(app_config, client=client, account_id=account_id, allow_live=live)
    # The engine always keeps its own books, built from reported fills, whether
    # the broker is live or simulated. See `PaperBroker.portfolio`.
    portfolio = Portfolio(cash=app_config.paper.starting_cash)
    market_feed = build_feed(client, entry.symbols, app_config.data)

    engine = TradingEngine(
        strategy=instance,
        feed=market_feed,
        broker=broker,
        portfolio=portfolio,
        config=app_config,
    )
    engine.set_context(StrategyContext(portfolio, entry.params, symbols=entry.symbols))

    typer.secho(
        f'Running {strategy} ({"LIVE" if broker.is_live else "PAPER"}) '
        f'on {", ".join(entry.symbols)} via {app_config.data.feed} feed. Ctrl-C to stop.',
        fg=typer.colors.GREEN,
    )

    try:
        engine.run()
    except WbTraderError as exc:
        typer.secho(f'\nEngine stopped: {exc}', fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def flatten(
    yes: Annotated[bool, typer.Option('--yes', '-y', help='Skip the confirmation prompt.')] = False,
    config: ConfigOption = None,
    log_level: LogLevelOption = None,
) -> None:
    """Cancel all working orders and close all open positions on the live account."""
    app_config = _bootstrap(config, log_level)
    client = _client()
    settings = load_settings()

    try:
        account_id = settings.require_account_id()
    except ValueError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc

    broker = WebullBroker(client, account_id, app_config.execution)

    open_orders = list(broker.open_orders())
    held = list(broker.positions())
    if not open_orders and not held:
        typer.echo('Nothing to do: no working orders and no open positions.')
        return

    typer.secho(
        f'\nAccount {account_id}: {len(open_orders)} working orders, {len(held)} open positions',
        fg=typer.colors.YELLOW,
        bold=True,
    )
    for position in held:
        typer.echo(f'  {position.symbol:<8} qty={position.quantity}')

    if not yes and not typer.confirm('Cancel all orders and close all positions?', default=False):
        typer.echo('Aborted.')
        raise typer.Exit(code=1)

    cancelled = broker.cancel_all()
    typer.echo(f'Cancelled {cancelled} orders.')

    for position in held:
        request = OrderRequest(
            client_order_id=new_client_order_id(),
            symbol=position.symbol,
            side=Side.SELL if position.quantity > 0 else Side.BUY,
            quantity=abs(position.quantity),
            order_type=OrderType.MARKET,
            reason='manual flatten',
        )
        try:
            broker.submit(request)
            typer.echo(f'  submitted {request.side.value} {request.quantity} {request.symbol}')
        except WbTraderError as exc:
            typer.secho(f'  failed to flatten {position.symbol}: {exc}', fg=typer.colors.RED)


def main() -> None:
    """Entry point that turns package errors into clean exits rather than tracebacks."""
    try:
        app()
    except WbTraderError as exc:
        typer.secho(f'Error: {exc}', fg=typer.colors.RED, err=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
