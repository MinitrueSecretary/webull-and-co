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
from wbtrader.core.models import OrderRequest
from wbtrader.data.cache import DataSource, load_bars_multi
from wbtrader.data.feed import build_feed
from wbtrader.data.store import DEFAULT_DATA_DIR
from wbtrader.strategy.base import Strategy, StrategyContext
from wbtrader.strategy.registry import available, get_strategy
from wbtrader.trading.backtest import format_stats, run_backtest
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

logger = logging.getLogger(__name__)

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


def _resolve_strategy(
    config: AppConfig,
    name: str,
    symbols_csv: str | None,
) -> tuple[Strategy, StrategyConfig]:
    """Build a strategy instance from config, with optional symbol override.

    Falls back to registry defaults when the strategy has no config block, so a
    freshly written strategy is runnable before it is configured.

    Args:
        config: Application configuration.
        name: Strategy name, either a config key or a registry name.
        symbols_csv: Comma-separated symbol override from the command line.

    Returns:
        The instantiated strategy and the configuration used to build it.

    Raises:
        typer.Exit: If no symbols can be determined.
    """
    entry = config.strategies.get(name)
    if entry is None:
        entry = StrategyConfig(strategy=name, symbols=[])

    if symbols_csv:
        symbols = [s.strip().upper() for s in symbols_csv.split(',') if s.strip()]
        entry = entry.model_copy(update={'symbols': symbols})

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
    start: StartOption = None,
    category: Annotated[Category, typer.Option(help='Instrument category.')] = Category.US_STOCK,
    list_strategies: Annotated[
        bool,
        typer.Option('--list-strategies', '-l', help='List available strategies and exit.'),
    ] = False,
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
    instance, entry = _resolve_strategy(app_config, strategy, symbols)

    what = f'bars since {start:%Y-%m-%d}' if start else f'{count} bars'
    typer.echo(f'Loading {timespan.value} {what} for {", ".join(entry.symbols)}...')
    try:
        bars = load_bars_multi(
            entry.symbols,
            source=source,
            data_dir=data_dir,
            timespan=timespan,
            count=count,
            start=_as_utc(start),
            category=category,
            refresh=refresh,
            client_factory=_client,
        )
    except WbTraderError as exc:
        typer.secho(f'Could not load bars: {exc}', fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    loaded = {symbol: len(series) for symbol, series in bars.items()}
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
        )
    except ValueError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo('')
    typer.echo(format_stats(stats))

    if report is not None:
        try:
            written = write_report(stats, report)
        except ValueError as exc:
            typer.secho(str(exc), fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2) from exc
        typer.echo(f'\nTrade report: {written} trades written to {report}')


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
