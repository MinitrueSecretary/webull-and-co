"""Historical replay.

The backtester is not a parallel implementation of the trading logic. It builds a
feed that yields historical bars and hands it to
:class:`~wbtrader.trading.engine.TradingEngine`, which then runs its ordinary loop.
Strategy, warm-up, sizing, risk checks and fill accounting are the same code that
runs live, so a result here is evidence about the real system rather than about a
simulator that resembles it.

Two properties keep the numbers honest:

* Warm-up bars are withheld from the replay stream, so indicators are primed
  without the strategy being able to trade on that history.
* :class:`~wbtrader.broker.paper_broker.PaperBroker` fills against the *next*
  bar, never the one that produced the signal.

Bars from multiple symbols are merged into one chronological stream and replayed
one timestamp at a time, matching what a live multi-symbol feed produces. The
equity curve gets one point per timestamp, so annualised statistics do not scale
with the number of symbols. Interleaving matters: a portfolio-level
risk limit behaves differently if one symbol's whole history replays before the
next one starts.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from itertools import groupby, pairwise

from wbtrader.broker.paper_broker import PaperBroker
from wbtrader.core.config import AppConfig
from wbtrader.core.enums import Timespan
from wbtrader.core.models import ZERO, BacktestStats, Bar
from wbtrader.reference.view import ReferenceData
from wbtrader.strategy.base import Strategy, StrategyContext
from wbtrader.trading.engine import TradingEngine
from wbtrader.trading.portfolio import Portfolio

logger = logging.getLogger(__name__)


class ReplayFeed:
    """A :class:`~wbtrader.data.feed.MarketDataFeed` backed by a fixed bar list.

    Splitting the history into a warm-up prefix and a replay suffix is what keeps
    the backtest honest: indicators see the prefix, but the strategy cannot trade
    on it, exactly as at a live start-up.

    The split is by count (the first ``warmup_bars`` of each symbol) or, better
    for a universe of symbols with different histories, by date: everything
    before ``replay_start`` is warm-up and everything from it is replayed. A
    symbol that lists after ``replay_start`` simply has no warm-up.
    """

    def __init__(
        self,
        bars: Mapping[str, Sequence[Bar]],
        warmup_bars: int = 0,
        *,
        replay_start: datetime | None = None,
    ) -> None:
        """Initialise the feed.

        Args:
            bars: Historical bars per symbol, oldest first.
            warmup_bars: Bars per symbol reserved for indicator priming. Ignored
                when ``replay_start`` is given.
            replay_start: First timestamp to replay (timezone-aware). Earlier bars
                are warm-up.
        """
        self._symbols = list(bars)
        self._warmup: dict[str, list[Bar]] = {}
        replay: list[Bar] = []

        for symbol, series in bars.items():
            ordered = sorted(series, key=lambda bar: bar.timestamp)
            if replay_start is not None:
                split = sum(1 for bar in ordered if bar.timestamp < replay_start)
            else:
                split = min(warmup_bars, len(ordered))
            self._warmup[symbol] = ordered[:split]
            replay.extend(ordered[split:])

        self._replay = sorted(replay, key=lambda bar: bar.timestamp)

    @property
    def symbols(self) -> Sequence[str]:
        """Symbols in this replay."""
        return tuple(self._symbols)

    @property
    def replay_length(self) -> int:
        """Number of bars that will be streamed after warm-up."""
        return len(self._replay)

    def warmup(self, count: int) -> dict[str, list[Bar]]:
        """Return the reserved warm-up bars.

        Args:
            count: Maximum bars per symbol to return.

        Returns:
            Warm-up bars per symbol, oldest first.
        """
        return {symbol: bars[-count:] for symbol, bars in self._warmup.items()}

    def stream(self) -> Iterator[Bar]:
        """Yield the replay bars in chronological order across all symbols.

        Yields:
            Historical bars, oldest first.
        """
        yield from self._replay

    def stream_batches(self) -> Iterator[list[Bar]]:
        """Yield the replay one timestamp at a time, across all symbols.

        Yields:
            Bars sharing a timestamp; a symbol with no bar then is absent.
        """
        for _, group in groupby(self._replay, key=lambda bar: bar.timestamp):
            yield list(group)

    def stop(self) -> None:
        """No-op: a replay has nothing to disconnect."""


def run_backtest(
    strategy: Strategy,
    bars: Mapping[str, Sequence[Bar]],
    config: AppConfig,
    *,
    params: Mapping[str, float] | None = None,
    timespan: Timespan = Timespan.D,
    reference: ReferenceData | None = None,
    replay_start: datetime | None = None,
) -> BacktestStats:
    """Replay history through the live engine and report performance.

    Args:
        strategy: The strategy to evaluate.
        bars: Historical bars per symbol, oldest first.
        config: Application configuration; paper settings supply starting cash.
        params: Strategy parameters to expose through the context.
        timespan: Bar interval, used to annualise returns.
        reference: Universe reference data: supplies sectors to the sector cap and is
            exposed to the strategy as ``ctx.reference``.
        replay_start: First date to trade. Bars before it prime the strategy but
            cannot be traded or counted in the statistics. When omitted, the first
            ``data.warmup_bars`` (or ``required_history``) bars of each symbol are
            held back instead.

    Returns:
        Summary statistics, including the equity curve.

    Raises:
        ValueError: If no bars remain after reserving warm-up.
    """
    warmup_bars = max(config.data.warmup_bars, strategy.required_history)
    feed = ReplayFeed(bars, warmup_bars, replay_start=replay_start)
    if feed.replay_length == 0:
        total = sum(len(series) for series in bars.values())
        if replay_start is not None:
            raise ValueError(
                f'No bars left to replay: {total} bars loaded but none are dated '
                f'{replay_start:%Y-%m-%d} or later.'
            )
        raise ValueError(
            f'No bars left to replay: {total} bars loaded but {warmup_bars} are reserved '
            'for warm-up. Increase --count, or lower data.warmup_bars in the config.'
        )

    broker = PaperBroker(config.paper)
    # The engine keeps its own books, built from the fills the broker reports —
    # the same arrangement as live trading. See `PaperBroker.portfolio`.
    portfolio = Portfolio(cash=config.paper.starting_cash)
    curve: list[tuple[datetime, Decimal]] = []
    exposure: list[tuple[datetime, Decimal]] = []

    engine = TradingEngine(
        strategy=strategy,
        feed=feed,
        broker=broker,
        portfolio=portfolio,
        config=config,
        on_batch_processed=lambda bars, pf: _sample(curve, exposure, bars[0].timestamp, pf),
        reference=reference,
    )
    engine.set_context(StrategyContext(portfolio, params or {}, symbols=feed.symbols))

    logger.info(
        'Replaying %d bars across %d symbols (%d warm-up bars per symbol)',
        feed.replay_length,
        len(feed.symbols),
        warmup_bars,
    )
    # Signal handlers are the caller's business here; a backtest is not a session.
    engine.run(install_signal_handlers=False)

    stats = _summarise(portfolio, curve, timespan)
    stats.exposure_curve = exposure
    return stats


def _sample(
    curve: list[tuple[datetime, Decimal]],
    exposure: list[tuple[datetime, Decimal]],
    stamp: datetime,
    portfolio: Portfolio,
) -> None:
    """Record equity and gross exposure for one replayed timestamp."""
    curve.append((stamp, portfolio.equity))
    exposure.append((stamp, portfolio.gross_exposure))


def _summarise(
    portfolio: Portfolio,
    equity_curve: Sequence[tuple[datetime, Decimal]],
    timespan: Timespan,
) -> BacktestStats:
    """Compute summary statistics from a completed replay.

    Args:
        portfolio: The portfolio after replay.
        equity_curve: Equity sampled once per replayed timestamp.
        timespan: Bar interval, used to annualise.

    Returns:
        The statistics.
    """
    starting = portfolio.starting_cash
    ending = portfolio.equity

    stats = BacktestStats(
        starting_equity=starting,
        ending_equity=ending,
        trade_count=len(portfolio.closed_trades),
        win_count=portfolio.win_count,
        loss_count=portfolio.loss_count,
        total_commission=portfolio.total_commission,
        total_dividends=portfolio.total_dividends,
        equity_curve=list(equity_curve),
        trades=list(portfolio.closed_trades),
        open_positions=[replace(position) for position in portfolio.open_positions],
    )

    if starting > ZERO:
        stats.total_return_pct = float((ending - starting) / starting * 100)

    values = [float(equity) for _, equity in equity_curve]
    if len(values) >= 2:
        stats.max_drawdown_pct = _max_drawdown_pct(values)
        stats.sharpe_ratio = _sharpe(values, timespan.bars_per_year)
        stats.annualised_return_pct = _annualised_pct(values, timespan.bars_per_year)

    return stats


def _max_drawdown_pct(values: Sequence[float]) -> float:
    """Return the largest peak-to-trough decline, as a positive percentage."""
    peak = values[0]
    worst = 0.0
    for value in values:
        peak = max(peak, value)
        if peak > 0:
            worst = max(worst, (peak - value) / peak)
    return worst * 100.0


def _returns(values: Sequence[float]) -> list[float]:
    """Return bar-over-bar simple returns, skipping non-positive equity."""
    return [current / previous - 1.0 for previous, current in pairwise(values) if previous > 0]


def _sharpe(values: Sequence[float], periods_per_year: float) -> float:
    """Return the annualised Sharpe ratio at a zero risk-free rate.

    Zero is returned when returns have no variance — the honest answer for a
    strategy that never traded, rather than an infinite ratio.
    """
    returns = _returns(values)
    if len(returns) < 2:
        return 0.0

    mean = sum(returns) / len(returns)
    variance = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
    if variance <= 0:
        return 0.0
    return (mean / math.sqrt(variance)) * math.sqrt(periods_per_year)


def _annualised_pct(values: Sequence[float], periods_per_year: float) -> float:
    """Return the compound annual growth rate implied by the equity curve."""
    start, end = values[0], values[-1]
    if start <= 0 or end <= 0:
        return 0.0
    years = (len(values) - 1) / periods_per_year
    if years <= 0:
        return 0.0
    return float((end / start) ** (1.0 / years) - 1.0) * 100.0


def format_stats(stats: BacktestStats) -> str:
    """Render statistics as an aligned plain-text report.

    Args:
        stats: The statistics to render.

    Returns:
        A multi-line report suitable for a terminal.
    """
    wins_losses = f'{stats.win_count} / {stats.loss_count}'
    return '\n'.join(
        [
            'Backtest results',
            '─' * 46,
            f'{"Starting equity":<26}{stats.starting_equity:>20,.2f}',
            f'{"Ending equity":<26}{stats.ending_equity:>20,.2f}',
            f'{"Total return":<26}{stats.total_return_pct:>19.2f}%',
            f'{"Annualised return":<26}{stats.annualised_return_pct:>19.2f}%',
            f'{"Max drawdown":<26}{stats.max_drawdown_pct:>19.2f}%',
            f'{"Sharpe ratio":<26}{stats.sharpe_ratio:>20.2f}',
            '─' * 46,
            f'{"Closed trades":<26}{stats.trade_count:>20d}',
            f'{"Wins / losses":<26}{wins_losses:>20}',
            f'{"Win rate":<26}{stats.win_rate_pct:>19.1f}%',
            f'{"Commission paid":<26}{stats.total_commission:>20,.2f}',
            f'{"Dividends received":<26}{stats.total_dividends:>20,.2f}',
        ]
    )
