"""The trading loop.

Wires the pieces together and owns everything the strategy deliberately does not:
sizing, order construction, risk checks, fill accounting and shutdown.

Per bar, in order:

1. mark the portfolio and let the broker fill anything resting;
2. drain fills and apply them to the portfolio, then notify the strategy;
3. re-check the daily loss limit, which can trip the kill switch on a mark alone;
4. ask the strategy for signals;
5. turn each signal into an order, risk-check it, and submit it.

Fills are applied *before* signals are generated so a strategy always sees the
position its previous order produced. Getting that order wrong is how a strategy
ends up submitting the same entry twice.
"""

from __future__ import annotations

import logging
import signal as signal_module
import threading
from collections.abc import Callable, Sequence
from decimal import Decimal
from types import FrameType

from wbtrader.broker.base import Broker
from wbtrader.broker.serialise import limit_price_for, new_client_order_id, resolve_order_type
from wbtrader.core.config import AppConfig
from wbtrader.core.enums import OrderType, Side, SignalAction
from wbtrader.core.errors import OrderRejectedError
from wbtrader.core.models import ZERO, Bar, OrderRequest, Signal
from wbtrader.data.feed import MarketDataFeed
from wbtrader.strategy.base import Strategy, StrategyContext
from wbtrader.trading.portfolio import Portfolio
from wbtrader.trading.risk import RiskManager

logger = logging.getLogger(__name__)


class TradingEngine:
    """Runs one strategy over one feed against one broker."""

    def __init__(
        self,
        *,
        strategy: Strategy,
        feed: MarketDataFeed,
        broker: Broker,
        portfolio: Portfolio,
        config: AppConfig,
        on_bar_processed: Callable[[Bar, Portfolio], None] | None = None,
    ) -> None:
        """Initialise the engine.

        Args:
            strategy: The strategy to run.
            feed: Source of closed bars.
            broker: Execution backend.
            portfolio: Position and P&L accounting.
            config: Application configuration.
            on_bar_processed: Optional observer invoked after each bar is fully
                processed. The backtester uses it to sample the equity curve,
                which is why it can share this loop rather than reimplement it.
        """
        self._strategy = strategy
        self._feed = feed
        self._broker = broker
        self._portfolio = portfolio
        self._config = config
        self._risk = RiskManager(config.risk, portfolio)
        self._ctx = StrategyContext(portfolio, {}, symbols=feed.symbols)
        self._on_bar_processed = on_bar_processed
        self._stop_event = threading.Event()
        self._last_price: dict[str, Decimal] = {}
        self._bars_processed = 0
        self._orders_submitted = 0
        self._orders_rejected = 0

    @property
    def portfolio(self) -> Portfolio:
        """The portfolio being traded."""
        return self._portfolio

    @property
    def risk(self) -> RiskManager:
        """The risk manager guarding this engine."""
        return self._risk

    @property
    def bars_processed(self) -> int:
        """Number of bars fed to the strategy this session."""
        return self._bars_processed

    @property
    def context(self) -> StrategyContext:
        """The context handed to the strategy on every callback."""
        return self._ctx

    def set_context(self, ctx: StrategyContext) -> None:
        """Replace the strategy context, so callers can inject configured params.

        Args:
            ctx: The context to hand to the strategy on every callback.
        """
        self._ctx = ctx

    # ----------------------------------------------------------------- #
    # Lifecycle
    # ----------------------------------------------------------------- #

    def run(self, *, install_signal_handlers: bool = True) -> None:
        """Warm up, then process bars until the feed ends or a stop is requested.

        Args:
            install_signal_handlers: Install SIGINT/SIGTERM handlers for a clean
                shutdown. Disabled when running off the main thread, where
                installing handlers is not permitted.
        """
        if install_signal_handlers:
            self._install_signal_handlers()

        self._warm_up()
        logger.info(
            'Engine starting: strategy=%s mode=%s symbols=%s equity=%s',
            self._strategy.name,
            'LIVE' if self._broker.is_live else 'PAPER',
            list(self._feed.symbols),
            self._portfolio.equity,
        )

        try:
            for bar in self._feed.stream():
                if self._stop_event.is_set():
                    break
                self.process_bar(bar)
                if self._risk.is_halted:
                    self._on_kill_switch()
                    break
        except KeyboardInterrupt:
            logger.info('Interrupted; shutting down')
        finally:
            self.shutdown()

    def _warm_up(self) -> None:
        """Load history, sync live positions, and prime the strategy."""
        if self._broker.is_live:
            self._portfolio.sync_positions(self._broker.positions())
            balance = self._broker.balance()
            if balance.cash_balance > ZERO:
                self._portfolio.cash = balance.cash_balance
                self._portfolio.starting_cash = balance.total_value or balance.cash_balance

        needed = max(self._config.data.warmup_bars, self._strategy.required_history)
        history = self._feed.warmup(needed)

        for symbol, bars in history.items():
            if bars:
                self._mark(symbol, bars[-1].close)

        self._strategy.on_start(self._ctx, history)

    def shutdown(self) -> None:
        """Stop the feed and report the session summary. Safe to call twice."""
        self._stop_event.set()
        self._feed.stop()
        self._strategy.on_stop(self._ctx)
        logger.info(
            'Session ended: %d bars, %d orders submitted, %d rejected, '
            'equity %s (P&L %s, %d closed trades)',
            self._bars_processed,
            self._orders_submitted,
            self._orders_rejected,
            self._portfolio.equity,
            self._portfolio.total_pnl,
            len(self._portfolio.closed_trades),
        )

    def stop(self) -> None:
        """Request shutdown. Safe to call from a signal handler or another thread."""
        self._stop_event.set()
        self._feed.stop()

    def _install_signal_handlers(self) -> None:
        """Turn SIGINT and SIGTERM into a clean stop rather than a hard exit."""

        def handler(signum: int, _frame: FrameType | None) -> None:
            logger.info('Received signal %d; stopping after the current bar', signum)
            self.stop()

        for sig in (signal_module.SIGINT, signal_module.SIGTERM):
            try:
                signal_module.signal(sig, handler)
            except ValueError:
                # Not on the main thread; the caller handles shutdown itself.
                logger.debug('Could not install handler for signal %d', sig)

    # ----------------------------------------------------------------- #
    # Per-bar processing
    # ----------------------------------------------------------------- #

    def process_bar(self, bar: Bar) -> None:
        """Run one full cycle for a closed bar.

        Exposed separately from :meth:`run` so the backtester can drive the exact
        same logic from a list of historical bars.

        Args:
            bar: The bar that just closed.
        """
        self._bars_processed += 1
        self._risk.roll_day_if_needed()
        self._mark(bar.symbol, bar.close)
        self._ctx.set_now(bar.timestamp)

        # The broker fills resting orders against this bar before the strategy
        # runs, so the strategy sees the position its last order produced.
        self._broker.on_bar(bar)
        self._drain_fills()

        # A losing mark can trip the kill switch even on a bar where the strategy
        # would not have traded, so this runs before signals are requested.
        signals = self._strategy.on_bar(bar, self._ctx) if self._risk.check_daily_loss() else []
        if signals:
            self._risk.set_open_order_count(len(self._broker.open_orders()))
            for trade_signal in signals:
                self._handle_signal(trade_signal, bar)

        if self._on_bar_processed is not None:
            self._on_bar_processed(bar, self._portfolio)

    def _drain_fills(self) -> None:
        """Apply new executions to the portfolio and notify the strategy."""
        for fill in self._broker.poll_fills():
            self._portfolio.apply_fill(fill)
            self._strategy.on_fill(fill, self._ctx)

    def _mark(self, symbol: str, price: Decimal) -> None:
        """Record the latest price for valuation and order pricing."""
        self._last_price[symbol] = price
        self._portfolio.mark(symbol, price)

    # ----------------------------------------------------------------- #
    # Signal -> order
    # ----------------------------------------------------------------- #

    def _handle_signal(self, trade_signal: Signal, bar: Bar) -> None:
        """Size, risk-check and submit the order a signal implies."""
        request = self._build_order(trade_signal, bar)
        if request is None:
            return

        reference = self._last_price.get(request.symbol, bar.close)
        decision = self._risk.check(request, reference)
        if not decision.approved:
            self._orders_rejected += 1
            logger.warning(
                'Risk check blocked %s %s %s [%s]: %s',
                request.side.value,
                request.quantity,
                request.symbol,
                decision.limit_name,
                decision.reason,
            )
            return

        try:
            self._broker.submit(request)
        except OrderRejectedError as exc:
            self._orders_rejected += 1
            logger.error('Broker rejected order for %s: %s', request.symbol, exc)
            return

        self._orders_submitted += 1
        self._risk.record_submission()

    def _build_order(self, trade_signal: Signal, bar: Bar) -> OrderRequest | None:
        """Translate a signal into a concrete order.

        Returns ``None`` when the signal implies no change — for example an exit
        on a position that is already flat, which happens routinely when a
        strategy re-confirms its state.

        Args:
            trade_signal: The strategy's intent.
            bar: The bar that produced it, used for pricing.

        Returns:
            The order to submit, or ``None`` if nothing needs doing.
        """
        symbol = trade_signal.symbol
        current = self._portfolio.quantity_of(symbol)
        target = self._target_for(trade_signal, current)
        if target is None:
            return None

        delta = target - current
        if delta == ZERO:
            logger.debug(
                'Signal on %s implies no change (already at %s): %s',
                symbol,
                current,
                trade_signal.reason,
            )
            return None

        side = Side.BUY if delta > ZERO else Side.SELL
        order_type = trade_signal.order_type
        limit_price = trade_signal.limit_price

        # Honour the configured execution style when the strategy did not insist
        # on one, so order style is an operational choice rather than a code change.
        if order_type is OrderType.MARKET and limit_price is None:
            configured = resolve_order_type(self._config.execution.default_order_type)
            if configured is OrderType.LIMIT:
                order_type = OrderType.LIMIT
                limit_price = limit_price_for(
                    bar.close,
                    is_buy=side is Side.BUY,
                    offset_bps=self._config.execution.limit_offset_bps,
                )

        return OrderRequest(
            client_order_id=new_client_order_id(),
            symbol=symbol,
            side=side,
            quantity=abs(delta),
            order_type=order_type,
            limit_price=limit_price,
            reason=trade_signal.reason or f'{self._strategy.name}:{trade_signal.action.value}',
        )

    def _target_for(self, trade_signal: Signal, current: Decimal) -> Decimal | None:
        """Resolve a signal's action into an absolute target position.

        Args:
            trade_signal: The strategy's intent.
            current: The signed quantity currently held.

        Returns:
            The desired signed position, or ``None`` if the signal is unusable.
        """
        action = trade_signal.action
        requested = trade_signal.target_quantity

        if action is SignalAction.EXIT:
            return ZERO

        if action is SignalAction.SET_TARGET:
            if requested is None:
                logger.warning(
                    'SET_TARGET signal for %s has no target_quantity', trade_signal.symbol
                )
                return None
            return requested

        if requested is None or requested <= ZERO:
            logger.warning(
                '%s signal for %s has no usable quantity (%s)',
                action.value,
                trade_signal.symbol,
                requested,
            )
            return None

        # EXIT and SET_TARGET returned above, so only the two entry actions remain.
        return requested if action is SignalAction.ENTER_LONG else -requested

    # ----------------------------------------------------------------- #
    # Kill switch
    # ----------------------------------------------------------------- #

    def _on_kill_switch(self) -> None:
        """Cancel working orders and optionally flatten, then stop."""
        logger.error('Kill switch active: %s', self._risk.halt_reason)

        for order in list(self._broker.open_orders()):
            self._broker.cancel(order.client_order_id)

        if self._config.risk.flatten_on_kill:
            self.flatten()

        self.stop()

    def flatten(self) -> Sequence[OrderRequest]:
        """Submit orders to close every open position.

        Bypasses the risk manager on purpose: reducing exposure must always be
        possible, including when a limit breach is exactly why we are flattening.

        Returns:
            The orders submitted.
        """
        submitted: list[OrderRequest] = []
        for position in self._portfolio.open_positions:
            side = Side.SELL if position.is_long else Side.BUY
            request = OrderRequest(
                client_order_id=new_client_order_id(),
                symbol=position.symbol,
                side=side,
                quantity=abs(position.quantity),
                order_type=OrderType.MARKET,
                reason='flatten',
            )
            try:
                self._broker.submit(request)
            except OrderRejectedError as exc:
                logger.error('Could not flatten %s: %s', position.symbol, exc)
                continue
            submitted.append(request)
            logger.warning('Flattening %s: %s %s', position.symbol, side.value, request.quantity)
        return submitted
