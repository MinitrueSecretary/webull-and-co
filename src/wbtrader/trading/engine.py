"""The trading loop.

Wires the pieces together and owns everything the strategy deliberately does not:
sizing, order construction, risk checks, fill accounting and shutdown.

Per batch of bars (all bars sharing one timestamp; a single bar on feeds that
cannot say when a timestamp is complete), in order:

1. for each bar, mark the portfolio, let the broker fill anything resting, and
   apply the resulting fills, notifying the strategy;
2. re-check the daily loss limit, which can trip the kill switch on a mark alone;
3. ask the strategy for signals, once, with every bar in the batch;
4. turn each signal into an order, risk-check it, and submit it.

Fills are applied *before* signals are generated so a strategy always sees the
position its previous order produced. Getting that order wrong is how a strategy
ends up submitting the same entry twice.
"""

from __future__ import annotations

import logging
import signal as signal_module
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from types import FrameType

from wbtrader.broker.base import Broker
from wbtrader.broker.serialise import limit_price_for, new_client_order_id, resolve_order_type
from wbtrader.core.config import AppConfig
from wbtrader.core.enums import BrakeState, OrderType, Side, SignalAction
from wbtrader.core.errors import OrderRejectedError
from wbtrader.core.models import ZERO, Bar, OrderRequest, RiskState, Signal
from wbtrader.data.feed import BatchingFeed, MarketDataFeed, group_by_timestamp
from wbtrader.reference.view import ReferenceData
from wbtrader.strategy.base import Strategy, StrategyContext
from wbtrader.trading.brake import DrawdownBrake
from wbtrader.trading.portfolio import Portfolio
from wbtrader.trading.risk import EntryContext, RiskManager
from wbtrader.trading.sizing import size_position
from wbtrader.trading.stops import StopManager

logger = logging.getLogger(__name__)


_PERCENT = Decimal('100')


@dataclass(slots=True)
class _Entry:
    """An entry the engine submitted, tracked until the position closes.

    Attributes:
        quantity: Shares ordered.
        risk_per_share: Initial risk per share, zero when the strategy gave none.
        opened: Whether the position has been seen open.
    """

    quantity: Decimal
    risk_per_share: Decimal
    opened: bool = False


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
        on_batch_processed: Callable[[Sequence[Bar], Portfolio], None] | None = None,
        sector_of: Callable[[str], str | None] | None = None,
        reference: ReferenceData | None = None,
    ) -> None:
        """Initialise the engine.

        Args:
            strategy: The strategy to run.
            feed: Source of closed bars.
            broker: Execution backend.
            portfolio: Position and P&L accounting.
            config: Application configuration.
            on_batch_processed: Optional observer invoked after each batch of bars
                is fully processed. The backtester uses it to sample the equity
                curve once per timestamp, which is why it can share this loop
                rather than reimplement it.
            sector_of: Maps a symbol to its sector, for the per-sector position cap.
                Defaults to the reference data's, when that is given.
            reference: Universe reference data, exposed to the strategy as
                ``ctx.reference``.
        """
        self._strategy = strategy
        self._feed = feed
        self._broker = broker
        self._portfolio = portfolio
        self._config = config
        self._brake = (
            DrawdownBrake(config.risk.drawdown_brake) if config.risk.drawdown_brake else None
        )
        self._reference = reference
        if sector_of is None and reference is not None:
            sector_of = reference.sector_of
        self._risk = RiskManager(config.risk, portfolio, brake=self._brake, sector_of=sector_of)
        self._entries: dict[str, _Entry] = {}
        self._stops = StopManager(broker, portfolio)
        self._ctx = StrategyContext(portfolio, {}, symbols=feed.symbols)
        self._ctx.attach_stop_lookup(self._stops.price)
        self._ctx.attach_risk_state_lookup(self.risk_state)
        self._ctx.attach_reference(reference)
        self._on_batch_processed = on_batch_processed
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
        self._ctx.attach_stop_lookup(self._stops.price)
        self._ctx.attach_risk_state_lookup(self.risk_state)
        self._ctx.attach_reference(self._reference)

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
            for batch in self._batches():
                if self._stop_event.is_set():
                    break
                self.process_batch(batch)
                if self._risk.is_halted:
                    self._on_kill_switch()
                    break
        except KeyboardInterrupt:
            logger.info('Interrupted; shutting down')
        finally:
            self.shutdown()

    def _batches(self) -> Iterator[list[Bar]]:
        """Return the feed's bars grouped by timestamp.

        Uses the feed's own batching when it has one. Otherwise falls back to
        grouping the plain stream, which releases a timestamp only when the next
        one begins, so a cross-sectional strategy acts a bar late on such a feed.
        """
        if isinstance(self._feed, BatchingFeed):
            return self._feed.stream_batches()
        if type(self._strategy).on_bars is not Strategy.on_bars:
            logger.warning(
                'Feed %s cannot signal when a timestamp is complete; %s will act on each '
                'timestamp only once the next one arrives',
                type(self._feed).__name__,
                self._strategy.name,
            )
        return group_by_timestamp(self._feed.stream())

    def _warm_up(self) -> None:
        """Load history, sync live positions, and prime the strategy."""
        if self._broker.is_live:
            self._portfolio.sync_positions(self._broker.positions())
            balance = self._broker.balance()
            if balance.cash_balance > ZERO:
                self._portfolio.cash = balance.cash_balance
                self._portfolio.starting_cash = balance.total_value or balance.cash_balance

        self._stops.adopt(self._broker.open_orders())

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
        """Run one full cycle for a single closed bar.

        Equivalent to :meth:`process_batch` with a one-bar batch.

        Args:
            bar: The bar that just closed.
        """
        self.process_batch([bar])

    def process_batch(self, bars: Sequence[Bar]) -> None:
        """Run one full cycle for the closed bars of one timestamp.

        Exposed separately from :meth:`run` so the backtester can drive the exact
        same logic from a list of historical bars.

        Args:
            bars: Bars sharing a timestamp, one per symbol that has a bar then.
        """
        if not bars:
            return
        self._bars_processed += len(bars)
        self._risk.roll_day_if_needed(bars[0].timestamp)

        # Every bar is marked, and the broker fills resting orders against it,
        # before the strategy runs, so it sees the positions its last orders
        # produced and equity that reflects the whole cross-section.
        for bar in bars:
            # Dividends go to whoever held going into the ex-date, so they are
            # credited before this bar's fills change the position.
            credited = self._portfolio.credit_dividend(bar.symbol, bar.dividend)
            if credited:
                logger.debug('Dividend on %s: %s credited', bar.symbol, credited)
            self._mark(bar.symbol, bar.close)
            self._broker.on_bar(bar)
            self._drain_fills()
        self._stops.reconcile()
        self._refresh_entries()
        if self._brake is not None:
            self._brake.update(self._portfolio.equity)
        self._ctx.set_now(bars[0].timestamp)

        # A losing mark can trip the kill switch even on a batch where the
        # strategy would not have traded, so this runs before signals are requested.
        signals = (
            self._strategy.on_bars({bar.symbol: bar for bar in bars}, self._ctx)
            if self._risk.check_daily_loss()
            else []
        )
        if signals:
            stop_ids = self._stops.order_ids
            self._risk.set_open_order_count(
                sum(1 for o in self._broker.open_orders() if o.client_order_id not in stop_ids)
            )
            for trade_signal in signals:
                self._handle_signal(trade_signal)

        if self._on_batch_processed is not None:
            self._on_batch_processed(bars, self._portfolio)

    # ----------------------------------------------------------------- #
    # Portfolio-level risk state
    # ----------------------------------------------------------------- #

    def risk_state(self) -> RiskState:
        """Snapshot of position count, heat and brake state for strategies.

        Returns:
            The current risk state.
        """
        occupied = len(self._occupied())
        cap = self._risk.effective_max_positions
        equity = self._portfolio.equity
        heat = float(self._open_risk() / equity * _PERCENT) if equity > ZERO else 0.0
        return RiskState(
            brake=self._brake.state if self._brake else BrakeState.NORMAL,
            open_positions=occupied,
            max_positions=cap,
            free_slots=None if cap is None else max(0, cap - occupied),
            heat_pct=heat,
            risk_per_trade_pct=self._risk_per_trade_pct(),
        )

    def _risk_per_trade_pct(self) -> Decimal:
        """Risk fraction for the next entry, reduced while the brake is on."""
        reduced = self._brake.reduced_risk_pct if self._brake else None
        return reduced if reduced is not None else self._config.sizing.risk_per_trade_pct

    def _occupied(self) -> frozenset[str]:
        """Symbols held long or with an entry still working."""
        held = {p.symbol for p in self._portfolio.open_positions if p.quantity > ZERO}
        return frozenset(held | self._entries.keys())

    def _open_risk(self) -> Decimal:
        """Open risk to stops across the portfolio, in currency.

        A held position is measured from its last price down to its stop, so a
        stop that has trailed up frees heat. Until a stop exists, its initial risk
        per share stands in. Entries still working count at their initial risk.
        """
        total = ZERO
        for symbol in self._occupied():
            quantity = self._portfolio.quantity_of(symbol)
            entry = self._entries.get(symbol)
            if quantity > ZERO:
                stop = self._stops.price(symbol)
                last = self._last_price.get(symbol)
                if stop is not None and last is not None:
                    per_share = max(ZERO, last - stop)
                else:
                    per_share = entry.risk_per_share if entry else ZERO
                total += quantity * per_share
            elif entry is not None:
                total += entry.quantity * entry.risk_per_share
        return total

    def _pending_entry_cost(self) -> Decimal:
        """Cash committed to entries that have been submitted but not yet filled."""
        total = ZERO
        for symbol, entry in self._entries.items():
            price = self._last_price.get(symbol)
            if not entry.opened and price is not None:
                total += entry.quantity * price
        return total

    def _refresh_entries(self) -> None:
        """Retire entry records whose position has closed or whose order is gone."""
        working_buys: set[str] | None = None
        for symbol, entry in list(self._entries.items()):
            if self._portfolio.quantity_of(symbol) > ZERO:
                entry.opened = True
            elif entry.opened:
                del self._entries[symbol]
            else:
                # Not filled yet: keep it only while the broker still has it working.
                if working_buys is None:
                    working_buys = {
                        o.symbol for o in self._broker.open_orders() if o.side is Side.BUY
                    }
                if symbol not in working_buys:
                    del self._entries[symbol]

    def _size_entry(self, trade_signal: Signal, reference: Decimal) -> Signal | None:
        """Fill in the quantity of a risk-sized entry.

        Returns the signal unchanged unless it is an entry carrying
        ``risk_per_share`` and no explicit quantity.

        Returns:
            The signal to act on, or ``None`` when the entry is too small to take.
        """
        if (
            trade_signal.action is not SignalAction.ENTER_LONG
            or trade_signal.target_quantity is not None
            or trade_signal.risk_per_share is None
        ):
            return trade_signal

        # Entries submitted but not yet filled have not left the cash balance, so
        # without this every entry in a batch would be sized against the same cash.
        result = size_position(
            self._config.sizing,
            equity=self._portfolio.equity,
            cash=self._portfolio.cash - self._pending_entry_cost(),
            price=reference,
            risk_per_share=trade_signal.risk_per_share,
            risk_per_trade_pct=self._risk_per_trade_pct(),
        )
        if result.quantity <= ZERO:
            logger.info('Skipping entry on %s: %s', trade_signal.symbol, result.reason)
            return None
        return replace(trade_signal, target_quantity=result.quantity)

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

    def _handle_signal(self, trade_signal: Signal) -> None:
        """Size, risk-check and submit the order a signal implies."""
        reference = self._last_price.get(trade_signal.symbol)
        if reference is None:
            logger.warning('Ignoring signal on %s: no price seen yet', trade_signal.symbol)
            return
        if trade_signal.action is SignalAction.SET_STOP:
            self._stops.set_stop(
                trade_signal.symbol,
                trade_signal.stop_price,
                last_price=reference,
                reason=trade_signal.reason,
            )
            return
        if trade_signal.action is SignalAction.CANCEL_STOP:
            self._stops.cancel_stop(trade_signal.symbol)
            return

        sized = self._size_entry(trade_signal, reference)
        if sized is None:
            return
        trade_signal = sized

        request = self._build_order(trade_signal, reference)
        if request is None:
            return

        is_entry = request.side is Side.BUY and self._portfolio.quantity_of(request.symbol) <= ZERO
        entry_context = (
            EntryContext(
                occupied=self._occupied(),
                open_risk=self._open_risk(),
                new_risk=request.quantity * (trade_signal.risk_per_share or ZERO),
            )
            if is_entry
            else None
        )
        decision = self._risk.check(request, reference, entry_context)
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
        self._stops.release_on_exit(request)
        if is_entry:
            self._entries[request.symbol] = _Entry(
                request.quantity, trade_signal.risk_per_share or ZERO
            )

    def _build_order(self, trade_signal: Signal, reference: Decimal) -> OrderRequest | None:
        """Translate a signal into a concrete order.

        Returns ``None`` when the signal implies no change — for example an exit
        on a position that is already flat, which happens routinely when a
        strategy re-confirms its state.

        Args:
            trade_signal: The strategy's intent.
            reference: Latest price of the symbol, used for limit pricing.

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
                    reference,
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
            time_in_force=trade_signal.time_in_force,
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
        self._stops.clear()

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
