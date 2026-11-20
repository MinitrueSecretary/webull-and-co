"""Simulated execution against live or historical bars.

This is the default broker. It never calls the order API, so a misconfigured
strategy costs nothing.

Fill timing is the part that matters. An order submitted in response to a closed
bar is filled against the **next** bar, never the bar that triggered it. Filling
at the triggering bar's close would let a strategy trade on information it could
not have had in time — the single most common way a backtest flatters itself.

Fill rules:

* Market orders fill at the next bar's open, moved adversely by ``slippage_bps``.
* Buy limits fill when the next bar's low touches the limit; sell limits when its
  high does. The fill price is the better of the limit and the bar's open, which
  models an order that was already resting when the market gapped through it.
* Stop orders arm when a bar's range crosses the stop, then fill like a market
  order. A bar that *opens* through the stop (a gap) fills at the open, not the
  stop price, so gap risk shows up in the results. Otherwise they fill at the
  stop price plus slippage. A sell stop never sells more than the position
  holds, so a stop and an exit order that both trigger cannot create a short.
* ``DAY`` orders get one bar to fill and then expire. ``GTC`` orders, such as
  protective stops, rest until they fill or are cancelled.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from decimal import Decimal

from wbtrader.broker.serialise import new_client_order_id
from wbtrader.core.config import PaperConfig
from wbtrader.core.enums import OrderStatus, OrderType, Side, TimeInForce
from wbtrader.core.models import (
    ZERO,
    AccountBalance,
    Bar,
    Fill,
    Order,
    OrderRequest,
    Position,
    PreviewResult,
)
from wbtrader.trading.portfolio import Portfolio

logger = logging.getLogger(__name__)

_BPS = Decimal('10000')
_PERCENT = Decimal('100')


class PaperBroker:
    """Simulates order execution against bars, tracking cash and positions."""

    def __init__(self, config: PaperConfig) -> None:
        """Initialise the broker.

        Args:
            config: Starting cash, slippage and commission settings.
        """
        self._config = config
        self._portfolio = Portfolio(cash=config.starting_cash)
        self._resting: dict[str, tuple[OrderRequest, Order]] = {}
        self._pending_fills: list[Fill] = []
        self._history: dict[str, Order] = {}

    @property
    def is_live(self) -> bool:
        """Always ``False``: this broker never contacts the market."""
        return False

    @property
    def portfolio(self) -> Portfolio:
        """The broker's own books.

        These are the *simulated broker's* records, the counterpart of what the
        real broker holds server-side. They are deliberately a different object
        from the engine's portfolio: the engine builds its own view by applying
        the fills returned from :meth:`poll_fills`, exactly as it does in live
        trading. Sharing one object between the two would double-count every
        fill and make a paper run behave unlike a live one.
        """
        return self._portfolio

    # ----------------------------------------------------------------- #
    # Broker protocol
    # ----------------------------------------------------------------- #

    def preview(self, request: OrderRequest) -> PreviewResult:
        """Estimate the cost of an order without queueing it.

        Args:
            request: The order to check.

        Returns:
            Always approved, with an estimated cost when a price is known.
        """
        reference = request.limit_price or self._last_price(request.symbol)
        cost = request.quantity * reference if reference > ZERO else None
        return PreviewResult(
            ok=True,
            message='paper preview',
            estimated_cost=cost,
            estimated_commission=self._commission(request.quantity, reference),
        )

    def submit(self, request: OrderRequest) -> Order:
        """Queue an order to be filled against the next bar.

        Args:
            request: The order to submit.

        Returns:
            The order in :attr:`~wbtrader.core.enums.OrderStatus.SUBMITTED` state.
        """
        client_order_id = request.client_order_id or new_client_order_id()
        order = Order(
            client_order_id=client_order_id,
            symbol=request.symbol,
            side=request.side,
            quantity=request.quantity,
            status=OrderStatus.SUBMITTED,
            order_type=request.order_type,
            limit_price=request.limit_price,
            stop_price=request.stop_price,
            message=request.reason,
        )
        self._resting[client_order_id] = (request, order)
        self._history[client_order_id] = order
        logger.info(
            'PAPER submit %s %s %s %s%s',
            request.side.value,
            request.quantity,
            request.symbol,
            request.order_type.value,
            f' @ {request.limit_price}' if request.limit_price else '',
        )
        return order

    def cancel(self, client_order_id: str) -> bool:
        """Remove a resting order.

        Args:
            client_order_id: Handle returned by :meth:`submit`.

        Returns:
            ``True`` if an order was removed, ``False`` if it was already gone.
        """
        entry = self._resting.pop(client_order_id, None)
        if entry is None:
            return False
        _, order = entry
        self._history[client_order_id] = _with_status(order, OrderStatus.CANCELLED)
        logger.info('PAPER cancel %s', client_order_id)
        return True

    def open_orders(self) -> Sequence[Order]:
        """Return orders still waiting for a fill."""
        return [order for _, order in self._resting.values()]

    def poll_fills(self) -> Sequence[Fill]:
        """Return fills generated since the last call, then clear them."""
        fills = list(self._pending_fills)
        self._pending_fills.clear()
        return fills

    def positions(self) -> Sequence[Position]:
        """Return simulated holdings."""
        return self._portfolio.open_positions

    def balance(self) -> AccountBalance:
        """Return the simulated cash and equity."""
        return AccountBalance(
            account_id='PAPER',
            total_value=self._portfolio.equity,
            cash_balance=self._portfolio.cash,
            buying_power=max(ZERO, self._portfolio.cash),
            unrealised_pnl=self._portfolio.unrealised_pnl,
        )

    def on_bar(self, bar: Bar) -> None:
        """Mark positions to the new bar and try to fill resting orders.

        Args:
            bar: The bar that just closed.
        """
        # Holders going into the ex-date earn the dividend, so credit it before this
        # bar's fills change the position.
        self._portfolio.credit_dividend(bar.symbol, bar.dividend)
        self._portfolio.mark(bar.symbol, bar.close)

        for client_order_id, (request, order) in list(self._resting.items()):
            if request.symbol != bar.symbol:
                continue
            quantity = self._fillable_quantity(request)
            if quantity <= ZERO:
                del self._resting[client_order_id]
                self._history[client_order_id] = _with_status(order, OrderStatus.CANCELLED)
                logger.warning(
                    'PAPER dropped %s %s stop: nothing left to sell',
                    request.symbol,
                    client_order_id,
                )
                continue

            fill_price = self._fill_price(request, bar)
            if fill_price is None:
                if request.time_in_force is TimeInForce.DAY:
                    del self._resting[client_order_id]
                    self._history[client_order_id] = _with_status(order, OrderStatus.EXPIRED)
                    logger.info('PAPER expired unfilled DAY order %s', client_order_id)
                continue

            del self._resting[client_order_id]
            fill = Fill(
                client_order_id=client_order_id,
                symbol=request.symbol,
                side=request.side,
                quantity=quantity,
                price=fill_price,
                timestamp=bar.timestamp,
                commission=self._commission(quantity, fill_price),
                reason=request.reason,
            )
            self._portfolio.apply_fill(fill)
            self._pending_fills.append(fill)
            self._history[client_order_id] = Order(
                client_order_id=client_order_id,
                symbol=order.symbol,
                side=order.side,
                quantity=order.quantity,
                status=OrderStatus.FILLED,
                order_type=order.order_type,
                filled_quantity=quantity,
                average_fill_price=fill_price,
                limit_price=order.limit_price,
                stop_price=order.stop_price,
                message=order.message,
            )
            logger.info(
                'PAPER fill %s %s %s @ %s (%s)',
                request.side.value,
                quantity,
                request.symbol,
                fill_price,
                request.reason or 'no reason given',
            )

    # ----------------------------------------------------------------- #
    # Fill simulation
    # ----------------------------------------------------------------- #

    def _fill_price(self, request: OrderRequest, bar: Bar) -> Decimal | None:
        """Decide whether and at what price an order fills against ``bar``.

        Args:
            request: The resting order.
            bar: The bar to fill against.

        Returns:
            The fill price, or ``None`` if the order does not fill on this bar.
        """
        is_buy = request.side is Side.BUY

        if request.order_type is OrderType.MARKET:
            return self._slipped(bar.open, is_buy=is_buy)

        if request.order_type is OrderType.LIMIT:
            limit = request.limit_price
            assert limit is not None  # guaranteed by OrderRequest validation
            if is_buy and bar.low <= limit:
                # A gap below the limit fills at the better (opening) price.
                return min(limit, bar.open)
            if not is_buy and bar.high >= limit:
                return max(limit, bar.open)
            return None

        stop = request.stop_price
        if stop is None:
            return None
        triggered = bar.high >= stop if is_buy else bar.low <= stop
        if not triggered:
            return None
        # A bar that opens beyond the stop gapped through it: the order trades at
        # the open, which is worse than the stop for the holder.
        gapped = bar.open >= stop if is_buy else bar.open <= stop
        return self._slipped(bar.open if gapped else stop, is_buy=is_buy)

    def _fillable_quantity(self, request: OrderRequest) -> Decimal:
        """Return how much of an order may execute.

        A sell stop protects a long position, so it is capped at what is held.
        Other orders fill in full.
        """
        if request.order_type is OrderType.STOP_LOSS and request.side is Side.SELL:
            held = self._portfolio.quantity_of(request.symbol)
            return min(request.quantity, max(held, ZERO))
        return request.quantity

    def _slipped(self, price: Decimal, *, is_buy: bool) -> Decimal:
        """Move a price adversely by the configured slippage."""
        offset = price * self._config.slippage_bps / _BPS
        return price + offset if is_buy else max(price - offset, Decimal('0.0001'))

    def _commission(self, quantity: Decimal, price: Decimal) -> Decimal:
        """Compute commission for ``quantity`` shares at ``price``.

        The percentage-of-value and per-share components are summed, then the
        configured minimum is applied to any non-zero result.
        """
        value_part = quantity * price * self._config.commission_pct / _PERCENT
        raw = value_part + quantity * self._config.commission_per_share
        return max(raw, self._config.commission_minimum) if raw > ZERO else raw

    def _last_price(self, symbol: str) -> Decimal:
        """Return the last marked price for a symbol, or zero if unmarked."""
        position = self._portfolio.positions.get(symbol)
        return position.last_price if position else ZERO

    def order_history(self) -> Sequence[Order]:
        """Return every order submitted this session, in submission order."""
        return list(self._history.values())


def _with_status(order: Order, status: OrderStatus) -> Order:
    """Return a copy of ``order`` with a different status."""
    return Order(
        client_order_id=order.client_order_id,
        symbol=order.symbol,
        side=order.side,
        quantity=order.quantity,
        status=status,
        order_type=order.order_type,
        filled_quantity=order.filled_quantity,
        average_fill_price=order.average_fill_price,
        limit_price=order.limit_price,
        broker_order_id=order.broker_order_id,
        created_at=order.created_at,
        message=order.message,
        stop_price=order.stop_price,
    )
