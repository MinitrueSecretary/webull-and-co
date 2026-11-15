"""Protective stop management.

The engine keeps at most one resting protective stop per held symbol: a GTC sell
stop for the whole long position. Strategies express intent (``SET_STOP`` /
``CANCEL_STOP``); this module turns that into broker orders and keeps the two in
step as fills change the position.

Protective stops deliberately bypass the risk manager. They only ever reduce
risk, and the generic limits misfire on them: a daily order budget or open-order
cap that blocks a stop update leaves a position unprotected. In place of those
limits, :meth:`StopManager.set_stop` validates the stop itself (see there), and a
stop can never be lowered, which also bounds how many orders a buggy strategy
can generate.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal

from wbtrader.broker.base import Broker
from wbtrader.broker.serialise import new_client_order_id
from wbtrader.core.enums import OrderType, Side, TimeInForce
from wbtrader.core.errors import OrderRejectedError
from wbtrader.core.models import ZERO, Order, OrderRequest
from wbtrader.trading.portfolio import Portfolio

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ProtectiveStop:
    """A resting protective stop.

    Attributes:
        client_order_id: Handle of the broker order.
        price: Stop trigger price.
        quantity: Shares the stop covers.
    """

    client_order_id: str
    price: Decimal
    quantity: Decimal


class StopManager:
    """Owns the protective stop for each symbol."""

    def __init__(self, broker: Broker, portfolio: Portfolio) -> None:
        """Initialise the manager.

        Args:
            broker: Execution backend that stop orders are sent to.
            portfolio: The engine's books, used to size and validate stops.
        """
        self._broker = broker
        self._portfolio = portfolio
        self._stops: dict[str, ProtectiveStop] = {}

    def price(self, symbol: str) -> Decimal | None:
        """Return the current stop price for a symbol, if one is resting.

        Args:
            symbol: Instrument ticker.

        Returns:
            The stop price, or ``None`` when unprotected.
        """
        stop = self._stops.get(symbol)
        return stop.price if stop else None

    @property
    def order_ids(self) -> frozenset[str]:
        """Client order ids of every managed stop."""
        return frozenset(stop.client_order_id for stop in self._stops.values())

    def adopt(self, orders: Iterable[Order]) -> int:
        """Take over sell stops already resting at the broker, e.g. after a restart.

        Only stops on symbols currently held long are adopted. If several stops
        rest on one symbol the highest is managed and the rest are left alone,
        with a warning, rather than cancelled behind the user's back.

        Args:
            orders: The broker's working orders.

        Returns:
            How many stops were adopted.
        """
        candidates: dict[str, list[Order]] = {}
        for order in orders:
            if (
                order.order_type is OrderType.STOP_LOSS
                and order.side is Side.SELL
                and order.stop_price is not None
                and order.is_open
                and self._portfolio.quantity_of(order.symbol) > ZERO
            ):
                candidates.setdefault(order.symbol, []).append(order)

        adopted = 0
        for symbol, found in candidates.items():
            found.sort(key=lambda o: o.stop_price or ZERO, reverse=True)
            best = found[0]
            if not best.client_order_id:
                logger.warning(
                    'Found a stop on %s but the broker gave no client order id; '
                    'cannot manage it. Cancel it manually or it will not be tracked.',
                    symbol,
                )
                continue
            if len(found) > 1:
                logger.warning(
                    '%d stops rest on %s; managing the highest and leaving the others',
                    len(found),
                    symbol,
                )
            assert best.stop_price is not None
            self._stops[symbol] = ProtectiveStop(
                best.client_order_id, best.stop_price, best.remaining_quantity or best.quantity
            )
            logger.info('Adopted existing stop on %s at %s', symbol, best.stop_price)
            adopted += 1
        return adopted

    def set_stop(
        self,
        symbol: str,
        price: Decimal | None,
        *,
        last_price: Decimal | None,
        reason: str = '',
    ) -> bool:
        """Place the protective stop for a symbol, or raise an existing one.

        The stop is validated rather than risk-checked. It is rejected, with a
        warning, unless the symbol is held long, the price is positive, and the
        price is below the last price (a sell stop at or above the market would
        trigger immediately). A stop never moves down: a lower price than the one
        resting is ignored. To loosen a stop, cancel it first.

        Args:
            symbol: Instrument ticker.
            price: Desired stop price.
            last_price: Latest price seen for the symbol.
            reason: Explanation, logged and carried on the order.

        Returns:
            ``True`` if a stop is in force at the requested price afterwards.
        """
        quantity = self._portfolio.quantity_of(symbol)
        if quantity <= ZERO:
            logger.warning('Ignoring SET_STOP on %s: no long position', symbol)
            return False
        if price is None or price <= ZERO:
            logger.warning('Ignoring SET_STOP on %s: invalid stop price %s', symbol, price)
            return False
        if last_price is None or price >= last_price:
            logger.warning(
                'Ignoring SET_STOP on %s: stop %s is not below the last price %s',
                symbol,
                price,
                last_price,
            )
            return False

        current = self._stops.get(symbol)
        if current is not None:
            if price < current.price:
                logger.debug(
                    'Ignoring SET_STOP on %s: %s would lower the stop at %s',
                    symbol,
                    price,
                    current.price,
                )
                return False
            if price == current.price and quantity == current.quantity:
                return True
            self._broker.cancel(current.client_order_id)
            del self._stops[symbol]

        return self._place(symbol, price, quantity, reason or 'protective stop')

    def cancel_stop(self, symbol: str) -> None:
        """Cancel the protective stop on a symbol, if any.

        Args:
            symbol: Instrument ticker.
        """
        stop = self._stops.pop(symbol, None)
        if stop is not None:
            self._broker.cancel(stop.client_order_id)
            logger.info('Cancelled stop on %s (was %s)', symbol, stop.price)

    def release_on_exit(self, request: OrderRequest) -> None:
        """Drop the stop once an accepted order will close the whole position.

        Called only after the broker accepted the exit, so a rejected exit leaves
        the position protected. Partial exits keep the stop; :meth:`reconcile`
        resizes it once the fill arrives.

        Args:
            request: The order the broker just accepted.
        """
        if request.side is not Side.SELL or request.symbol not in self._stops:
            return
        if request.quantity >= self._portfolio.quantity_of(request.symbol):
            self.cancel_stop(request.symbol)

    def reconcile(self) -> None:
        """Bring stops back in line with the position after fills.

        * Flat position: cancel the stop.
        * Position size changed: re-place the stop at the same price for the new size.
        * Stop no longer working at the broker while still holding: forget it, so
          the strategy can place a new one.
        """
        if not self._stops:
            return
        working = {order.client_order_id for order in self._broker.open_orders()}

        for symbol, stop in list(self._stops.items()):
            quantity = self._portfolio.quantity_of(symbol)
            if quantity <= ZERO:
                self.cancel_stop(symbol)
            elif stop.client_order_id not in working:
                logger.warning(
                    'Stop on %s is no longer working at the broker; forgetting it', symbol
                )
                del self._stops[symbol]
            elif quantity != stop.quantity:
                self._broker.cancel(stop.client_order_id)
                del self._stops[symbol]
                self._place(symbol, stop.price, quantity, 'protective stop resized')

    def clear(self) -> None:
        """Forget every stop, after the caller has cancelled all broker orders."""
        self._stops.clear()

    def _place(self, symbol: str, price: Decimal, quantity: Decimal, reason: str) -> bool:
        """Submit a GTC sell stop and record it."""
        request = OrderRequest(
            client_order_id=new_client_order_id(),
            symbol=symbol,
            side=Side.SELL,
            quantity=quantity,
            order_type=OrderType.STOP_LOSS,
            stop_price=price,
            time_in_force=TimeInForce.GTC,
            reason=reason,
        )
        try:
            self._broker.submit(request)
        except OrderRejectedError as exc:
            logger.error('Broker rejected the stop on %s at %s: %s', symbol, price, exc)
            return False
        self._stops[symbol] = ProtectiveStop(request.client_order_id, price, quantity)
        logger.info('Stop on %s set at %s for %s shares (%s)', symbol, price, quantity, reason)
        return True
