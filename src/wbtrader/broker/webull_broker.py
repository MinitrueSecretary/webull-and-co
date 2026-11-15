"""Live order execution through the Webull v3 order API.

Every submission runs preview → place → track:

1. ``preview_order`` surfaces buying-power and margin rejections before anything
   is sent for real. Disable with ``execution.preview: false`` if the extra
   round trip matters more than the safety.
2. ``place_order`` submits, using our own ``client_order_id`` as the handle.
3. Order state is re-polled on each bar. Fills are derived by differencing the
   filled quantity against what was last seen, so a partially-filled order that
   fills further produces exactly one new :class:`~wbtrader.core.models.Fill` for the
   incremental quantity, and nothing is double-counted.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from decimal import Decimal

from wbtrader.api.client import WebullClient
from wbtrader.broker.serialise import new_client_order_id, to_payload
from wbtrader.core.config import ExecutionConfig
from wbtrader.core.errors import OrderRejectedError, WebullAPIError
from wbtrader.core.models import (
    ZERO,
    AccountBalance,
    Bar,
    Fill,
    Order,
    OrderRequest,
    Position,
    PreviewResult,
    utc_now,
)

logger = logging.getLogger(__name__)


class WebullBroker:
    """Submits real orders to a Webull trading account."""

    def __init__(
        self,
        client: WebullClient,
        account_id: str,
        config: ExecutionConfig,
    ) -> None:
        """Initialise the broker.

        Args:
            client: Authenticated API client.
            account_id: Trading account orders are placed against.
            config: Execution settings, including whether to preview.
        """
        self._client = client
        self._account_id = account_id
        self._config = config
        self._tracked: dict[str, Order] = {}
        self._filled_seen: dict[str, Decimal] = {}
        self._pending_fills: list[Fill] = []

    @property
    def is_live(self) -> bool:
        """Always ``True``: this broker sends real orders."""
        return True

    @property
    def account_id(self) -> str:
        """The trading account orders are placed against."""
        return self._account_id

    # ----------------------------------------------------------------- #
    # Broker protocol
    # ----------------------------------------------------------------- #

    def preview(self, request: OrderRequest) -> PreviewResult:
        """Run the broker's pre-trade check.

        Args:
            request: The order to check.

        Returns:
            The broker's verdict. A transport failure is reported as a
            non-approval rather than raised, so the caller decides whether to
            proceed without the check.
        """
        payload = to_payload(request)
        try:
            return self._client.preview_order(self._account_id, payload)
        except WebullAPIError as exc:
            logger.warning('Preview failed for %s: %s', request.symbol, exc)
            return PreviewResult(ok=False, message=str(exc))

    def submit(self, request: OrderRequest) -> Order:
        """Preview then submit an order.

        Args:
            request: The order to submit.

        Returns:
            The broker's initial view of the order.

        Raises:
            OrderRejectedError: If the preview fails or the submission is refused.
        """
        if not request.client_order_id:
            request = _with_client_order_id(request, new_client_order_id())

        if self._config.preview:
            verdict = self.preview(request)
            if not verdict.ok:
                raise OrderRejectedError(
                    f'Preview rejected {request.side.value} {request.quantity} '
                    f'{request.symbol}: {verdict.message}'
                )
            logger.debug('Preview ok for %s (cost %s)', request.symbol, verdict.estimated_cost)

        payload = to_payload(request)
        logger.warning(
            'LIVE submit %s %s %s %s%s (%s)',
            request.side.value,
            request.quantity,
            request.symbol,
            request.order_type.value,
            f' @ {request.limit_price}' if request.limit_price else '',
            request.reason or 'no reason given',
        )

        try:
            order = self._client.place_order(self._account_id, payload)
        except WebullAPIError as exc:
            raise OrderRejectedError(
                f'Broker refused {request.side.value} {request.quantity} {request.symbol}: {exc}'
            ) from exc

        self._tracked[order.client_order_id] = order
        self._filled_seen.setdefault(order.client_order_id, ZERO)
        return order

    def cancel(self, client_order_id: str) -> bool:
        """Cancel a working order.

        Args:
            client_order_id: Handle returned by :meth:`submit`.

        Returns:
            ``True`` if the broker accepted the cancellation.
        """
        try:
            self._client.cancel_order(self._account_id, client_order_id)
        except WebullAPIError as exc:
            logger.warning('Cancel failed for %s: %s', client_order_id, exc)
            return False
        logger.info('Cancelled order %s', client_order_id)
        return True

    def cancel_all(self) -> int:
        """Cancel every working order on the account.

        Used by the kill switch, where a best-effort sweep matters more than
        precise bookkeeping.

        Returns:
            The number of orders successfully cancelled.
        """
        cancelled = 0
        for order in self.open_orders():
            if self.cancel(order.client_order_id):
                cancelled += 1
        return cancelled

    def open_orders(self) -> Sequence[Order]:
        """Return working orders reported by the broker.

        Returns:
            Open orders, or the locally tracked ones if the query fails.
        """
        try:
            return self._client.get_open_orders(self._account_id)
        except WebullAPIError as exc:
            logger.warning('Could not fetch open orders: %s', exc)
            return [order for order in self._tracked.values() if order.is_open]

    def poll_fills(self) -> Sequence[Fill]:
        """Return fills observed since the last call.

        Returns:
            One fill per incremental executed quantity, then clears the buffer.
        """
        self._refresh_tracked()
        fills = list(self._pending_fills)
        self._pending_fills.clear()
        return fills

    def positions(self) -> Sequence[Position]:
        """Return the account's holdings.

        Returns:
            Open positions, or an empty list if the query fails.
        """
        try:
            return self._client.get_positions(self._account_id)
        except WebullAPIError as exc:
            logger.warning('Could not fetch positions: %s', exc)
            return []

    def balance(self) -> AccountBalance:
        """Return the account's cash and buying power.

        Returns:
            The balance, or zeros if the query fails.
        """
        try:
            return self._client.get_balance(self._account_id)
        except WebullAPIError as exc:
            logger.warning('Could not fetch balance: %s', exc)
            return AccountBalance(account_id=self._account_id)

    def on_bar(self, bar: Bar) -> None:
        """No-op: the live broker's state comes from the API, not from bars.

        Args:
            bar: The bar that just closed; ignored.
        """

    # ----------------------------------------------------------------- #
    # Fill derivation
    # ----------------------------------------------------------------- #

    def _refresh_tracked(self) -> None:
        """Re-poll tracked orders and emit fills for newly executed quantity."""
        for client_order_id, tracked in list(self._tracked.items()):
            if not tracked.is_open:
                continue
            try:
                current = self._client.get_order(self._account_id, client_order_id)
            except WebullAPIError as exc:
                logger.warning('Could not refresh order %s: %s', client_order_id, exc)
                continue

            self._tracked[client_order_id] = current
            self._emit_incremental_fill(client_order_id, current)

            if not current.is_open:
                logger.info(
                    'Order %s reached %s (filled %s/%s)',
                    client_order_id,
                    current.status.value,
                    current.filled_quantity,
                    current.quantity,
                )

    def _emit_incremental_fill(self, client_order_id: str, order: Order) -> None:
        """Queue a fill for the quantity executed since this order was last seen."""
        seen = self._filled_seen.get(client_order_id, ZERO)
        delta = order.filled_quantity - seen
        if delta <= ZERO:
            return

        price = order.average_fill_price or order.limit_price
        if price is None or price <= ZERO:
            logger.warning(
                'Order %s filled %s but reported no price; skipping fill accounting',
                client_order_id,
                delta,
            )
            return

        self._filled_seen[client_order_id] = order.filled_quantity
        self._pending_fills.append(
            Fill(
                client_order_id=client_order_id,
                symbol=order.symbol,
                side=order.side,
                quantity=delta,
                price=price,
                timestamp=order.created_at or utc_now(),
            )
        )


def _with_client_order_id(request: OrderRequest, client_order_id: str) -> OrderRequest:
    """Return a copy of ``request`` carrying a generated client order id."""
    return OrderRequest(
        client_order_id=client_order_id,
        symbol=request.symbol,
        side=request.side,
        quantity=request.quantity,
        order_type=request.order_type,
        limit_price=request.limit_price,
        stop_price=request.stop_price,
        time_in_force=request.time_in_force,
        reason=request.reason,
    )
