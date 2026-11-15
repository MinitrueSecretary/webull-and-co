"""The order execution contract.

Both the live and paper brokers implement this Protocol, so the engine has no
branch for execution mode. That is what makes a paper run a genuine rehearsal:
the same code path produces the same sequence of calls either way.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from wbtrader.broker.paper_broker import PaperBroker
from wbtrader.broker.webull_broker import WebullBroker

if TYPE_CHECKING:
    from collections.abc import Sequence

    from wbtrader.api.client import WebullClient
    from wbtrader.core.config import AppConfig
    from wbtrader.core.models import (
        AccountBalance,
        Bar,
        Fill,
        Order,
        OrderRequest,
        Position,
        PreviewResult,
    )

logger = logging.getLogger(__name__)


@runtime_checkable
class Broker(Protocol):
    """Submits orders and reports their state.

    Fills are pulled rather than pushed: :meth:`poll_fills` returns executions
    observed since the previous call. A pull model keeps the engine
    single-threaded and makes fill handling deterministic in backtests.
    """

    @property
    def is_live(self) -> bool:
        """Whether this broker sends real orders to a real market."""
        ...

    def preview(self, request: OrderRequest) -> PreviewResult:
        """Run a pre-trade check without submitting.

        Args:
            request: The order to check.

        Returns:
            The verdict, including cost estimates when available.
        """
        ...

    def submit(self, request: OrderRequest) -> Order:
        """Send an order to the market.

        Args:
            request: The order to submit.

        Returns:
            The broker's initial view of the order.

        Raises:
            OrderRejectedError: If the broker refuses the order.
        """
        ...

    def cancel(self, client_order_id: str) -> bool:
        """Cancel a working order.

        Args:
            client_order_id: Handle returned by :meth:`submit`.

        Returns:
            ``True`` if the cancellation was accepted.
        """
        ...

    def open_orders(self) -> Sequence[Order]:
        """Return orders that may still receive fills."""
        ...

    def poll_fills(self) -> Sequence[Fill]:
        """Return executions observed since the last call.

        Each fill is returned exactly once, so the caller can apply them to a
        portfolio without tracking what it has already seen.
        """
        ...

    def positions(self) -> Sequence[Position]:
        """Return current holdings."""
        ...

    def balance(self) -> AccountBalance:
        """Return cash and buying power."""
        ...

    def on_bar(self, bar: Bar) -> None:
        """Notify the broker that a new bar closed.

        The paper broker uses this to mark positions and to fill resting orders.
        The live broker ignores it. Called by the engine for every bar.

        Args:
            bar: The bar that just closed.
        """
        ...


def build_broker(
    config: AppConfig,
    *,
    client: WebullClient | None = None,
    account_id: str = '',
    allow_live: bool = False,
) -> Broker:
    """Construct the broker the configuration asks for.

    Live execution requires three things to line up: ``execution.mode: live``,
    ``allow_live=True`` from the CLI, and a real client. Any of them missing
    yields the paper broker. The redundancy is deliberate — accidentally trading
    real money is the failure mode worth engineering against.

    Args:
        config: Application configuration.
        client: Authenticated API client, required for live mode.
        account_id: Trading account id, required for live mode.
        allow_live: Whether the caller explicitly opted into live trading.

    Returns:
        A ready-to-use broker.

    Raises:
        ValueError: If live mode is requested but the client or account is missing.
    """
    if not config.execution.is_live:
        return PaperBroker(config.paper)

    if not allow_live:
        logger.warning(
            'Config requests live mode but --live was not passed; using the paper broker.'
        )
        return PaperBroker(config.paper)

    if client is None or not account_id:
        raise ValueError('Live mode requires an authenticated client and an account id')

    logger.warning('LIVE TRADING ENABLED on account %s - real orders will be sent', account_id)
    return WebullBroker(client, account_id, config.execution)
