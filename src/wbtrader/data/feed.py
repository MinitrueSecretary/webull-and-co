"""The market data feed contract.

A feed yields closed bars, oldest first, one symbol at a time. That is the whole
interface. Keeping it this narrow is what lets the polling and streaming
implementations be swapped by a single config value, and lets the backtester
replay history through the exact same engine loop.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from wbtrader.data.polling import PollingFeed
from wbtrader.data.streaming import StreamingFeed

if TYPE_CHECKING:
    from collections.abc import Sequence

    from wbtrader.api.client import WebullClient
    from wbtrader.core.config import DataConfig
    from wbtrader.core.models import Bar


@runtime_checkable
class MarketDataFeed(Protocol):
    """Source of closed bars for a set of symbols.

    Implementations must:

    * emit only *closed* bars, never a partially-formed current bar;
    * never emit the same ``(symbol, timestamp)`` twice;
    * emit in non-decreasing timestamp order per symbol.

    The engine relies on all three: a repeated bar would double-count a signal,
    and an out-of-order bar would corrupt indicator state.
    """

    @property
    def symbols(self) -> Sequence[str]:
        """Symbols this feed emits bars for."""
        ...

    def warmup(self, count: int) -> dict[str, list[Bar]]:
        """Fetch historical bars to prime indicators before live trading starts.

        Args:
            count: Bars requested per symbol.

        Returns:
            Mapping of symbol to its historical bars, oldest first.
        """
        ...

    def stream(self) -> Iterator[Bar]:
        """Yield closed bars as they become available.

        Blocks between bars. Terminates when :meth:`stop` is called.

        Yields:
            Closed bars in time order.
        """
        ...

    def stop(self) -> None:
        """Signal the feed to shut down and release its connections.

        Must be safe to call from another thread and safe to call twice.
        """
        ...


def build_feed(
    client: WebullClient,
    symbols: Sequence[str],
    config: DataConfig,
) -> MarketDataFeed:
    """Construct the feed named by the configuration.

    Args:
        client: Authenticated API client.
        symbols: Symbols to subscribe to.
        config: Data section of the application config.

    Returns:
        A ready-to-use feed.

    Raises:
        ValueError: If ``config.feed`` names an unknown implementation.
    """
    if config.feed == 'polling':
        return PollingFeed(client, symbols, config)
    if config.feed == 'streaming':
        return StreamingFeed(client, symbols, config)
    raise ValueError(f'Unknown feed {config.feed!r}; expected "polling" or "streaming"')
