"""The market data feed contract.

A feed yields closed bars, oldest first, one symbol at a time. That is the whole
interface. Keeping it this narrow is what lets the polling and streaming
implementations be swapped by a single config value, and lets the backtester
replay history through the exact same engine loop.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import groupby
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


@runtime_checkable
class BatchingFeed(Protocol):
    """A feed that can say exactly when a timestamp is complete.

    Cross-sectional strategies need every symbol's bar for a date before they can
    rank. A feed that knows its whole cross-section (a replay, or one polling round
    covering all symbols) yields it as one batch.
    """

    def stream_batches(self) -> Iterator[list[Bar]]:
        """Yield one list of bars per timestamp, in time order.

        Yields:
            Bars sharing a timestamp, one per symbol that has a bar then.
        """
        ...


def group_by_timestamp(bars: Iterable[Bar]) -> Iterator[list[Bar]]:
    """Group a time-ordered bar stream into one list per timestamp.

    A batch is flushed when a later timestamp appears or the stream ends. On a
    live stream that means the last timestamp is only released when the next one
    starts, so a feed that can do better should implement :class:`BatchingFeed`.

    Args:
        bars: Bars in non-decreasing timestamp order.

    Yields:
        Bars sharing a timestamp.
    """
    for _, group in groupby(bars, key=lambda bar: bar.timestamp):
        yield list(group)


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
