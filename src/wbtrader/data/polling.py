"""REST polling feed.

Repeatedly calls the historical-bars endpoint and emits bars that are both new
and closed. This is the default feed: it needs no streaming entitlement, it is
trivial to reason about, and a failed poll is recoverable by simply polling
again.

Two rules keep it correct:

* A bar is withheld until ``timestamp + timespan`` has passed, because the most
  recent bar the endpoint returns is usually still forming. Acting on a partial
  bar would produce signals that vanish when the bar completes.
* The last emitted timestamp per symbol is remembered, so the overlapping
  windows returned by successive polls never re-emit a bar.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator, Sequence
from datetime import timedelta
from itertools import groupby

from wbtrader.api.client import WebullClient
from wbtrader.core.config import DataConfig
from wbtrader.core.errors import WebullAPIError
from wbtrader.core.models import Bar, utc_now

logger = logging.getLogger(__name__)

_MAX_CONSECUTIVE_FAILURES = 10


class PollingFeed:
    """Emits closed bars by polling the historical-bars endpoint on an interval."""

    def __init__(
        self,
        client: WebullClient,
        symbols: Sequence[str],
        config: DataConfig,
    ) -> None:
        """Initialise the feed.

        Args:
            client: Authenticated API client.
            symbols: Symbols to poll.
            config: Data configuration supplying interval, timespan and category.
        """
        self._client = client
        self._symbols = [symbol.strip().upper() for symbol in symbols]
        self._config = config
        self._stop_event = threading.Event()
        self._last_emitted: dict[str, float] = {}

    @property
    def symbols(self) -> Sequence[str]:
        """Symbols this feed emits bars for."""
        return tuple(self._symbols)

    def warmup(self, count: int) -> dict[str, list[Bar]]:
        """Fetch historical bars and mark them as already seen.

        Warm-up bars prime indicators but must not generate signals, so their
        timestamps are recorded in the de-duplication state before returning.

        Args:
            count: Bars requested per symbol.

        Returns:
            Mapping of symbol to historical bars, oldest first.
        """
        history = self._client.get_bars_batch(
            self._symbols,
            category=self._config.category,
            timespan=self._config.timespan,
            count=count,
            extended_hours=self._config.extended_hours,
        )
        for symbol, bars in history.items():
            if bars:
                self._last_emitted[symbol] = bars[-1].timestamp.timestamp()
        logger.info(
            'Warm-up loaded %d bars across %d symbols',
            sum(len(bars) for bars in history.values()),
            len(history),
        )
        return history

    def stream(self) -> Iterator[Bar]:
        """Poll for new bars until :meth:`stop` is called.

        Yields:
            Closed bars in time order, de-duplicated across polls.
        """
        for batch in self.stream_batches():
            yield from batch

    def stream_batches(self) -> Iterator[list[Bar]]:
        """Poll for new bars, yielding one batch per timestamp per poll round.

        One round fetches every symbol, so a timestamp's batch is complete as
        soon as the round returns; nothing waits for a later bar.

        Yields:
            Closed bars sharing a timestamp, in time order.

        Raises:
            WebullAPIError: If polling fails repeatedly, which indicates a
                configuration or entitlement problem rather than a blip.
        """
        failures = 0
        interval = self._config.poll_interval_seconds

        while not self._stop_event.is_set():
            try:
                for _, group in groupby(self._poll_once(), key=lambda bar: bar.timestamp):
                    yield list(group)
                failures = 0
            except WebullAPIError as exc:
                failures += 1
                logger.warning('Poll failed (%d/%d): %s', failures, _MAX_CONSECUTIVE_FAILURES, exc)
                if failures >= _MAX_CONSECUTIVE_FAILURES:
                    raise

            # `wait` returns immediately once stopped, so shutdown is not delayed
            # by a full polling interval.
            self._stop_event.wait(interval)

    def _poll_once(self) -> list[Bar]:
        """Fetch one round of bars and return those that are new and closed."""
        # Enough bars to cover any gap since the last poll, with headroom.
        count = max(2, int(self._config.poll_interval_seconds // self._config.timespan.seconds) + 5)
        history = self._client.get_bars_batch(
            self._symbols,
            category=self._config.category,
            timespan=self._config.timespan,
            count=count,
            extended_hours=self._config.extended_hours,
        )

        fresh: list[Bar] = []
        for symbol, bars in history.items():
            for bar in bars:
                if self._is_new_and_closed(symbol, bar):
                    self._last_emitted[symbol] = bar.timestamp.timestamp()
                    fresh.append(bar)

        fresh.sort(key=lambda bar: bar.timestamp)
        return fresh

    def _is_new_and_closed(self, symbol: str, bar: Bar) -> bool:
        """Whether a bar has not been emitted before and its interval has ended."""
        seen = self._last_emitted.get(symbol)
        if seen is not None and bar.timestamp.timestamp() <= seen:
            return False
        close_time = bar.timestamp + timedelta(seconds=self._config.timespan.seconds)
        return close_time <= utc_now()

    def stop(self) -> None:
        """Stop the polling loop. Safe to call from any thread, and idempotent."""
        self._stop_event.set()
