"""MQTT streaming feed.

Subscribes to live quotes through the SDK's ``DataStreamingClient`` and
aggregates them into bars locally. Lower latency than polling, at the cost of
needing a streaming entitlement and a reconnect story.

The aggregation contract is the same as the polling feed's: a bar is published
only once its interval has elapsed, which here is detected by the arrival of a
tick belonging to a later interval. That means the final bar of a session stays
unpublished until the next tick arrives — correct, if occasionally late, and far
safer than emitting a bar that might still change.

The SDK's streaming client blocks, so it runs on a daemon thread and hands bars
to the consumer through a queue.
"""

from __future__ import annotations

import logging
import queue
import threading
import uuid
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal

from webull.data.common.subscribe_type import SubscribeType
from webull.data.data_streaming_client import DataStreamingClient

from wbtrader.api import adapters
from wbtrader.api.client import WebullClient
from wbtrader.core.config import DataConfig
from wbtrader.core.enums import Timespan
from wbtrader.core.errors import FeedError
from wbtrader.core.models import ZERO, Bar

logger = logging.getLogger(__name__)

_QUEUE_MAXSIZE = 4096
_STARTUP_TIMEOUT_SECONDS = 30.0
_PRICE_KEYS = ('price', 'lastPrice', 'last_price', 'close', 'tradePrice', 'deal')
_VOLUME_KEYS = ('volume', 'vol', 'tradeVolume', 'size', 'quantity')
_TIME_KEYS = ('tradeTime', 'trade_time', 'timestamp', 'timeStamp', 'time')


class _BarAggregator:
    """Builds bars for one symbol from a stream of trades.

    Ticks are bucketed by flooring their timestamp to the bar interval. When a
    tick lands in a later bucket than the one being built, the open bucket is
    complete and is returned for publication.
    """

    def __init__(self, symbol: str, timespan: Timespan) -> None:
        """Initialise the aggregator.

        Args:
            symbol: Symbol being aggregated.
            timespan: Interval each bar covers.
        """
        self._symbol = symbol
        self._timespan = timespan
        self._bucket: int | None = None
        self._open = ZERO
        self._high = ZERO
        self._low = ZERO
        self._close = ZERO
        self._volume = ZERO

    def add(self, timestamp: datetime, price: Decimal, volume: Decimal) -> Bar | None:
        """Fold a trade into the current bar.

        Args:
            timestamp: Trade time.
            price: Trade price.
            volume: Trade size; may be zero for quote-only updates.

        Returns:
            The previous bar if this trade closed it, otherwise ``None``.
        """
        bucket = int(timestamp.timestamp()) // self._timespan.seconds
        completed: Bar | None = None

        if self._bucket is None:
            self._start(bucket, price, volume)
            return None

        if bucket > self._bucket:
            completed = self._finish()
            self._start(bucket, price, volume)
            return completed

        if bucket < self._bucket:
            # A late tick for an already-published bar: discard rather than
            # rewrite history, which would break the feed's ordering contract.
            return None

        self._high = max(self._high, price)
        self._low = min(self._low, price)
        self._close = price
        self._volume += volume
        return None

    def _start(self, bucket: int, price: Decimal, volume: Decimal) -> None:
        """Begin a new bar bucket."""
        self._bucket = bucket
        self._open = price
        self._high = price
        self._low = price
        self._close = price
        self._volume = volume

    def _finish(self) -> Bar:
        """Seal the open bucket into an immutable bar."""
        assert self._bucket is not None
        return Bar(
            symbol=self._symbol,
            timestamp=datetime.fromtimestamp(self._bucket * self._timespan.seconds, tz=UTC),
            open=self._open,
            high=self._high,
            low=self._low,
            close=self._close,
            volume=self._volume,
            timespan=self._timespan,
        )


class StreamingFeed:
    """Emits closed bars aggregated from a live MQTT quote stream."""

    def __init__(
        self,
        client: WebullClient,
        symbols: Sequence[str],
        config: DataConfig,
    ) -> None:
        """Initialise the feed.

        Args:
            client: Authenticated API client, used for warm-up over REST.
            symbols: Symbols to subscribe to.
            config: Data configuration supplying timespan and category.
        """
        self._client = client
        self._symbols = [symbol.strip().upper() for symbol in symbols]
        self._config = config
        self._queue: queue.Queue[Bar | None] = queue.Queue(maxsize=_QUEUE_MAXSIZE)
        self._aggregators = {
            symbol: _BarAggregator(symbol, config.timespan) for symbol in self._symbols
        }
        self._stop_event = threading.Event()
        self._connected = threading.Event()
        self._thread: threading.Thread | None = None
        self._streaming_client: DataStreamingClient | None = None
        self._error: BaseException | None = None

    @property
    def symbols(self) -> Sequence[str]:
        """Symbols this feed emits bars for."""
        return tuple(self._symbols)

    def warmup(self, count: int) -> dict[str, list[Bar]]:
        """Fetch historical bars over REST to prime indicators.

        Streaming carries no history of its own, so warm-up always uses the
        historical endpoint.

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
        # Seed each aggregator's bucket so a tick arriving inside an
        # already-completed historical bar does not republish it.
        for symbol, bars in history.items():
            aggregator = self._aggregators.get(symbol)
            if aggregator is not None and bars:
                last = bars[-1]
                aggregator.add(last.timestamp, last.close, ZERO)
        return history

    def stream(self) -> Iterator[Bar]:
        """Connect, subscribe, and yield closed bars until stopped.

        Yields:
            Closed bars in time order per symbol.

        Raises:
            FeedError: If the connection cannot be established, or the
                background thread dies with an error.
        """
        self._start_thread()
        if not self._connected.wait(_STARTUP_TIMEOUT_SECONDS):
            self.stop()
            raise FeedError(
                f'Streaming feed did not connect within {_STARTUP_TIMEOUT_SECONDS:.0f}s. '
                'Check your market data entitlement and WEBULL_QUOTES_ENDPOINT.'
            )

        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=1.0)
            except queue.Empty:
                if self._error is not None:
                    raise FeedError(f'Streaming feed failed: {self._error}') from self._error
                continue
            if item is None:
                break
            yield item

        if self._error is not None:
            raise FeedError(f'Streaming feed failed: {self._error}') from self._error

    def _start_thread(self) -> None:
        """Create the streaming client and run its blocking loop on a daemon thread."""
        settings = self._client.settings
        client = DataStreamingClient(
            settings.app_key,
            settings.app_secret,
            settings.region_id,
            uuid.uuid4().hex,
            http_host=settings.api_endpoint or None,
            mqtt_host=settings.quotes_endpoint or None,
        )
        client.on_connect_success = self._on_connect
        client.on_quotes_message = self._on_message
        self._streaming_client = client

        thread = threading.Thread(target=self._run, name='wbtrader-stream', daemon=True)
        self._thread = thread
        thread.start()

    def _run(self) -> None:
        """Body of the streaming thread; records any failure for the consumer."""
        try:
            assert self._streaming_client is not None
            self._streaming_client.connect_and_loop_forever()
        except BaseException as exc:
            self._error = exc
            logger.exception('Streaming thread terminated')
        finally:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                logger.debug('Bar queue full at stream exit')

    def _on_connect(
        self, client: DataStreamingClient, _api_client: object, session_id: str
    ) -> None:
        """Subscribe once the MQTT connection is up."""
        logger.info(
            'Streaming connected (session %s); subscribing to %s', session_id, self._symbols
        )
        client.subscribe(
            self._symbols,
            self._config.category.value,
            [SubscribeType.QUOTE.name, SubscribeType.SNAPSHOT.name, SubscribeType.TICK.name],
        )
        self._connected.set()

    def _on_message(self, _client: DataStreamingClient, topic: str, payload: object) -> None:
        """Fold an incoming quote into its symbol's bar aggregator."""
        try:
            self._handle_payload(payload)
        except Exception:
            logger.exception('Failed to handle streaming message on topic %s', topic)

    def _handle_payload(self, payload: object) -> None:
        """Extract price and volume from a message and update the aggregator."""
        for record in adapters.as_sequence(payload) or [payload]:
            data = adapters.as_mapping(record)
            if data is None:
                continue
            self._apply_tick(data)

    def _apply_tick(self, data: Mapping[str, object]) -> None:
        """Apply one decoded tick, publishing a bar if it closed one."""
        symbol = adapters.to_str(adapters.pick(data, 'symbol', 'ticker')).upper()
        aggregator = self._aggregators.get(symbol)
        if aggregator is None:
            return

        price = adapters.to_decimal(adapters.pick(data, *_PRICE_KEYS))
        if price is None or price <= ZERO:
            return

        timestamp = adapters.to_datetime(adapters.pick(data, *_TIME_KEYS)) or datetime.now(UTC)
        volume = adapters.to_decimal(adapters.pick(data, *_VOLUME_KEYS), ZERO) or ZERO

        completed = aggregator.add(timestamp, price, volume)
        if completed is None:
            return
        try:
            self._queue.put_nowait(completed)
        except queue.Full:
            # Dropping the oldest bar is better than blocking the MQTT callback
            # thread, which would stall the whole subscription.
            logger.warning('Bar queue full; dropping bar for %s', symbol)

    def stop(self) -> None:
        """Disconnect and stop the feed. Safe to call from any thread, and idempotent."""
        self._stop_event.set()
        client = self._streaming_client
        if client is not None:
            disconnect = getattr(client, 'disconnect', None)
            if callable(disconnect):
                try:
                    disconnect()
                except Exception:
                    logger.debug('Error while disconnecting streaming client', exc_info=True)
        # Never block on shutdown: if the queue is full the consumer is already
        # awake and will see `_stop_event` on its next iteration.
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            logger.debug('Bar queue full during shutdown; consumer will exit via stop event')
