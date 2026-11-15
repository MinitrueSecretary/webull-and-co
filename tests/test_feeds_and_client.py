"""Feed de-duplication, bar aggregation, and the client's retry policy."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from conftest import make_bar
from test_adapters import FakeResponse
from wbtrader.api.client import WebullClient
from wbtrader.core.config import DataConfig, WebullSettings
from wbtrader.core.enums import Category, Timespan
from wbtrader.core.errors import WebullAPIError
from wbtrader.core.models import ZERO, Bar
from wbtrader.data.polling import PollingFeed
from wbtrader.data.streaming import _BarAggregator


class FakeClient:
    """Returns scripted bar batches and counts the calls."""

    def __init__(self, batches: Sequence[dict[str, list[Bar]]]) -> None:
        self._batches = list(batches)
        self.calls = 0

    def get_bars_batch(self, symbols: Sequence[str], **_: object) -> dict[str, list[Bar]]:
        index = min(self.calls, len(self._batches) - 1)
        self.calls += 1
        return self._batches[index]


def past_bar(minutes_ago: int, close: float, symbol: str = 'TEST') -> Bar:
    """A closed M1 bar whose interval ended in the past."""
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    return Bar(
        symbol=symbol,
        timestamp=now - timedelta(minutes=minutes_ago),
        open=Decimal(str(close)),
        high=Decimal(str(close)),
        low=Decimal(str(close)),
        close=Decimal(str(close)),
        volume=Decimal('100'),
        timespan=Timespan.M1,
    )


def feed_over(batches: Sequence[dict[str, list[Bar]]]) -> tuple[PollingFeed, FakeClient]:
    """Build a polling feed over a fake client."""
    client = FakeClient(batches)
    config = DataConfig(timespan=Timespan.M1, poll_interval_seconds=1)
    return PollingFeed(client, ['TEST'], config), client  # type: ignore[arg-type]


class TestPollingFeedDeduplication:
    def test_emits_closed_bars_on_the_first_poll(self) -> None:
        feed, _ = feed_over([{'TEST': [past_bar(3, 100), past_bar(2, 101)]}])
        assert len(feed._poll_once()) == 2

    def test_does_not_re_emit_bars_seen_on_a_previous_poll(self) -> None:
        # Successive polls return overlapping windows; without this the engine
        # would act on the same bar repeatedly.
        bars = [past_bar(3, 100), past_bar(2, 101)]
        feed, _ = feed_over([{'TEST': bars}, {'TEST': bars}])

        assert len(feed._poll_once()) == 2
        assert feed._poll_once() == []

    def test_emits_only_the_new_bar_from_an_overlapping_window(self) -> None:
        first = [past_bar(3, 100), past_bar(2, 101)]
        second = [*first, past_bar(1, 102)]
        feed, _ = feed_over([{'TEST': first}, {'TEST': second}])

        feed._poll_once()
        fresh = feed._poll_once()

        assert len(fresh) == 1
        assert fresh[0].close == Decimal('102')

    def test_withholds_a_bar_whose_interval_has_not_ended(self) -> None:
        # The most recent bar the endpoint returns is usually still forming.
        forming = past_bar(0, 103)
        feed, _ = feed_over([{'TEST': [past_bar(2, 100), forming]}])

        fresh = feed._poll_once()

        assert [bar.close for bar in fresh] == [Decimal('100')]

    def test_emits_in_ascending_time_order(self) -> None:
        out_of_order = [past_bar(1, 102), past_bar(3, 100), past_bar(2, 101)]
        feed, _ = feed_over([{'TEST': out_of_order}])

        timestamps = [bar.timestamp for bar in feed._poll_once()]
        assert timestamps == sorted(timestamps)

    def test_warmup_marks_history_as_already_seen(self) -> None:
        # Warm-up primes indicators; it must not also replay as live signals.
        bars = [past_bar(3, 100), past_bar(2, 101)]
        feed, _ = feed_over([{'TEST': bars}, {'TEST': bars}])

        assert len(feed.warmup(10)['TEST']) == 2
        assert feed._poll_once() == []

    def test_stop_is_idempotent(self) -> None:
        feed, _ = feed_over([{'TEST': []}])
        feed.stop()
        feed.stop()
        assert list(feed.stream()) == []


class TestBarAggregator:
    def test_the_first_tick_does_not_publish_a_bar(self) -> None:
        aggregator = _BarAggregator('TEST', Timespan.M1)
        assert (
            aggregator.add(datetime(2024, 1, 1, 9, 30, 5, tzinfo=UTC), Decimal('100'), ZERO) is None
        )

    def test_ticks_in_one_interval_build_a_single_bar(self) -> None:
        aggregator = _BarAggregator('TEST', Timespan.M1)
        base = datetime(2024, 1, 1, 9, 30, tzinfo=UTC)

        aggregator.add(base, Decimal('100'), Decimal('10'))
        aggregator.add(base + timedelta(seconds=20), Decimal('105'), Decimal('5'))
        aggregator.add(base + timedelta(seconds=40), Decimal('98'), Decimal('5'))
        completed = aggregator.add(base + timedelta(minutes=1), Decimal('101'), Decimal('1'))

        assert completed is not None
        assert completed.open == Decimal('100')
        assert completed.high == Decimal('105')
        assert completed.low == Decimal('98')
        assert completed.close == Decimal('98')
        assert completed.volume == Decimal('20')

    def test_the_published_bar_is_stamped_at_the_interval_boundary(self) -> None:
        aggregator = _BarAggregator('TEST', Timespan.M1)
        base = datetime(2024, 1, 1, 9, 30, 37, tzinfo=UTC)

        aggregator.add(base, Decimal('100'), ZERO)
        completed = aggregator.add(base + timedelta(minutes=1), Decimal('101'), ZERO)

        assert completed is not None
        assert completed.timestamp == datetime(2024, 1, 1, 9, 30, tzinfo=UTC)

    def test_a_late_tick_is_discarded_rather_than_rewriting_history(self) -> None:
        # Republishing an already-emitted bar would break the ordering contract.
        aggregator = _BarAggregator('TEST', Timespan.M1)
        base = datetime(2024, 1, 1, 9, 30, tzinfo=UTC)

        aggregator.add(base, Decimal('100'), ZERO)
        aggregator.add(base + timedelta(minutes=2), Decimal('110'), ZERO)
        assert aggregator.add(base, Decimal('99'), ZERO) is None


class FakeSdkCall:
    """A callable that fails a set number of times before succeeding."""

    def __init__(self, failures: int, status: int = 503) -> None:
        self._remaining = failures
        self._status = status
        self.calls = 0

    def __call__(self) -> FakeResponse:
        self.calls += 1
        if self._remaining > 0:
            self._remaining -= 1
            return FakeResponse(self._status, {'msg': 'unavailable'})
        return FakeResponse(200, {'ok': True})


@pytest.fixture
def client() -> WebullClient:
    """A client with credentials but no network, and instant retries."""
    settings = WebullSettings(app_key='key', app_secret='secret', region_id='th')
    return WebullClient(settings, backoff_seconds=0, sleep=lambda _: None)


class TestClientRetry:
    def test_retries_a_transient_server_error(self, client: WebullClient) -> None:
        call = FakeSdkCall(failures=2)
        assert client._call('test', call) == {'ok': True}
        assert call.calls == 3

    def test_gives_up_after_the_attempt_budget(self, client: WebullClient) -> None:
        call = FakeSdkCall(failures=5)
        with pytest.raises(WebullAPIError):
            client._call('test', call)
        assert call.calls == 3

    def test_does_not_retry_a_client_error(self, client: WebullClient) -> None:
        # Re-submitting a rejected order would be actively harmful.
        call = FakeSdkCall(failures=5, status=400)
        with pytest.raises(WebullAPIError):
            client._call('test', call)
        assert call.calls == 1

    def test_requires_credentials_at_construction(self) -> None:
        with pytest.raises(ValueError, match='WEBULL_APP_KEY'):
            WebullClient(WebullSettings(app_key='', app_secret=''))

    def test_batch_bars_fall_back_to_per_symbol_calls(self, client: WebullClient) -> None:
        # A feed must keep running if the batch route is unavailable.
        calls: list[str] = []

        def fake_get_bars(symbol: str, **_: object) -> list[Bar]:
            calls.append(symbol)
            return [make_bar(100, symbol=symbol)]

        def fail_batch(*_: object, **__: object) -> object:
            raise WebullAPIError('batch unsupported', status_code=404)

        client.get_bars = fake_get_bars  # type: ignore[method-assign]
        client._call = fail_batch  # type: ignore[method-assign]

        result = client.get_bars_batch(['AAA', 'BBB'], category=Category.US_STOCK)

        assert calls == ['AAA', 'BBB']
        assert set(result) == {'AAA', 'BBB'}
