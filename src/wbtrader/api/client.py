"""Typed facade over the Webull OpenAPI SDK.

This and :mod:`wbtrader.api.adapters` are the only modules that import ``webull``.
Everything here returns domain models and raises
:class:`~wbtrader.core.errors.WebullAPIError` on failure, so no caller ever has to
inspect a ``requests.Response``.

Two SDK behaviours are handled here rather than left to callers:

* ``TradeClient`` and ``DataClient`` install a stdout logger *and* a rotating
  file logger in their constructors unless flags are already set on the
  ``ApiClient``. :func:`_suppress_sdk_logging` sets those flags first, so the
  console stays readable and the SDK's log goes through our handlers.
* Transient network failures and 5xx responses are retried with exponential
  backoff; 4xx responses are not, because retrying a rejected order is wrong.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from decimal import Decimal
from typing import TYPE_CHECKING, TypeVar

from webull.core.client import ApiClient
from webull.core.exception.exceptions import ClientException, ServerException
from webull.data.data_client import DataClient
from webull.trade.trade_client import TradeClient

from wbtrader.api import adapters
from wbtrader.core.config import WebullSettings
from wbtrader.core.enums import Category, Timespan
from wbtrader.core.errors import WebullAPIError
from wbtrader.core.models import (
    AccountBalance,
    AccountInfo,
    Bar,
    Instrument,
    Order,
    Position,
    PreviewResult,
    Quote,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)

T = TypeVar('T')

_RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
_DEFAULT_MAX_ATTEMPTS = 3
_DEFAULT_BACKOFF_SECONDS = 0.5

OrderPayload = dict[str, str]
"""An order as the API expects it: every value is a string, including numbers."""


def _suppress_sdk_logging(api_client: ApiClient) -> None:
    """Stop the SDK clients from attaching their own stdout and file handlers.

    ``TradeClient.__init__`` and ``DataClient.__init__`` call ``set_stream_logger``
    and ``set_file_logger`` unless ``_stream_logger_set`` / ``_file_logger_set``
    are already truthy. Setting them here leaves logging configuration entirely to
    the application.
    """
    api_client._stream_logger_set = True
    api_client._file_logger_set = True


class WebullClient:
    """Typed access to Webull market data, account and trading endpoints.

    The SDK clients are created lazily so that read-only commands and tests can
    construct this object without valid credentials or network access.
    """

    def __init__(
        self,
        settings: WebullSettings,
        *,
        max_attempts: int = _DEFAULT_MAX_ATTEMPTS,
        backoff_seconds: float = _DEFAULT_BACKOFF_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Initialise the client.

        Args:
            settings: Credentials and endpoint configuration.
            max_attempts: Total attempts per call, including the first.
            backoff_seconds: Base delay for exponential backoff between retries.
            sleep: Injection point so tests can retry without real delays.
        """
        settings.require_credentials()
        self._settings = settings
        self._max_attempts = max(1, max_attempts)
        self._backoff_seconds = backoff_seconds
        self._sleep = sleep
        self._api_client: ApiClient | None = None
        self._trade_client: TradeClient | None = None
        self._data_client: DataClient | None = None

    # ----------------------------------------------------------------- #
    # Lazy SDK construction
    # ----------------------------------------------------------------- #

    @property
    def settings(self) -> WebullSettings:
        """The credentials and endpoints this client was built with."""
        return self._settings

    @property
    def api_client(self) -> ApiClient:
        """The underlying SDK ``ApiClient``, created on first use."""
        if self._api_client is None:
            client = ApiClient(
                self._settings.app_key,
                self._settings.app_secret,
                self._settings.region_id,
            )
            if self._settings.api_endpoint:
                client.add_endpoint(self._settings.region_id, self._settings.api_endpoint)
            if self._settings.openapi_token_dir:
                client.set_token_dir(self._settings.openapi_token_dir)
            _suppress_sdk_logging(client)
            self._api_client = client
            logger.debug('Webull ApiClient ready: %s', self._settings.redacted())
        return self._api_client

    @property
    def trade(self) -> TradeClient:
        """The SDK ``TradeClient``, created on first use."""
        if self._trade_client is None:
            self._trade_client = TradeClient(self.api_client)
        return self._trade_client

    @property
    def data(self) -> DataClient:
        """The SDK ``DataClient``, created on first use."""
        if self._data_client is None:
            self._data_client = DataClient(self.api_client)
        return self._data_client

    # ----------------------------------------------------------------- #
    # Retry
    # ----------------------------------------------------------------- #

    def _call(self, context: str, func: Callable[[], object]) -> object:
        """Invoke an SDK method with retries and turn the response into JSON.

        Args:
            context: Short description used in log lines and error messages.
            func: Zero-argument callable performing the SDK call.

        Returns:
            The decoded response body.

        Raises:
            WebullAPIError: If every attempt fails.
        """
        last_error: Exception | None = None

        for attempt in range(1, self._max_attempts + 1):
            try:
                return adapters.unwrap(func(), context=context)
            except WebullAPIError as exc:
                last_error = exc
                if exc.status_code not in _RETRYABLE_STATUS:
                    raise
            except ServerException as exc:
                last_error = WebullAPIError(
                    f'{context}: {exc.error_msg}',
                    status_code=exc.http_status,
                    code=str(exc.error_code),
                )
                if exc.http_status not in _RETRYABLE_STATUS:
                    raise last_error from exc
            except ClientException as exc:
                raise WebullAPIError(f'{context}: {exc}') from exc
            except (OSError, TimeoutError) as exc:
                last_error = WebullAPIError(f'{context}: transport error: {exc}')

            if attempt < self._max_attempts:
                delay = self._backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    '%s failed (attempt %d/%d), retrying in %.1fs: %s',
                    context,
                    attempt,
                    self._max_attempts,
                    delay,
                    last_error,
                )
                self._sleep(delay)

        assert last_error is not None
        if isinstance(last_error, WebullAPIError):
            raise last_error
        raise WebullAPIError(f'{context} failed after {self._max_attempts} attempts')

    # ----------------------------------------------------------------- #
    # Market data
    # ----------------------------------------------------------------- #

    def get_bars(
        self,
        symbol: str,
        *,
        category: Category = Category.US_STOCK,
        timespan: Timespan = Timespan.M5,
        count: int = 200,
        extended_hours: bool = False,
        end_time: str | None = None,
    ) -> list[Bar]:
        """Fetch historical OHLCV bars, oldest first.

        Args:
            symbol: Instrument ticker.
            category: Instrument category.
            timespan: Bar interval.
            count: Maximum number of bars to return.
            extended_hours: Include pre- and post-market sessions.
            end_time: Upper bound as ``YYYY-MM-DDThh:mm:ssZ``. Used by
                :func:`wbtrader.data.history.load_history` to page backwards
                through more history than one request returns.

        Returns:
            Bars sorted oldest-first, de-duplicated by timestamp.
        """
        sessions = ['PRE', 'RTH', 'ATH'] if extended_hours else None
        payload = self._call(
            f'get_bars({symbol}, {timespan.value})',
            lambda: self.data.market_data.get_history_bar(
                symbol,
                category.value,
                timespan.value,
                count=str(count),
                trading_sessions=sessions,
                end_time=end_time,
            ),
        )
        return adapters.parse_bars(payload, symbol=symbol, timespan=timespan)

    def get_bars_batch(
        self,
        symbols: Sequence[str],
        *,
        category: Category = Category.US_STOCK,
        timespan: Timespan = Timespan.M5,
        count: int = 200,
        extended_hours: bool = False,
    ) -> dict[str, list[Bar]]:
        """Fetch bars for several symbols in one request.

        Falls back to sequential :meth:`get_bars` calls if the batch endpoint
        fails, so a feed keeps running when the batch route is unavailable.

        Args:
            symbols: Tickers to fetch.
            category: Instrument category.
            timespan: Bar interval.
            count: Maximum bars per symbol.
            extended_hours: Include pre- and post-market sessions.

        Returns:
            Mapping of symbol to its bars.
        """
        if not symbols:
            return {}

        sessions = ['PRE', 'RTH', 'ATH'] if extended_hours else None
        try:
            payload = self._call(
                f'get_bars_batch({len(symbols)} symbols)',
                lambda: self.data.market_data.get_batch_history_bar(
                    list(symbols),
                    category.value,
                    timespan.value,
                    count=str(count),
                    trading_sessions=sessions,
                ),
            )
        except WebullAPIError as exc:
            logger.warning('Batch bar fetch failed (%s); falling back to per-symbol calls', exc)
            return {
                symbol: self.get_bars(
                    symbol,
                    category=category,
                    timespan=timespan,
                    count=count,
                    extended_hours=extended_hours,
                )
                for symbol in symbols
            }

        result: dict[str, list[Bar]] = {}
        for symbol in symbols:
            bars = adapters.parse_bars(payload, symbol=symbol, timespan=timespan)
            result[symbol] = [bar for bar in bars if bar.symbol == symbol]
        return result

    def get_quote(
        self,
        symbol: str,
        *,
        category: Category = Category.US_STOCK,
        extended_hours: bool = False,
    ) -> Quote:
        """Fetch a current snapshot for one symbol.

        Args:
            symbol: Instrument ticker.
            category: Instrument category.
            extended_hours: Include extended-hours pricing.

        Returns:
            The parsed quote.
        """
        payload = self._call(
            f'get_quote({symbol})',
            lambda: self.data.market_data.get_snapshot(
                symbol,
                category.value,
                extend_hour_required=extended_hours or None,
            ),
        )
        return adapters.parse_quote(payload, symbol=symbol)

    def get_instrument(self, symbol: str, *, category: Category = Category.US_STOCK) -> Instrument:
        """Fetch static reference data for a symbol.

        Args:
            symbol: Instrument ticker.
            category: Instrument category.

        Returns:
            The parsed instrument.
        """
        payload = self._call(
            f'get_instrument({symbol})',
            lambda: self.data.instrument.get_instrument(symbol, category.value),
        )
        return adapters.parse_instrument(payload, symbol=symbol, category=category)

    # ----------------------------------------------------------------- #
    # Account
    # ----------------------------------------------------------------- #

    def get_accounts(self) -> list[AccountInfo]:
        """List the trading accounts reachable with these credentials.

        Returns:
            Every account found.
        """
        payload = self._call('get_account_list', self.trade.account_v2.get_account_list)
        return adapters.parse_accounts(payload)

    def get_balance(self, account_id: str) -> AccountBalance:
        """Fetch cash and buying power for an account.

        Args:
            account_id: Trading account id.

        Returns:
            The parsed balance.
        """
        payload = self._call(
            f'get_account_balance({account_id})',
            lambda: self.trade.account_v2.get_account_balance(account_id),
        )
        return adapters.parse_balance(payload, account_id=account_id)

    def get_positions(self, account_id: str) -> list[Position]:
        """Fetch open positions for an account.

        Args:
            account_id: Trading account id.

        Returns:
            Every non-flat position.
        """
        payload = self._call(
            f'get_account_position({account_id})',
            lambda: self.trade.account_v2.get_account_position(account_id),
        )
        return adapters.parse_positions(payload)

    # ----------------------------------------------------------------- #
    # Orders
    # ----------------------------------------------------------------- #

    def preview_order(self, account_id: str, payload: Mapping[str, str]) -> PreviewResult:
        """Run a pre-trade check without submitting the order.

        Args:
            account_id: Trading account id.
            payload: Serialised order, from :func:`wbtrader.broker.serialise.to_payload`.

        Returns:
            The preview verdict.
        """
        body = self._call(
            f'preview_order({payload.get("symbol", "?")})',
            lambda: self.trade.order_v3.preview_order(account_id, [dict(payload)]),
        )
        return adapters.parse_preview(body)

    def place_order(self, account_id: str, payload: Mapping[str, str]) -> Order:
        """Submit an order.

        Args:
            account_id: Trading account id.
            payload: Serialised order, from :func:`wbtrader.broker.serialise.to_payload`.

        Returns:
            The broker's view of the submitted order.
        """
        body = self._call(
            f'place_order({payload.get("symbol", "?")})',
            lambda: self.trade.order_v3.place_order(account_id, [dict(payload)]),
        )
        order = adapters.parse_order(body)
        if not order.client_order_id:
            # Some regions echo only a broker id; keep our own handle usable.
            order = Order(
                client_order_id=payload.get('client_order_id', ''),
                symbol=order.symbol or payload.get('symbol', ''),
                side=order.side,
                quantity=order.quantity or Decimal(payload.get('quantity', '0')),
                status=order.status,
                order_type=order.order_type,
                filled_quantity=order.filled_quantity,
                average_fill_price=order.average_fill_price,
                limit_price=order.limit_price,
                broker_order_id=order.broker_order_id,
                created_at=order.created_at,
                message=order.message,
                stop_price=order.stop_price,
            )
        return order

    def cancel_order(self, account_id: str, client_order_id: str) -> bool:
        """Cancel a working order.

        Args:
            account_id: Trading account id.
            client_order_id: The id supplied when the order was placed.

        Returns:
            ``True`` if the broker accepted the cancellation request.
        """
        self._call(
            f'cancel_order({client_order_id})',
            lambda: self.trade.order_v3.cancel_order(account_id, client_order_id),
        )
        return True

    def get_order(self, account_id: str, client_order_id: str) -> Order:
        """Fetch the current state of one order.

        Args:
            account_id: Trading account id.
            client_order_id: The id supplied when the order was placed.

        Returns:
            The order's current state.
        """
        payload = self._call(
            f'get_order_detail({client_order_id})',
            lambda: self.trade.order_v3.get_order_detail(account_id, client_order_id),
        )
        return adapters.parse_order(payload)

    def get_open_orders(self, account_id: str, *, page_size: int = 50) -> list[Order]:
        """List working orders for an account.

        Args:
            account_id: Trading account id.
            page_size: Maximum orders to return.

        Returns:
            Every open order on the first page.
        """
        payload = self._call(
            f'get_order_open({account_id})',
            lambda: self.trade.order_v3.get_order_open(account_id, page_size=page_size),
        )
        return adapters.parse_orders(payload)
