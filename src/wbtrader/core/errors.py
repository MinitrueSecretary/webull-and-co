"""Exception hierarchy for the trading program.

Every failure that crosses a layer boundary is one of these, so callers can
distinguish a transient network problem from a rejected order or a risk veto
without inspecting strings.
"""

from __future__ import annotations


class WbTraderError(Exception):
    """Base class for every error raised by this package."""


class ConfigError(WbTraderError):
    """Configuration is missing or invalid."""


class WebullAPIError(WbTraderError):
    """The Webull API returned a non-success response.

    Attributes:
        status_code: HTTP status, or ``None`` when the call failed before a response.
        code: Vendor error code from the response body, when present.
        body: Truncated response body, for logging.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str = '',
        body: str = '',
    ) -> None:
        """Initialise the error.

        Args:
            message: Human-readable description.
            status_code: HTTP status code of the failing response.
            code: Vendor-specific error code.
            body: Response body text, truncated by the caller.
        """
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.body = body

    def __str__(self) -> str:
        """Render the message with status and vendor code when available."""
        parts = [super().__str__()]
        if self.status_code is not None:
            parts.append(f'status={self.status_code}')
        if self.code:
            parts.append(f'code={self.code}')
        if self.body:
            parts.append(f'body={self.body}')
        return ' '.join(parts)


class ParseError(WbTraderError):
    """A response body did not have the expected shape.

    Raised only by :mod:`wbtrader.api.adapters`. Because Webull's response schemas
    are not fully published, this error carries the raw payload so the field
    mapping can be corrected quickly against real output.
    """


class OrderRejectedError(WbTraderError):
    """The broker refused an order, either at preview or at submission."""


class RiskLimitError(WbTraderError):
    """A pre-trade risk check vetoed an order.

    Attributes:
        limit_name: Which limit was breached.
    """

    def __init__(self, message: str, *, limit_name: str = '') -> None:
        """Initialise the error.

        Args:
            message: Human-readable description of the breach.
            limit_name: Identifier of the limit that fired.
        """
        super().__init__(message)
        self.limit_name = limit_name


class KillSwitchError(WbTraderError):
    """The kill switch tripped; trading is halted for this session."""


class FeedError(WbTraderError):
    """A market data feed failed to start or lost its connection irrecoverably."""


class StrategyNotFoundError(WbTraderError):
    """A strategy name was requested that is not in the registry."""


class DataQualityError(WbTraderError):
    """Stored or downloaded market data failed a sanity check.

    Raised to halt a run rather than let it trade on data that is stale or wrong.
    """
