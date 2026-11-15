"""Volatility-based position sizing.

Fixed-fractional risk: every trade risks the same share of equity, so a volatile
name gets fewer shares than a calm one. With ``R`` the distance from entry to the
intended stop::

    budget = equity * risk_per_trade
    shares = floor(budget / R)

The result is then capped by the single-position limit and by available cash
(long-only, no leverage), and dropped if it is too small to be worth the costs.
Whole shares only: rounding up would exceed the risk budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal

from wbtrader.core.config import SizingConfig

_PERCENT = Decimal('100')
_ZERO = Decimal('0')


@dataclass(frozen=True, slots=True)
class SizeResult:
    """Outcome of sizing one entry.

    Attributes:
        quantity: Whole shares to buy; zero when the entry should be skipped.
        reason: Why the entry was skipped, empty when sized normally.
    """

    quantity: Decimal
    reason: str = ''


def size_position(
    config: SizingConfig,
    *,
    equity: Decimal,
    cash: Decimal,
    price: Decimal,
    risk_per_share: Decimal,
    risk_per_trade_pct: Decimal | None = None,
) -> SizeResult:
    """Size an entry from its per-share risk.

    Args:
        config: Sizing limits.
        equity: Account equity.
        cash: Cash available to spend.
        price: Expected entry price.
        risk_per_share: Distance from entry to the intended stop.
        risk_per_trade_pct: Override for the risk fraction, in percent. The
            drawdown brake supplies a reduced value here.

    Returns:
        The share count, or a zero quantity with the reason it was skipped.
    """
    if price <= _ZERO or risk_per_share <= _ZERO or equity <= _ZERO:
        return SizeResult(_ZERO, 'non-positive price, risk or equity')

    risk_pct = risk_per_trade_pct if risk_per_trade_pct is not None else config.risk_per_trade_pct
    budget = equity * risk_pct / _PERCENT
    shares = (budget / risk_per_share).to_integral_value(rounding=ROUND_DOWN)

    position_cap = equity * config.max_position_pct / _PERCENT
    shares = min(shares, (position_cap / price).to_integral_value(rounding=ROUND_DOWN))
    shares = min(shares, (max(cash, _ZERO) / price).to_integral_value(rounding=ROUND_DOWN))

    if shares < 1:
        return SizeResult(_ZERO, f'less than one share fits (price {price}, risk {risk_per_share})')
    if shares * price < config.min_position_value:
        return SizeResult(
            _ZERO,
            f'position value {shares * price:.2f} is under the {config.min_position_value} minimum',
        )
    return SizeResult(shares)
