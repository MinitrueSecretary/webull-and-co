"""Pre-trade risk checks and the kill switch.

Every order passes through :meth:`RiskManager.check` before it reaches a broker.
The checks are deliberately mechanical and cheap — they are a backstop against a
strategy bug, a bad parameter, or a runaway loop, not a portfolio optimiser.

The kill switch is the last line: once daily losses breach the configured limit,
:attr:`RiskManager.is_halted` latches ``True`` and every subsequent order is
rejected. It does not reset itself; restarting the process is the deliberate act
required to resume.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

from wbtrader.core.config import RiskConfig
from wbtrader.core.enums import Side
from wbtrader.core.models import OrderRequest, utc_now
from wbtrader.trading.brake import DrawdownBrake
from wbtrader.trading.portfolio import Portfolio

logger = logging.getLogger(__name__)

_PERCENT = Decimal('100')


@dataclass(frozen=True, slots=True)
class EntryContext:
    """What the portfolio-level checks need to know about a new position.

    Attributes:
        occupied: Symbols already held or with an entry still working.
        open_risk: Current open risk to stops across the portfolio, in currency.
        new_risk: Risk the proposed entry adds; zero when the strategy gave none.
    """

    occupied: frozenset[str]
    open_risk: Decimal
    new_risk: Decimal


@dataclass(frozen=True, slots=True)
class _ExposureProjection:
    """What an order would do to exposure, valued at one consistent price.

    Computing before and after together is what lets the limits distinguish an
    order that *increases* risk from one that reduces it. Without that
    distinction, a position sitting over its cap could never be closed.
    """

    symbol: str
    order_notional: Decimal
    symbol_before: Decimal
    symbol_after: Decimal
    gross_before: Decimal
    gross_after: Decimal

    @property
    def increases_symbol(self) -> bool:
        """Whether the order grows exposure to this symbol."""
        return self.symbol_after > self.symbol_before

    @property
    def increases_gross(self) -> bool:
        """Whether the order grows total portfolio exposure."""
        return self.gross_after > self.gross_before


@dataclass(frozen=True, slots=True)
class RiskDecision:
    """Outcome of a pre-trade check.

    Attributes:
        approved: Whether the order may proceed.
        reason: Explanation when rejected; empty when approved.
        limit_name: Which limit fired, for metrics and log filtering.
    """

    approved: bool
    reason: str = ''
    limit_name: str = ''

    @classmethod
    def allow(cls) -> RiskDecision:
        """Return an approving decision."""
        return cls(approved=True)

    @classmethod
    def block(cls, limit_name: str, reason: str) -> RiskDecision:
        """Return a rejecting decision.

        Args:
            limit_name: Identifier of the limit that fired.
            reason: Human-readable explanation.

        Returns:
            The rejecting decision.
        """
        return cls(approved=False, reason=reason, limit_name=limit_name)


class RiskManager:
    """Applies configured limits to every order before submission."""

    def __init__(
        self,
        config: RiskConfig,
        portfolio: Portfolio,
        *,
        brake: DrawdownBrake | None = None,
        sector_of: Callable[[str], str | None] | None = None,
    ) -> None:
        """Initialise the manager.

        Args:
            config: Limits to enforce. ``None`` values disable a check.
            portfolio: Live portfolio the checks are evaluated against.
            brake: Drawdown brake whose state gates new entries.
            sector_of: Maps a symbol to its sector, or ``None`` when unknown.
        """
        self._config = config
        self._portfolio = portfolio
        self._brake = brake
        self._sector_of = sector_of
        self._halted = False
        self._halt_reason = ''
        self._orders_today = 0
        self._open_orders = 0
        self._session_date: date = utc_now().date()
        self._day_start_equity = portfolio.equity

    # ----------------------------------------------------------------- #
    # State
    # ----------------------------------------------------------------- #

    @property
    def is_halted(self) -> bool:
        """Whether the kill switch has tripped."""
        return self._halted

    @property
    def halt_reason(self) -> str:
        """Why the kill switch tripped; empty while running normally."""
        return self._halt_reason

    @property
    def daily_pnl(self) -> Decimal:
        """Equity change since the start of the current session day."""
        return self._portfolio.equity - self._day_start_equity

    def halt(self, reason: str) -> None:
        """Trip the kill switch.

        Args:
            reason: Why trading is being stopped.
        """
        if self._halted:
            return
        self._halted = True
        self._halt_reason = reason
        logger.error('KILL SWITCH TRIPPED: %s', reason)

    def roll_day_if_needed(self, now: datetime | None = None) -> None:
        """Reset per-day counters when the session date changes.

        Called by the engine on every bar so a long-running process gets a fresh
        daily loss budget and order count each day. The halt flag is *not*
        cleared: a tripped kill switch stays tripped until the process restarts.

        Args:
            now: The clock to use. The engine passes the bar's timestamp, so a
                backtest rolls on simulated days; the wall clock would make a
                whole replay count as one day.
        """
        today = (now or utc_now()).date()
        if today == self._session_date:
            return
        logger.debug(
            'New session day %s; resetting daily counters (previous P&L %s over %d orders)',
            today,
            self.daily_pnl,
            self._orders_today,
        )
        self._session_date = today
        self._orders_today = 0
        self._day_start_equity = self._portfolio.equity

    def record_submission(self) -> None:
        """Count an order that was actually submitted."""
        self._orders_today += 1

    # ----------------------------------------------------------------- #
    # Checks
    # ----------------------------------------------------------------- #

    def check(
        self,
        request: OrderRequest,
        reference_price: Decimal,
        entry: EntryContext | None = None,
    ) -> RiskDecision:
        """Evaluate every configured limit against a proposed order.

        Checks run cheapest-first and short-circuit on the first breach, so a
        rejection names the single most fundamental reason rather than a list.

        Args:
            request: The order under consideration.
            reference_price: Price used to value the order, normally the last close.
            entry: Set when the order opens a new position; enables the
                portfolio-level checks (brake, position cap, sector cap, heat).

        Returns:
            The decision, carrying a reason when rejected.
        """
        if self._halted:
            return RiskDecision.block('kill_switch', f'Trading halted: {self._halt_reason}')

        checks = (
            self._check_allowed_symbol,
            self._check_daily_order_count,
            self._check_open_orders,
        )
        for check in checks:
            decision = check(request)
            if not decision.approved:
                return decision

        if entry is not None:
            decision = self._check_entry(request, entry)
            if not decision.approved:
                return decision

        exposure = self._project_exposure(request, reference_price)
        for valued_check in (
            self._check_order_notional,
            self._check_position_notional,
            self._check_gross_exposure,
        ):
            decision = valued_check(exposure)
            if not decision.approved:
                return decision

        return self._check_daily_loss()

    def _check_entry(self, request: OrderRequest, entry: EntryContext) -> RiskDecision:
        """Apply the portfolio-level limits to an order that opens a position."""
        brake = self._brake
        if brake is not None and brake.blocks_entries:
            return RiskDecision.block(
                'drawdown_brake',
                f'New entries halted: drawdown {brake.drawdown_pct:.1f}% from peak equity',
            )

        if request.symbol in entry.occupied:
            return RiskDecision.block(
                'pending_entry', f'An entry for {request.symbol} is already working'
            )

        cap = self.effective_max_positions
        if cap is not None and len(entry.occupied) >= cap:
            return RiskDecision.block(
                'max_positions', f'Already at the position limit ({len(entry.occupied)}/{cap})'
            )

        sector_limit = self._config.max_per_sector
        if sector_limit is not None:
            lookup = self._sector_of
            sector = lookup(request.symbol) if lookup else None
            if lookup is None or sector is None:
                return RiskDecision.block('max_per_sector', f'{request.symbol} has no known sector')
            held = sum(1 for symbol in entry.occupied if lookup(symbol) == sector)
            if held >= sector_limit:
                return RiskDecision.block(
                    'max_per_sector', f'Sector {sector} already has {held}/{sector_limit} positions'
                )

        heat_limit = self._config.max_heat_pct
        if heat_limit is not None:
            budget = self._portfolio.equity * heat_limit / _PERCENT
            if entry.open_risk + entry.new_risk > budget:
                return RiskDecision.block(
                    'max_heat',
                    f'Open risk would reach {entry.open_risk + entry.new_risk:.2f}, '
                    f'over the {heat_limit}% heat limit ({budget:.2f})',
                )
        return RiskDecision.allow()

    @property
    def effective_max_positions(self) -> int | None:
        """Position cap in force: the configured one, tightened by the brake."""
        configured = self._config.max_positions
        override = self._brake.max_positions_override if self._brake else None
        if configured is None:
            return override
        return configured if override is None else min(configured, override)

    def _project_exposure(
        self, request: OrderRequest, reference_price: Decimal
    ) -> _ExposureProjection:
        """Value an order and work out the exposure it would leave behind.

        Both current and projected exposure are valued at ``reference_price``, so
        the comparison is not distorted by a stale mark on the existing position.

        Args:
            request: The order under consideration.
            reference_price: Price used to value the order and the position.

        Returns:
            The projection the exposure checks operate on.
        """
        position = self._portfolio.position(request.symbol)
        delta = request.quantity if request.side is Side.BUY else -request.quantity
        projected_quantity = position.quantity + delta

        symbol_before = abs(position.quantity) * reference_price
        symbol_after = abs(projected_quantity) * reference_price

        gross_before = self._portfolio.gross_exposure
        # Re-value this symbol's contribution at the reference price so the
        # before/after comparison uses one consistent basis.
        gross_after = gross_before - position.exposure + symbol_after

        return _ExposureProjection(
            symbol=request.symbol,
            order_notional=request.quantity * reference_price,
            symbol_before=symbol_before,
            symbol_after=symbol_after,
            gross_before=gross_before - position.exposure + symbol_before,
            gross_after=gross_after,
        )

    def _check_allowed_symbol(self, request: OrderRequest) -> RiskDecision:
        """Reject symbols outside the allow-list, when one is configured."""
        allowed = self._config.allowed_symbols
        if allowed and request.symbol.upper() not in allowed:
            return RiskDecision.block(
                'allowed_symbols',
                f'{request.symbol} is not in the configured allow-list',
            )
        return RiskDecision.allow()

    def _check_daily_order_count(self, _request: OrderRequest) -> RiskDecision:
        """Reject once the day's order budget is exhausted."""
        limit = self._config.max_orders_per_day
        if limit is not None and self._orders_today >= limit:
            return RiskDecision.block(
                'max_orders_per_day',
                f'Daily order limit reached ({self._orders_today}/{limit})',
            )
        return RiskDecision.allow()

    def _check_open_orders(self, _request: OrderRequest) -> RiskDecision:
        """Reject when too many orders are already working.

        Guards against a strategy that re-fires every bar while an earlier order
        is still unfilled, which would otherwise pile up duplicate exposure.
        """
        limit = self._config.max_open_orders
        if limit is None:
            return RiskDecision.allow()
        if self._open_orders >= limit:
            return RiskDecision.block(
                'max_open_orders',
                f'Too many working orders ({self._open_orders}/{limit})',
            )
        return RiskDecision.allow()

    def _check_order_notional(self, exposure: _ExposureProjection) -> RiskDecision:
        """Reject an order whose own value exceeds the per-order cap."""
        limit = self._config.max_order_notional
        if limit is not None and exposure.order_notional > limit:
            return RiskDecision.block(
                'max_order_notional',
                f'Order value {exposure.order_notional:.2f} exceeds max_order_notional {limit}',
            )
        return RiskDecision.allow()

    def _check_position_notional(self, exposure: _ExposureProjection) -> RiskDecision:
        """Reject an order that would push one symbol past its exposure cap.

        Only orders that *increase* exposure are checked. Reducing or closing a
        position must always be permitted, or a position that has drifted over
        its limit could never be unwound.
        """
        limit = self._config.max_position_notional
        if limit is None or not exposure.increases_symbol:
            return RiskDecision.allow()
        if exposure.symbol_after > limit:
            return RiskDecision.block(
                'max_position_notional',
                f'{exposure.symbol} exposure would reach {exposure.symbol_after:.2f}, '
                f'over max_position_notional {limit}',
            )
        return RiskDecision.allow()

    def _check_gross_exposure(self, exposure: _ExposureProjection) -> RiskDecision:
        """Reject an order that would push total exposure past the portfolio cap.

        As with the per-symbol cap, only exposure-increasing orders are checked.
        """
        limit = self._config.max_gross_exposure
        if limit is None or not exposure.increases_gross:
            return RiskDecision.allow()
        if exposure.gross_after > limit:
            return RiskDecision.block(
                'max_gross_exposure',
                f'Gross exposure would reach {exposure.gross_after:.2f}, '
                f'over max_gross_exposure {limit}',
            )
        return RiskDecision.allow()

    def _check_daily_loss(self) -> RiskDecision:
        """Trip the kill switch if the day's losses breach the limit."""
        limit = self._config.max_daily_loss
        if limit is None:
            return RiskDecision.allow()
        loss = -self.daily_pnl
        if loss >= limit:
            self.halt(f'Daily loss {loss:.2f} reached max_daily_loss {limit}')
            return RiskDecision.block('max_daily_loss', self._halt_reason)
        return RiskDecision.allow()

    def check_daily_loss(self) -> bool:
        """Evaluate the daily loss limit outside of order submission.

        The engine calls this on every bar so the kill switch can trip on an
        adverse mark even when the strategy is not trading.

        Returns:
            ``True`` if trading may continue.
        """
        return self._check_daily_loss().approved

    # ----------------------------------------------------------------- #
    # Open-order tracking
    # ----------------------------------------------------------------- #

    def set_open_order_count(self, count: int) -> None:
        """Tell the manager how many orders are currently working.

        The engine supplies this from the broker rather than the manager polling
        it, so a risk check never performs I/O.

        Args:
            count: Number of working orders.
        """
        self._open_orders = count
