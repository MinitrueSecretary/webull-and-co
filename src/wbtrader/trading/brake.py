"""Drawdown brake.

Tracks the equity high-water mark and steps risk down as drawdown deepens::

    NORMAL --(dd >= reduce_at)--> REDUCED --(dd >= halt_entries_at)--> NO_ENTRIES
       ^------(dd < restore_below)---'                                      |
       '-----------(dd < restore_below)-------------------------------------'

REDUCED lowers risk per trade and the position cap; NO_ENTRIES blocks new
positions. Returning to NORMAL needs drawdown below ``restore_below``, which is
lower than the trigger, so the brake does not flap around one threshold.

A halt on entries cannot lift itself through trading, since trading is what it
blocks. ``cooldown_bars`` steps NO_ENTRIES down to REDUCED after that many
updates, so a flat account is not locked out indefinitely.
"""

from __future__ import annotations

import logging
from decimal import Decimal

from wbtrader.core.config import DrawdownBrakeConfig
from wbtrader.core.enums import BrakeState

logger = logging.getLogger(__name__)

_PERCENT = Decimal('100')
_ZERO = Decimal('0')


class DrawdownBrake:
    """Equity-curve state machine."""

    def __init__(self, config: DrawdownBrakeConfig) -> None:
        """Initialise the brake.

        Args:
            config: Thresholds and the reduced settings.
        """
        self._config = config
        self._state = BrakeState.NORMAL
        self._peak = _ZERO
        self._drawdown_pct = _ZERO
        self._bars_in_halt = 0
        self._halt_armed = True

    @property
    def state(self) -> BrakeState:
        """Current brake state."""
        return self._state

    @property
    def drawdown_pct(self) -> Decimal:
        """Latest drawdown from the high-water mark, in percent."""
        return self._drawdown_pct

    @property
    def blocks_entries(self) -> bool:
        """Whether new positions are currently forbidden."""
        return self._state is BrakeState.NO_ENTRIES

    @property
    def reduced_risk_pct(self) -> Decimal | None:
        """Risk per trade to use instead of the normal figure, or ``None`` when normal."""
        return None if self._state is BrakeState.NORMAL else self._config.reduced_risk_pct

    @property
    def max_positions_override(self) -> int | None:
        """Position cap imposed by the brake, or ``None`` when normal."""
        return None if self._state is BrakeState.NORMAL else self._config.reduced_max_positions

    def update(self, equity: Decimal) -> BrakeState:
        """Feed the latest equity and return the resulting state.

        Args:
            equity: Account equity after marking.

        Returns:
            The brake state.
        """
        self._peak = max(self._peak, equity)
        if self._peak <= _ZERO:
            return self._state
        self._drawdown_pct = (self._peak - equity) / self._peak * _PERCENT
        dd = self._drawdown_pct
        config = self._config
        previous = self._state

        if self._state is BrakeState.NO_ENTRIES:
            self._bars_in_halt += 1
            if dd < config.restore_below:
                self._state = BrakeState.NORMAL
            elif config.cooldown_bars is not None and self._bars_in_halt >= config.cooldown_bars:
                # Step down, and do not re-halt until drawdown has first improved
                # below the halt level, or the brake would flap straight back.
                self._state = BrakeState.REDUCED
                self._halt_armed = False
        else:
            if dd < config.halt_entries_at:
                self._halt_armed = True
            if dd >= config.halt_entries_at and self._halt_armed:
                self._state = BrakeState.NO_ENTRIES
                self._bars_in_halt = 0
            elif dd >= config.reduce_at:
                self._state = BrakeState.REDUCED
            elif self._state is BrakeState.REDUCED and dd < config.restore_below:
                self._state = BrakeState.NORMAL

        if self._state is not previous:
            logger.warning(
                'Drawdown brake %s -> %s at %.2f%% drawdown',
                previous.value,
                self._state.value,
                dd,
            )
        return self._state
