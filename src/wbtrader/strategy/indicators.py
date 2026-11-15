"""Streaming technical indicators.

Each indicator is fed one value at a time and updates in O(1), so a live engine
does no rolling recomputation and a backtest over a long history stays linear.
There is no pandas or numpy dependency: for single-series streaming maths the
overhead outweighs the benefit.

Every indicator exposes the same three members, which is what lets strategies
swap one for another without restructuring:

* ``update(value)`` — feed a new observation, return the current value or ``None``
* ``value`` — the latest value, or ``None`` while still warming up
* ``is_ready`` — whether enough observations have been seen
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable


class SMA:
    """Simple moving average over a fixed-length window.

    Maintains a running sum, so each update is O(1) regardless of period.
    """

    __slots__ = ('_period', '_sum', '_window')

    def __init__(self, period: int) -> None:
        """Initialise the indicator.

        Args:
            period: Number of observations in the window.

        Raises:
            ValueError: If ``period`` is not positive.
        """
        if period < 1:
            raise ValueError(f'SMA period must be >= 1, got {period}')
        self._period = period
        self._window: deque[float] = deque(maxlen=period)
        self._sum = 0.0

    def update(self, value: float) -> float | None:
        """Feed a new observation.

        Args:
            value: The new observation.

        Returns:
            The current average, or ``None`` while warming up.
        """
        if len(self._window) == self._period:
            self._sum -= self._window[0]
        self._window.append(value)
        self._sum += value
        return self.value

    @property
    def value(self) -> float | None:
        """The current average, or ``None`` while warming up."""
        if len(self._window) < self._period:
            return None
        return self._sum / self._period

    @property
    def is_ready(self) -> bool:
        """Whether the window is full."""
        return len(self._window) == self._period

    @property
    def period(self) -> int:
        """The configured window length."""
        return self._period

    def seed(self, values: Iterable[float]) -> None:
        """Feed a sequence of historical observations.

        Args:
            values: Observations, oldest first.
        """
        for value in values:
            self.update(value)


class EMA:
    """Exponential moving average, seeded from a simple average of the first window."""

    __slots__ = ('_alpha', '_count', '_period', '_seed_sum', '_value')

    def __init__(self, period: int) -> None:
        """Initialise the indicator.

        Args:
            period: Smoothing period; the multiplier is ``2 / (period + 1)``.

        Raises:
            ValueError: If ``period`` is not positive.
        """
        if period < 1:
            raise ValueError(f'EMA period must be >= 1, got {period}')
        self._period = period
        self._alpha = 2.0 / (period + 1.0)
        self._value: float | None = None
        self._count = 0
        self._seed_sum = 0.0

    def update(self, value: float) -> float | None:
        """Feed a new observation.

        Args:
            value: The new observation.

        Returns:
            The current average, or ``None`` while warming up.
        """
        self._count += 1
        if self._count < self._period:
            self._seed_sum += value
            return None
        if self._count == self._period:
            self._seed_sum += value
            self._value = self._seed_sum / self._period
            return self._value
        assert self._value is not None
        self._value += self._alpha * (value - self._value)
        return self._value

    @property
    def value(self) -> float | None:
        """The current average, or ``None`` while warming up."""
        return self._value

    @property
    def is_ready(self) -> bool:
        """Whether enough observations have been seen."""
        return self._value is not None

    @property
    def period(self) -> int:
        """The configured smoothing period."""
        return self._period

    def seed(self, values: Iterable[float]) -> None:
        """Feed a sequence of historical observations.

        Args:
            values: Observations, oldest first.
        """
        for value in values:
            self.update(value)


class RSI:
    """Wilder's relative strength index.

    Uses Wilder's smoothing (an EMA with ``alpha = 1 / period``), which is what
    charting packages plot; a plain moving average of gains and losses gives
    visibly different values.
    """

    __slots__ = (
        '_avg_gain',
        '_avg_loss',
        '_count',
        '_period',
        '_previous',
        '_seed_gain',
        '_seed_loss',
    )

    def __init__(self, period: int = 14) -> None:
        """Initialise the indicator.

        Args:
            period: Lookback period.

        Raises:
            ValueError: If ``period`` is less than two.
        """
        if period < 2:
            raise ValueError(f'RSI period must be >= 2, got {period}')
        self._period = period
        self._previous: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._seed_gain = 0.0
        self._seed_loss = 0.0
        self._count = 0

    def update(self, value: float) -> float | None:
        """Feed a new observation.

        Args:
            value: The new observation.

        Returns:
            The current RSI in ``[0, 100]``, or ``None`` while warming up.
        """
        if self._previous is None:
            self._previous = value
            return None

        change = value - self._previous
        self._previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1

        if self._count < self._period:
            self._seed_gain += gain
            self._seed_loss += loss
            return None
        if self._count == self._period:
            self._avg_gain = (self._seed_gain + gain) / self._period
            self._avg_loss = (self._seed_loss + loss) / self._period
        else:
            assert self._avg_gain is not None and self._avg_loss is not None
            self._avg_gain = (self._avg_gain * (self._period - 1) + gain) / self._period
            self._avg_loss = (self._avg_loss * (self._period - 1) + loss) / self._period

        return self.value

    @property
    def value(self) -> float | None:
        """The current RSI, or ``None`` while warming up."""
        if self._avg_gain is None or self._avg_loss is None:
            return None
        if self._avg_loss == 0.0:
            # No downside in the window: RSI is defined as 100.
            return 100.0
        rs = self._avg_gain / self._avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    @property
    def is_ready(self) -> bool:
        """Whether enough observations have been seen."""
        return self._avg_gain is not None

    @property
    def period(self) -> int:
        """The configured lookback period."""
        return self._period

    def seed(self, values: Iterable[float]) -> None:
        """Feed a sequence of historical observations.

        Args:
            values: Observations, oldest first.
        """
        for value in values:
            self.update(value)


class CrossoverDetector:
    """Detects when one series crosses another.

    A crossover is only meaningful once *both* previous and current comparisons
    are known, so the first paired observation never reports a cross. Without
    that rule a strategy fires a spurious signal on its very first bar.
    """

    __slots__ = ('_previous_above',)

    def __init__(self) -> None:
        """Initialise with no prior observation."""
        self._previous_above: bool | None = None

    def update(self, fast: float, slow: float) -> int:
        """Feed the current values of both series.

        Args:
            fast: Value of the leading series.
            slow: Value of the lagging series.

        Returns:
            ``1`` if ``fast`` crossed above ``slow``, ``-1`` if it crossed below,
            ``0`` otherwise.
        """
        above = fast > slow
        previous = self._previous_above
        self._previous_above = above

        if previous is None or previous == above:
            return 0
        return 1 if above else -1

    @property
    def is_above(self) -> bool | None:
        """Whether the fast series was last above the slow one."""
        return self._previous_above
