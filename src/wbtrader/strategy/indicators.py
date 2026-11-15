"""Streaming technical indicators.

Each indicator is fed one value at a time and updates in O(1), so a live engine
does no rolling recomputation and a backtest over a long history stays linear.
There is no pandas or numpy dependency: for single-series streaming maths the
overhead outweighs the benefit.

:class:`ATR` is fed a whole candle (``high, low, close``) rather than one value;
everything else takes a single number.

Every indicator exposes the same three members, which is what lets strategies
swap one for another without restructuring:

* ``update(value)`` — feed a new observation, return the current value or ``None``
* ``value`` — the latest value, or ``None`` while still warming up
* ``is_ready`` — whether enough observations have been seen
"""

from __future__ import annotations

import math
from bisect import bisect_left, insort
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


class ATR:
    """Wilder's average true range.

    True range is ``max(high - low, |high - prev_close|, |low - prev_close|)``;
    the first bar has no previous close, so it uses ``high - low``. The first
    ``period`` true ranges are averaged to seed the value, then Wilder's smoothing
    (``alpha = 1 / period``) takes over, matching what charting packages plot.

    Unlike the single-value indicators, :meth:`update` takes a whole candle.
    """

    __slots__ = ('_count', '_period', '_previous_close', '_seed_sum', '_value')

    def __init__(self, period: int = 14) -> None:
        """Initialise the indicator.

        Args:
            period: Smoothing period.

        Raises:
            ValueError: If ``period`` is not positive.
        """
        if period < 1:
            raise ValueError(f'ATR period must be >= 1, got {period}')
        self._period = period
        self._count = 0
        self._seed_sum = 0.0
        self._previous_close: float | None = None
        self._value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Feed one candle.

        Args:
            high: Bar high.
            low: Bar low.
            close: Bar close.

        Returns:
            The current ATR, or ``None`` while warming up.
        """
        previous = self._previous_close
        true_range = high - low
        if previous is not None:
            true_range = max(true_range, abs(high - previous), abs(low - previous))
        self._previous_close = close
        self._count += 1

        if self._count < self._period:
            self._seed_sum += true_range
        elif self._count == self._period:
            self._seed_sum += true_range
            self._value = self._seed_sum / self._period
        else:
            assert self._value is not None
            self._value += (true_range - self._value) / self._period
        return self._value

    @property
    def value(self) -> float | None:
        """The current ATR, or ``None`` while warming up."""
        return self._value

    @property
    def is_ready(self) -> bool:
        """Whether enough candles have been seen."""
        return self._value is not None

    @property
    def period(self) -> int:
        """The configured smoothing period."""
        return self._period


class _Extreme:
    """Sliding-window maximum or minimum using a monotonic deque (amortised O(1))."""

    __slots__ = ('_index', '_keep_larger', '_period', '_queue', '_seen')

    def __init__(self, period: int, *, keep_larger: bool) -> None:
        if period < 1:
            raise ValueError(f'Window period must be >= 1, got {period}')
        self._period = period
        self._keep_larger = keep_larger
        self._queue: deque[tuple[int, float]] = deque()
        self._index = 0
        self._seen = 0

    def update(self, value: float) -> float | None:
        """Feed a new observation and return the window extreme once full."""
        queue = self._queue
        if self._keep_larger:
            while queue and queue[-1][1] <= value:
                queue.pop()
        else:
            while queue and queue[-1][1] >= value:
                queue.pop()
        queue.append((self._index, value))
        self._index += 1
        self._seen = min(self._seen + 1, self._period)
        while queue[0][0] <= self._index - 1 - self._period:
            queue.popleft()
        return self.value

    @property
    def value(self) -> float | None:
        """The extreme of the latest window, or ``None`` while it is not full."""
        if self._seen < self._period:
            return None
        return self._queue[0][1]

    @property
    def is_ready(self) -> bool:
        """Whether the window is full."""
        return self._seen == self._period

    @property
    def period(self) -> int:
        """The configured window length."""
        return self._period


class Highest(_Extreme):
    """Highest value over the last ``period`` observations.

    For a breakout test against the *prior* ``period`` bars, read :attr:`value`
    before feeding today's observation; after :meth:`update` the window includes it.
    """

    __slots__ = ()

    def __init__(self, period: int) -> None:
        """Initialise the indicator.

        Args:
            period: Window length.

        Raises:
            ValueError: If ``period`` is not positive.
        """
        super().__init__(period, keep_larger=True)


class Lowest(_Extreme):
    """Lowest value over the last ``period`` observations.

    The same read-before-update rule as :class:`Highest` applies for "prior
    ``period`` bars" tests.
    """

    __slots__ = ()

    def __init__(self, period: int) -> None:
        """Initialise the indicator.

        Args:
            period: Window length.

        Raises:
            ValueError: If ``period`` is not positive.
        """
        super().__init__(period, keep_larger=False)


class Lag:
    """The observation made ``periods`` updates ago (``0`` is the latest).

    Building block for skip-period momentum such as ``close[t-21] / close[t-252]``.
    """

    __slots__ = ('_periods', '_window')

    def __init__(self, periods: int) -> None:
        """Initialise the indicator.

        Args:
            periods: How many updates back to look.

        Raises:
            ValueError: If ``periods`` is negative.
        """
        if periods < 0:
            raise ValueError(f'Lag periods must be >= 0, got {periods}')
        self._periods = periods
        self._window: deque[float] = deque(maxlen=periods + 1)

    def update(self, value: float) -> float | None:
        """Feed a new observation.

        Args:
            value: The new observation.

        Returns:
            The observation ``periods`` updates ago, or ``None`` while warming up.
        """
        self._window.append(value)
        return self.value

    @property
    def value(self) -> float | None:
        """The lagged observation, or ``None`` until ``periods + 1`` updates."""
        if len(self._window) <= self._periods:
            return None
        return self._window[0]

    @property
    def is_ready(self) -> bool:
        """Whether the lagged observation is available."""
        return len(self._window) > self._periods

    @property
    def periods(self) -> int:
        """The configured lag."""
        return self._periods


class ROC:
    """Rate of change: ``value / value[periods ago] - 1``, as a fraction."""

    __slots__ = ('_lag', '_value')

    def __init__(self, periods: int) -> None:
        """Initialise the indicator.

        Args:
            periods: Look-back in updates.

        Raises:
            ValueError: If ``periods`` is not positive.
        """
        if periods < 1:
            raise ValueError(f'ROC periods must be >= 1, got {periods}')
        self._lag = Lag(periods)
        self._value: float | None = None

    def update(self, value: float) -> float | None:
        """Feed a new observation.

        Args:
            value: The new observation.

        Returns:
            The fractional change, or ``None`` while warming up or when the
            reference observation is zero.
        """
        reference = self._lag.update(value)
        self._value = None if reference is None or reference == 0 else value / reference - 1.0
        return self._value

    @property
    def value(self) -> float | None:
        """The latest rate of change, or ``None`` while warming up."""
        return self._value

    @property
    def is_ready(self) -> bool:
        """Whether a value is available."""
        return self._value is not None

    @property
    def periods(self) -> int:
        """The configured look-back."""
        return self._lag.periods


class RollingStdev:
    """Sample standard deviation (``n - 1``) over a fixed window.

    Keeps running sums for O(1) updates and recomputes them from the window every
    ``period`` updates so floating-point drift cannot accumulate.
    """

    __slots__ = ('_period', '_since_refresh', '_sum', '_sum_sq', '_window')

    def __init__(self, period: int) -> None:
        """Initialise the indicator.

        Args:
            period: Window length; at least 2 for a sample deviation.

        Raises:
            ValueError: If ``period`` is less than 2.
        """
        if period < 2:
            raise ValueError(f'RollingStdev period must be >= 2, got {period}')
        self._period = period
        self._window: deque[float] = deque(maxlen=period)
        self._sum = 0.0
        self._sum_sq = 0.0
        self._since_refresh = 0

    def update(self, value: float) -> float | None:
        """Feed a new observation.

        Args:
            value: The new observation.

        Returns:
            The current standard deviation, or ``None`` while warming up.
        """
        if len(self._window) == self._period:
            oldest = self._window[0]
            self._sum -= oldest
            self._sum_sq -= oldest * oldest
        self._window.append(value)
        self._sum += value
        self._sum_sq += value * value

        self._since_refresh += 1
        if self._since_refresh >= self._period:
            self._sum = sum(self._window)
            self._sum_sq = sum(x * x for x in self._window)
            self._since_refresh = 0
        return self.value

    @property
    def value(self) -> float | None:
        """The current standard deviation, or ``None`` while warming up."""
        n = len(self._window)
        if n < self._period:
            return None
        variance = (self._sum_sq - self._sum * self._sum / n) / (n - 1)
        return math.sqrt(max(variance, 0.0))

    @property
    def is_ready(self) -> bool:
        """Whether the window is full."""
        return len(self._window) == self._period

    @property
    def period(self) -> int:
        """The configured window length."""
        return self._period


class HistoricalVolatility:
    """Annualised volatility: stdev of daily log returns times ``sqrt(periods_per_year)``.

    Fed closing prices; it needs ``period + 1`` of them to fill a window of
    ``period`` returns.
    """

    __slots__ = ('_previous', '_scale', '_stdev')

    def __init__(self, period: int = 63, periods_per_year: float = 252.0) -> None:
        """Initialise the indicator.

        Args:
            period: Number of returns in the window.
            periods_per_year: Annualisation factor.

        Raises:
            ValueError: If ``period`` is less than 2 or the factor is not positive.
        """
        if periods_per_year <= 0:
            raise ValueError(f'periods_per_year must be positive, got {periods_per_year}')
        self._stdev = RollingStdev(period)
        self._scale = math.sqrt(periods_per_year)
        self._previous: float | None = None

    def update(self, close: float) -> float | None:
        """Feed a closing price.

        Args:
            close: The new close. Non-positive prices are skipped, since a log
                return is undefined.

        Returns:
            The annualised volatility, or ``None`` while warming up.
        """
        if close <= 0:
            return self.value
        if self._previous is not None:
            self._stdev.update(math.log(close / self._previous))
        self._previous = close
        return self.value

    @property
    def value(self) -> float | None:
        """The annualised volatility, or ``None`` while warming up."""
        raw = self._stdev.value
        return None if raw is None else raw * self._scale

    @property
    def is_ready(self) -> bool:
        """Whether the window is full."""
        return self._stdev.is_ready


class RollingMedian:
    """Median over a fixed window, kept in a sorted list (O(period) per update).

    Intended for liquidity screens such as 50-day median dollar volume, where the
    window is short and the median's resistance to one huge day is the point.
    """

    __slots__ = ('_period', '_sorted', '_window')

    def __init__(self, period: int) -> None:
        """Initialise the indicator.

        Args:
            period: Window length.

        Raises:
            ValueError: If ``period`` is not positive.
        """
        if period < 1:
            raise ValueError(f'RollingMedian period must be >= 1, got {period}')
        self._period = period
        self._window: deque[float] = deque()
        self._sorted: list[float] = []

    def update(self, value: float) -> float | None:
        """Feed a new observation.

        Args:
            value: The new observation.

        Returns:
            The current median, or ``None`` while warming up.
        """
        if len(self._window) == self._period:
            oldest = self._window.popleft()
            del self._sorted[bisect_left(self._sorted, oldest)]
        self._window.append(value)
        insort(self._sorted, value)
        return self.value

    @property
    def value(self) -> float | None:
        """The current median, or ``None`` while warming up."""
        if len(self._window) < self._period:
            return None
        mid = self._period // 2
        if self._period % 2:
            return self._sorted[mid]
        return (self._sorted[mid - 1] + self._sorted[mid]) / 2.0

    @property
    def is_ready(self) -> bool:
        """Whether the window is full."""
        return len(self._window) == self._period

    @property
    def period(self) -> int:
        """The configured window length."""
        return self._period
