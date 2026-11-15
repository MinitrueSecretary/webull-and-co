"""Indicator maths."""

from __future__ import annotations

import pytest

from wbtrader.strategy.indicators import (
    ATR,
    EMA,
    ROC,
    RSI,
    SMA,
    CrossoverDetector,
    Highest,
    HistoricalVolatility,
    Lag,
    Lowest,
    RollingMedian,
    RollingStdev,
)


class TestSMA:
    def test_returns_none_until_window_is_full(self) -> None:
        sma = SMA(3)
        assert sma.update(1.0) is None
        assert sma.update(2.0) is None
        assert not sma.is_ready
        assert sma.update(3.0) == pytest.approx(2.0)
        assert sma.is_ready

    def test_rolls_the_window(self) -> None:
        sma = SMA(3)
        for value in (1.0, 2.0, 3.0):
            sma.update(value)
        # Oldest value (1.0) drops out.
        assert sma.update(4.0) == pytest.approx(3.0)
        assert sma.update(5.0) == pytest.approx(4.0)

    def test_running_sum_matches_a_naive_recompute(self) -> None:
        # Guards the O(1) running-sum optimisation against drift.
        values = [float(i % 17) * 1.37 for i in range(500)]
        sma = SMA(20)
        for i, value in enumerate(values):
            result = sma.update(value)
            if i >= 19:
                expected = sum(values[i - 19 : i + 1]) / 20
                assert result == pytest.approx(expected)

    def test_seed_primes_the_window(self) -> None:
        sma = SMA(3)
        sma.seed([1.0, 2.0, 3.0])
        assert sma.is_ready
        assert sma.value == pytest.approx(2.0)

    def test_rejects_non_positive_period(self) -> None:
        with pytest.raises(ValueError, match='period must be >= 1'):
            SMA(0)


class TestEMA:
    def test_seeds_from_a_simple_average(self) -> None:
        ema = EMA(3)
        assert ema.update(1.0) is None
        assert ema.update(2.0) is None
        assert ema.update(3.0) == pytest.approx(2.0)

    def test_applies_the_smoothing_factor(self) -> None:
        ema = EMA(3)
        for value in (1.0, 2.0, 3.0):
            ema.update(value)
        # alpha = 2 / (3 + 1) = 0.5; 2.0 + 0.5 * (5.0 - 2.0) = 3.5
        assert ema.update(5.0) == pytest.approx(3.5)

    def test_tracks_a_constant_series_exactly(self) -> None:
        ema = EMA(5)
        for _ in range(50):
            ema.update(42.0)
        assert ema.value == pytest.approx(42.0)


class TestRSI:
    def test_returns_none_until_warm(self) -> None:
        rsi = RSI(3)
        assert rsi.update(10.0) is None
        assert rsi.update(11.0) is None
        assert rsi.update(12.0) is None
        assert rsi.update(13.0) is not None

    def test_is_one_hundred_when_every_move_is_up(self) -> None:
        rsi = RSI(3)
        for value in (1.0, 2.0, 3.0, 4.0, 5.0):
            rsi.update(value)
        assert rsi.value == pytest.approx(100.0)

    def test_is_zero_when_every_move_is_down(self) -> None:
        rsi = RSI(3)
        for value in (5.0, 4.0, 3.0, 2.0, 1.0):
            rsi.update(value)
        assert rsi.value == pytest.approx(0.0)

    def test_stays_within_bounds_on_a_mixed_series(self) -> None:
        rsi = RSI(14)
        prices = [100.0 + (i % 7) - 3 for i in range(60)]
        for price in prices:
            result = rsi.update(price)
            if result is not None:
                assert 0.0 <= result <= 100.0

    def test_rejects_period_below_two(self) -> None:
        with pytest.raises(ValueError, match='period must be >= 2'):
            RSI(1)


class TestCrossoverDetector:
    def test_first_observation_never_reports_a_cross(self) -> None:
        # Otherwise every strategy fires a spurious signal on its first bar.
        detector = CrossoverDetector()
        assert detector.update(10.0, 5.0) == 0

    def test_detects_a_cross_up(self) -> None:
        detector = CrossoverDetector()
        detector.update(5.0, 10.0)
        assert detector.update(11.0, 10.0) == 1

    def test_detects_a_cross_down(self) -> None:
        detector = CrossoverDetector()
        detector.update(11.0, 10.0)
        assert detector.update(9.0, 10.0) == -1

    def test_reports_nothing_while_the_relationship_holds(self) -> None:
        detector = CrossoverDetector()
        detector.update(11.0, 10.0)
        assert detector.update(12.0, 10.0) == 0
        assert detector.update(20.0, 10.0) == 0

    def test_reports_each_cross_exactly_once(self) -> None:
        detector = CrossoverDetector()
        sequence = [(5.0, 10.0), (11.0, 10.0), (12.0, 10.0), (9.0, 10.0), (8.0, 10.0)]
        results = [detector.update(fast, slow) for fast, slow in sequence]
        assert results == [0, 1, 0, -1, 0]


class TestATR:
    def test_matches_a_hand_computed_wilder_atr(self) -> None:
        # (high, low, close). True ranges: 2, max(3,|4-11|=... computed below.
        candles = [(10, 8, 9), (11, 9, 10), (12, 9, 11), (13, 10, 12)]
        atr = ATR(3)
        results = [atr.update(h, lo, c) for h, lo, c in candles]
        # TR: 2, max(2,|11-9|,|9-9|)=2, max(3,|12-10|,|9-10|)=3, max(3,|13-11|,|10-11|)=3
        assert results[:2] == [None, None]
        assert results[2] == pytest.approx((2 + 2 + 3) / 3)
        assert results[3] == pytest.approx(((2 + 2 + 3) / 3 * 2 + 3) / 3)

    def test_gap_widens_true_range(self) -> None:
        atr = ATR(1)
        atr.update(10, 9, 9.5)
        # Gaps up: low 12 is far above the previous close of 9.5.
        assert atr.update(13, 12, 12.5) == pytest.approx(3.5)

    def test_rejects_bad_period(self) -> None:
        with pytest.raises(ValueError):
            ATR(0)


class TestHighestLowest:
    def test_tracks_window_extremes(self) -> None:
        high, low = Highest(3), Lowest(3)
        values = [5.0, 1.0, 4.0, 2.0, 3.0, 0.5]
        got = [(high.update(v), low.update(v)) for v in values]
        assert got[1] == (None, None)
        assert got[2] == (5.0, 1.0)
        assert got[3] == (4.0, 1.0)
        assert got[4] == (4.0, 2.0)
        assert got[5] == (3.0, 0.5)

    def test_matches_naive_max_min(self) -> None:
        values = [float((i * 7919) % 101) for i in range(300)]
        high, low = Highest(20), Lowest(20)
        for i, value in enumerate(values):
            h, lo = high.update(value), low.update(value)
            if i >= 19:
                window = values[i - 19 : i + 1]
                assert h == max(window)
                assert lo == min(window)

    def test_read_before_update_gives_the_prior_window(self) -> None:
        high = Highest(2)
        high.update(1.0)
        high.update(3.0)
        assert high.value == 3.0  # prior window; today's 5.0 not yet included
        assert high.update(5.0) == 5.0


class TestLagAndROC:
    def test_lag_returns_value_n_updates_ago(self) -> None:
        lag = Lag(2)
        assert [lag.update(v) for v in (1.0, 2.0, 3.0, 4.0)] == [None, None, 1.0, 2.0]

    def test_lag_zero_is_the_latest(self) -> None:
        assert Lag(0).update(7.0) == 7.0

    def test_roc(self) -> None:
        roc = ROC(2)
        assert roc.update(100.0) is None
        assert roc.update(110.0) is None
        assert roc.update(121.0) == pytest.approx(0.21)

    def test_roc_with_zero_reference_is_none(self) -> None:
        roc = ROC(1)
        roc.update(0.0)
        assert roc.update(5.0) is None


class TestRollingStdev:
    def test_matches_statistics_module(self) -> None:
        import statistics

        values = [float((i * 31) % 17) * 0.7 + 100 for i in range(400)]
        sd = RollingStdev(20)
        for i, value in enumerate(values):
            result = sd.update(value)
            if i >= 19:
                assert result == pytest.approx(statistics.stdev(values[i - 19 : i + 1]), abs=1e-6)

    def test_constant_series_is_zero(self) -> None:
        sd = RollingStdev(5)
        for _ in range(10):
            sd.update(3.3)
        assert sd.value == pytest.approx(0.0, abs=1e-6)

    def test_rejects_short_period(self) -> None:
        with pytest.raises(ValueError):
            RollingStdev(1)


class TestHistoricalVolatility:
    def test_needs_period_plus_one_prices(self) -> None:
        vol = HistoricalVolatility(3)
        assert [vol.update(p) for p in (100.0, 101.0, 102.0)] == [None, None, None]
        assert vol.is_ready is False
        assert vol.update(101.0) is not None
        assert vol.is_ready is True

    def test_matches_manual_calculation(self) -> None:
        import math
        import statistics
        from itertools import pairwise

        prices = [100.0, 102.0, 101.0, 105.0, 104.0]
        vol = HistoricalVolatility(4)
        for price in prices:
            vol.update(price)
        returns = [math.log(b / a) for a, b in pairwise(prices)]
        assert vol.value == pytest.approx(statistics.stdev(returns) * math.sqrt(252))


class TestRollingMedian:
    def test_odd_and_even_windows(self) -> None:
        odd, even = RollingMedian(3), RollingMedian(4)
        for v in (5.0, 1.0, 3.0):
            odd.update(v)
        assert odd.value == 3.0
        for v in (5.0, 1.0, 3.0, 10.0):
            even.update(v)
        assert even.value == pytest.approx(4.0)

    def test_resists_a_single_outlier_and_rolls(self) -> None:
        med = RollingMedian(3)
        for v in (1.0, 2.0, 1000.0):
            med.update(v)
        assert med.value == 2.0
        assert med.update(3.0) == 3.0  # window is now 2, 1000, 3
