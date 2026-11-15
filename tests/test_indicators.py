"""Indicator maths."""

from __future__ import annotations

import pytest

from wbtrader.strategy.indicators import EMA, RSI, SMA, CrossoverDetector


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
