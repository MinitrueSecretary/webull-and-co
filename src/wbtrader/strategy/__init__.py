"""Trading strategies and the machinery for plugging new ones in.

Adding a strategy takes three steps and touches no existing code:

1. Write a class deriving from :class:`~wbtrader.strategy.base.Strategy` in a new
   module in this package.
2. Decorate it with ``@register('my_strategy')``.
3. Add a block under ``strategies:`` in ``config/strategies.yaml``.

See :mod:`wbtrader.strategy.sma_crossover` for a worked example.
"""

from wbtrader.strategy.base import Strategy, StrategyContext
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
from wbtrader.strategy.registry import available, get_strategy, register

__all__ = [
    'ATR',
    'EMA',
    'ROC',
    'RSI',
    'SMA',
    'CrossoverDetector',
    'Highest',
    'HistoricalVolatility',
    'Lag',
    'Lowest',
    'RollingMedian',
    'RollingStdev',
    'Strategy',
    'StrategyContext',
    'available',
    'get_strategy',
    'register',
]
