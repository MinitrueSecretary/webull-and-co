"""Market data feeds.

A feed's only job is to emit closed :class:`~wbtrader.core.models.Bar` objects in
time order. :class:`~wbtrader.data.feed.MarketDataFeed` is the contract; the
polling and streaming implementations satisfy it identically, so switching
transport never touches strategy or engine code.
"""

from wbtrader.data.feed import MarketDataFeed, build_feed
from wbtrader.data.history import load_history
from wbtrader.data.polling import PollingFeed
from wbtrader.data.streaming import StreamingFeed

__all__ = ['MarketDataFeed', 'PollingFeed', 'StreamingFeed', 'build_feed', 'load_history']
