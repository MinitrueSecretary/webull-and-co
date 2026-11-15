"""wbtrader: an algorithmic trading framework built on the Webull OpenAPI.

The package is layered so that strategy code never touches the vendor SDK:

    feed (data) -> engine -> strategy -> risk -> broker

Only :mod:`wbtrader.api.adapters` and :mod:`wbtrader.api.client` import from ``webull``.
Everything above them works with the typed models in :mod:`wbtrader.core.models`.
"""

__version__ = '0.1.0'
