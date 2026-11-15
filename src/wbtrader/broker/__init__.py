"""Order execution backends.

:class:`~wbtrader.broker.base.Broker` is the contract. Two implementations
satisfy it: :class:`~wbtrader.broker.paper_broker.PaperBroker` simulates fills
and never contacts the API, and
:class:`~wbtrader.broker.webull_broker.WebullBroker` submits real orders.

Paper is the default everywhere. Reaching the live broker requires both
``execution.mode: live`` in config and an explicit ``--live`` flag on the CLI.
"""

from wbtrader.broker.base import Broker, build_broker
from wbtrader.broker.paper_broker import PaperBroker
from wbtrader.broker.serialise import to_payload
from wbtrader.broker.webull_broker import WebullBroker

__all__ = ['Broker', 'PaperBroker', 'WebullBroker', 'build_broker', 'to_payload']
