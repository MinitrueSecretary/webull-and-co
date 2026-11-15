"""Logging configuration.

Called before any SDK client is constructed. The Webull clients attach their own
stdout and file handlers on construction unless told otherwise
(see :func:`wbtrader.api.client._suppress_sdk_logging`), so establishing our handlers
first is what keeps the console readable.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_CONSOLE_FORMAT = '%(asctime)s %(levelname)-7s %(name)-28s %(message)s'
_FILE_FORMAT = '%(asctime)s %(levelname)-7s %(name)s %(threadName)s %(message)s'
_TIME_FORMAT = '%Y-%m-%d %H:%M:%S'

_NOISY_LOGGERS = ('urllib3', 'paho', 'webull', 'requests')


def configure_logging(level: str = 'INFO', *, log_file: Path | None = None) -> None:
    """Set up console and optional file logging.

    Safe to call more than once: existing handlers on the root logger are
    replaced rather than added to, so repeated calls never duplicate output.

    Args:
        level: Level for this package's loggers.
        log_file: Optional path for a DEBUG-level file log.
    """
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)

    root.setLevel(logging.DEBUG)

    console = logging.StreamHandler(stream=sys.stdout)
    console.setLevel(getattr(logging, level.upper(), logging.INFO))
    console.setFormatter(logging.Formatter(_CONSOLE_FORMAT, datefmt=_TIME_FORMAT))
    root.addHandler(console)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(_FILE_FORMAT, datefmt=_TIME_FORMAT))
        root.addHandler(file_handler)

    # Third-party libraries are chatty at DEBUG and drown out trading events.
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
