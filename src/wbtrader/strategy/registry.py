"""Strategy registry.

Maps a config string like ``sma_crossover`` to a class, so adding a strategy
never means editing the engine, the CLI, or a factory ``if`` chain. Decorate the
class and it becomes selectable from YAML and the command line.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable

from wbtrader.core.errors import StrategyNotFoundError
from wbtrader.strategy.base import Strategy

_REGISTRY: dict[str, type[Strategy]] = {}
_DISCOVERED = False


def register(name: str) -> Callable[[type[Strategy]], type[Strategy]]:
    """Register a strategy class under a lookup name.

    Args:
        name: The name used in configuration and on the command line.

    Returns:
        A class decorator that records the class and returns it unchanged.

    Raises:
        ValueError: If the name is already registered by a different class.
    """

    def decorator(cls: type[Strategy]) -> type[Strategy]:
        existing = _REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(f'Strategy name {name!r} is already registered to {existing.__name__}')
        _REGISTRY[name] = cls
        cls.name = name
        return cls

    return decorator


def discover() -> None:
    """Import every module in this package so decorators run.

    Called automatically by :func:`get_strategy` and :func:`available`. Without
    it, a strategy module that nothing imports would never register itself.
    """
    global _DISCOVERED
    if _DISCOVERED:
        return
    _DISCOVERED = True

    package = importlib.import_module(__package__ or 'wbtrader.strategy')
    for module_info in pkgutil.iter_modules(package.__path__):
        if module_info.name in {'base', 'registry', 'indicators'}:
            continue
        importlib.import_module(f'{package.__name__}.{module_info.name}')


def get_strategy(name: str) -> type[Strategy]:
    """Look up a registered strategy class.

    Args:
        name: The registered name.

    Returns:
        The strategy class.

    Raises:
        StrategyNotFoundError: If no strategy is registered under that name.
    """
    discover()
    cls = _REGISTRY.get(name)
    if cls is None:
        known = ', '.join(sorted(_REGISTRY)) or '<none registered>'
        raise StrategyNotFoundError(f'Unknown strategy {name!r}. Available: {known}')
    return cls


def available() -> list[str]:
    """List every registered strategy name.

    Returns:
        Registered names, sorted.
    """
    discover()
    return sorted(_REGISTRY)
