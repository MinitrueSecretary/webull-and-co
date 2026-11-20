"""``config/universe.yaml``: the hand-maintained part of the universe.

ETF membership, sector labels and manual extras are judgement calls, so they live
in a reviewable file rather than being scraped. Index constituents (S&P 500) come
from Wikipedia at refresh time.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from wbtrader.reference.models import InstrumentKind
from wbtrader.reference.symbols import canonical

DEFAULT_UNIVERSE_PATH = Path('config/universe.yaml')


def _clean_tags(tags: list[str]) -> list[str]:
    """Lower-case and de-duplicate tags, keeping order."""
    return list(dict.fromkeys(tag.strip().lower() for tag in tags if tag.strip()))


class EtfEntry(BaseModel):
    """An ETF the strategy may rank or park cash in."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    symbol: str
    name: str = ''
    sector: str
    """GICS sector, or a pseudo-sector such as ``Broad Market`` or ``Fixed Income``."""
    kind: InstrumentKind = InstrumentKind.ETF
    tags: list[str] = Field(default_factory=list)

    @field_validator('symbol')
    @classmethod
    def _canonical(cls, value: str) -> str:
        """Store the symbol in canonical form."""
        return canonical(value)

    @field_validator('tags')
    @classmethod
    def _tags(cls, value: list[str]) -> list[str]:
        """Normalise tags."""
        return _clean_tags(value)

    @field_validator('kind')
    @classmethod
    def _is_fund(cls, value: InstrumentKind) -> InstrumentKind:
        """Reject ``STOCK``: stocks come from index membership or ``extras``."""
        if value is InstrumentKind.STOCK:
            raise ValueError('an ETF entry cannot have kind STOCK')
        return value


class ExtraEntry(BaseModel):
    """A stock outside the S&P 500 that should be in the universe."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    symbol: str
    name: str = ''
    sector: str
    member_from: date | None = None
    """When it joined the universe; ``None`` means always."""
    tags: list[str] = Field(default_factory=list)

    @field_validator('symbol')
    @classmethod
    def _canonical(cls, value: str) -> str:
        """Store the symbol in canonical form."""
        return canonical(value)

    @field_validator('tags')
    @classmethod
    def _tags(cls, value: list[str]) -> list[str]:
        """Normalise tags."""
        return _clean_tags(value)


class UniverseConfig(BaseModel):
    """The whole ``universe.yaml`` document."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    etfs: list[EtfEntry] = Field(default_factory=list)
    extras: list[ExtraEntry] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)
    """Symbols barred from trading even if they are index members."""

    @field_validator('exclude')
    @classmethod
    def _exclude(cls, value: list[str]) -> list[str]:
        """Store excluded symbols in canonical form."""
        return [canonical(item) for item in value]

    @model_validator(mode='after')
    def _no_duplicates(self) -> UniverseConfig:
        """Reject a symbol listed twice across ``etfs`` and ``extras``."""
        seen: set[str] = set()
        for symbol in [e.symbol for e in self.etfs] + [x.symbol for x in self.extras]:
            if symbol in seen:
                raise ValueError(f'{symbol} is listed more than once in universe.yaml')
            seen.add(symbol)
        return self


def load_universe_config(path: Path | None = None) -> UniverseConfig:
    """Load and validate the universe file.

    Args:
        path: File location. Defaults to ``config/universe.yaml``.

    Returns:
        The configuration; empty when the file does not exist.

    Raises:
        ValueError: If the file exists but is not a YAML mapping.
    """
    target = path or DEFAULT_UNIVERSE_PATH
    if not target.exists():
        return UniverseConfig()
    raw = yaml.safe_load(target.read_text(encoding='utf-8'))
    if raw is None:
        return UniverseConfig()
    if not isinstance(raw, dict):
        raise ValueError(f'{target} must contain a YAML mapping')
    return UniverseConfig.model_validate(raw)
