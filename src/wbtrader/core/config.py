"""Configuration loading and validation.

Secrets come from the environment (``.env``); everything else comes from a YAML
file so that strategy parameters and risk limits can be tuned without editing
code. Both are validated by pydantic on load, so a malformed config fails at
startup rather than midway through a trading session.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from wbtrader.core.enums import Category, Timespan

DEFAULT_CONFIG_PATH = Path('config/strategies.yaml')


class WebullSettings(BaseSettings):
    """Credentials and endpoints, read from the environment or ``.env``.

    The app secret is never logged; :meth:`redacted` produces a safe summary.
    """

    model_config = SettingsConfigDict(
        env_prefix='WEBULL_',
        env_file='.env',
        env_file_encoding='utf-8',
        extra='ignore',
        frozen=True,
    )

    app_key: str = ''
    app_secret: str = ''
    region_id: str = 'th'
    account_id: str = ''
    api_endpoint: str = ''
    quotes_endpoint: str = ''
    openapi_token_dir: str = 'conf'

    @field_validator('region_id')
    @classmethod
    def _validate_region(cls, value: str) -> str:
        """Reject region codes the SDK does not know about."""
        valid = {'us', 'hk', 'jp', 'sg', 'th', 'au', 'my', 'uk', 'br', 'mx', 'za', 'eu'}
        normalised = value.strip().lower()
        if normalised not in valid:
            raise ValueError(f'region_id must be one of {sorted(valid)}, got {value!r}')
        return normalised

    @property
    def is_configured(self) -> bool:
        """Whether credentials are present and a live client can be built."""
        return bool(self.app_key and self.app_secret)

    def require_credentials(self) -> None:
        """Raise if credentials are missing.

        Raises:
            ValueError: If the app key or secret is unset.
        """
        if not self.is_configured:
            raise ValueError(
                'WEBULL_APP_KEY and WEBULL_APP_SECRET must be set. '
                'Copy .env.example to .env and fill them in.'
            )

    def require_account_id(self) -> str:
        """Return the configured account id, raising a helpful error if unset.

        Returns:
            The trading account id.

        Raises:
            ValueError: If no account id is configured.
        """
        if not self.account_id:
            raise ValueError(
                'WEBULL_ACCOUNT_ID is not set. Run `wbtrader accounts` to list your '
                'accounts, then put the id in .env.'
            )
        return self.account_id

    def redacted(self) -> dict[str, str]:
        """Return a log-safe view of the settings with the secret masked."""
        return {
            'app_key': f'{self.app_key[:4]}...' if self.app_key else '<unset>',
            'app_secret': '<set>' if self.app_secret else '<unset>',
            'region_id': self.region_id,
            'account_id': self.account_id or '<unset>',
            'api_endpoint': self.api_endpoint or '<sdk default>',
            'quotes_endpoint': self.quotes_endpoint or '<sdk default>',
        }


class ExecutionConfig(BaseModel):
    """How orders reach the market."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    mode: str = Field(default='paper', pattern='^(paper|live)$')
    preview: bool = True
    """Call ``preview_order`` before ``place_order`` to catch rejections early."""

    default_order_type: str = Field(default='MARKET', pattern='^(MARKET|LIMIT)$')
    limit_offset_bps: int = Field(default=5, ge=0, le=1000)
    """When placing limit orders, how far through the touch to price them."""

    order_poll_seconds: float = Field(default=2.0, gt=0)
    order_timeout_seconds: float = Field(default=60.0, gt=0)

    @property
    def is_live(self) -> bool:
        """Whether real orders will be sent to the broker."""
        return self.mode == 'live'


class PaperConfig(BaseModel):
    """Fill simulation parameters for :class:`~wbtrader.broker.paper_broker.PaperBroker`."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    starting_cash: Decimal = Decimal('100000')
    slippage_bps: Decimal = Field(default=Decimal('2'), ge=0)
    """Adverse price movement applied to every simulated fill, in basis points."""

    commission_pct: Decimal = Field(default=Decimal('0'), ge=0, le=100)
    """Commission as a percentage of trade value; ``0.10`` means 0.10%."""

    commission_per_share: Decimal = Field(default=Decimal('0'), ge=0)
    """Flat per-share commission, added to the percentage component."""

    commission_minimum: Decimal = Field(default=Decimal('0'), ge=0)


class DataConfig(BaseModel):
    """Market data source and cadence."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    feed: str = Field(default='polling', pattern='^(polling|streaming)$')
    category: Category = Category.US_STOCK
    timespan: Timespan = Timespan.M5
    poll_interval_seconds: float = Field(default=30.0, gt=0)
    warmup_bars: int = Field(default=200, ge=1, le=1200)
    """Historical bars fetched at startup so indicators are warm before trading."""

    extended_hours: bool = False


class RiskConfig(BaseModel):
    """Pre-trade limits enforced on every order before it leaves the process.

    A value of ``None`` disables that particular check. ``max_daily_loss`` is the
    kill switch: breaching it cancels open orders and halts the engine.
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    max_order_notional: Decimal | None = Decimal('5000')
    max_position_notional: Decimal | None = Decimal('10000')
    max_gross_exposure: Decimal | None = Decimal('50000')
    max_open_orders: int | None = Field(default=5, ge=1)
    max_orders_per_day: int | None = Field(default=100, ge=1)
    max_daily_loss: Decimal | None = Decimal('1000')
    allowed_symbols: list[str] = Field(default_factory=list)
    """Empty means every symbol in the run is allowed."""

    flatten_on_kill: bool = True

    @field_validator('allowed_symbols')
    @classmethod
    def _upper(cls, value: list[str]) -> list[str]:
        """Normalise the allow-list so symbol comparison is case-insensitive."""
        return [item.strip().upper() for item in value]


class StrategyConfig(BaseModel):
    """A named strategy instance: which class to build, over which symbols."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    strategy: str
    """Registry name, e.g. ``sma_crossover``."""

    symbols: list[str] = Field(default_factory=list)
    enabled: bool = True
    params: dict[str, float] = Field(default_factory=dict)

    @field_validator('symbols')
    @classmethod
    def _upper(cls, value: list[str]) -> list[str]:
        """Uppercase symbols so config casing never causes a lookup miss."""
        return [item.strip().upper() for item in value]


class AppConfig(BaseModel):
    """Top-level configuration document."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    paper: PaperConfig = Field(default_factory=PaperConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    strategies: dict[str, StrategyConfig] = Field(default_factory=dict)
    log_level: str = Field(default='INFO', pattern='^(DEBUG|INFO|WARNING|ERROR)$')

    @model_validator(mode='after')
    def _check_strategies_have_symbols(self) -> AppConfig:
        """Ensure every enabled strategy names at least one symbol."""
        for name, cfg in self.strategies.items():
            if cfg.enabled and not cfg.symbols:
                raise ValueError(f'Strategy {name!r} is enabled but lists no symbols')
        return self

    def strategy_or_raise(self, name: str) -> StrategyConfig:
        """Look up a configured strategy instance by name.

        Args:
            name: Key under ``strategies`` in the YAML file.

        Returns:
            The matching strategy configuration.

        Raises:
            KeyError: If no such entry exists.
        """
        try:
            return self.strategies[name]
        except KeyError:
            known = ', '.join(sorted(self.strategies)) or '<none>'
            raise KeyError(f'No strategy {name!r} in config. Configured: {known}') from None


def load_config(path: Path | None = None) -> AppConfig:
    """Load and validate the YAML configuration.

    A missing file is not an error: the built-in defaults are safe (paper mode,
    conservative risk limits), which keeps ``wbtrader quote`` and other read-only
    commands usable before any config exists.

    Args:
        path: Config file location. Defaults to ``config/strategies.yaml``.

    Returns:
        The validated configuration.

    Raises:
        ValueError: If the file exists but is not a YAML mapping.
    """
    config_path = path or DEFAULT_CONFIG_PATH
    if not config_path.exists():
        return AppConfig()

    raw = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if raw is None:
        return AppConfig()
    if not isinstance(raw, dict):
        raise ValueError(f'{config_path} must contain a YAML mapping, got {type(raw).__name__}')
    return AppConfig.model_validate(raw)


def load_settings() -> WebullSettings:
    """Load credentials from the environment and ``.env``.

    Returns:
        The validated settings object.
    """
    return WebullSettings()
