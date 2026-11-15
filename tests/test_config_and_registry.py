"""Configuration loading, and the strategy registry that makes extension cheap."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from wbtrader.core.config import AppConfig, WebullSettings, load_config
from wbtrader.core.errors import StrategyNotFoundError
from wbtrader.core.models import Bar, Signal
from wbtrader.strategy.base import Strategy, StrategyContext
from wbtrader.strategy.registry import available, get_strategy, register
from wbtrader.strategy.sma_crossover import SmaCrossoverStrategy


class TestLoadConfig:
    def test_a_missing_file_yields_safe_defaults(self, tmp_path: Path) -> None:
        # Read-only commands must work before any config exists.
        config = load_config(tmp_path / 'nope.yaml')
        assert config.execution.mode == 'paper'
        assert not config.execution.is_live

    def test_an_empty_file_yields_defaults(self, tmp_path: Path) -> None:
        path = tmp_path / 'empty.yaml'
        path.write_text('', encoding='utf-8')
        assert load_config(path).execution.mode == 'paper'

    def test_parses_a_full_document(self, tmp_path: Path) -> None:
        path = tmp_path / 'config.yaml'
        path.write_text(
            """
execution:
  mode: live
data:
  timespan: M15
  feed: streaming
risk:
  max_daily_loss: 250
strategies:
  my_run:
    strategy: sma_crossover
    symbols: [aapl, msft]
    params:
      fast_period: 5
""",
            encoding='utf-8',
        )
        config = load_config(path)

        assert config.execution.is_live
        assert config.data.timespan.value == 'M15'
        assert config.strategies['my_run'].symbols == ['AAPL', 'MSFT']

    def test_rejects_an_unknown_key(self, tmp_path: Path) -> None:
        # `extra='forbid'` turns a typo into a startup failure, not silent drift.
        path = tmp_path / 'config.yaml'
        path.write_text('execution:\n  moed: live\n', encoding='utf-8')
        with pytest.raises(ValidationError):
            load_config(path)

    def test_rejects_a_non_mapping_document(self, tmp_path: Path) -> None:
        path = tmp_path / 'config.yaml'
        path.write_text('- a\n- b\n', encoding='utf-8')
        with pytest.raises(ValueError, match='must contain a YAML mapping'):
            load_config(path)

    def test_rejects_an_enabled_strategy_without_symbols(self, tmp_path: Path) -> None:
        path = tmp_path / 'config.yaml'
        path.write_text(
            'strategies:\n  s:\n    strategy: sma_crossover\n    enabled: true\n',
            encoding='utf-8',
        )
        with pytest.raises(ValidationError, match='lists no symbols'):
            load_config(path)

    def test_rejects_an_invalid_execution_mode(self) -> None:
        with pytest.raises(ValidationError):
            AppConfig.model_validate({'execution': {'mode': 'yolo'}})

    def test_the_shipped_config_is_valid(self) -> None:
        # Guards against the committed example drifting out of sync with the schema.
        config = load_config(Path('config/strategies.yaml'))
        assert 'sma_crossover' in config.strategies
        assert not config.execution.is_live


class TestSettings:
    def test_rejects_an_unknown_region(self) -> None:
        with pytest.raises(ValidationError, match='region_id must be one of'):
            WebullSettings(app_key='k', app_secret='s', region_id='zz')

    def test_normalises_region_case(self) -> None:
        assert WebullSettings(app_key='k', app_secret='s', region_id='TH').region_id == 'th'

    def test_reports_missing_credentials_with_a_helpful_message(self) -> None:
        settings = WebullSettings(app_key='', app_secret='')
        assert not settings.is_configured
        with pytest.raises(ValueError, match=r'Copy \.env\.example'):
            settings.require_credentials()

    def test_requires_an_account_id_for_trading(self) -> None:
        settings = WebullSettings(app_key='k', app_secret='s', account_id='')
        with pytest.raises(ValueError, match='wbtrader accounts'):
            settings.require_account_id()

    def test_the_secret_is_never_exposed_by_redacted(self) -> None:
        settings = WebullSettings(app_key='abcdefgh', app_secret='supersecret')
        redacted = settings.redacted()

        assert 'supersecret' not in str(redacted)
        assert redacted['app_secret'] == '<set>'
        assert redacted['app_key'] == 'abcd...'


class TestRegistry:
    def test_the_sample_strategy_is_registered(self) -> None:
        assert 'sma_crossover' in available()
        assert get_strategy('sma_crossover') is SmaCrossoverStrategy

    def test_an_unknown_name_lists_what_is_available(self) -> None:
        with pytest.raises(StrategyNotFoundError, match='Available:'):
            get_strategy('does_not_exist')

    def test_registering_a_new_strategy_needs_no_other_change(self) -> None:
        # This is the whole extension story: one class, one decorator.
        @register('test_only_strategy')
        class Custom(Strategy):
            """A minimal custom strategy."""

            def on_bar(self, bar: Bar, ctx: StrategyContext) -> list[Signal]:
                return []

        try:
            assert get_strategy('test_only_strategy') is Custom
            assert Custom.name == 'test_only_strategy'
            assert isinstance(Custom.from_params({}), Custom)
        finally:
            from wbtrader.strategy import registry

            registry._REGISTRY.pop('test_only_strategy', None)

    def test_a_duplicate_name_is_rejected(self) -> None:
        with pytest.raises(ValueError, match='already registered'):

            @register('sma_crossover')
            class Clash(Strategy):
                """Conflicts with the sample strategy."""

                def on_bar(self, bar: Bar, ctx: StrategyContext) -> list[Signal]:
                    return []


class TestFromParams:
    def test_unknown_params_are_ignored(self) -> None:
        strategy = SmaCrossoverStrategy.from_params({'nonsense': 1.0, 'fast_period': 4.0})
        assert isinstance(strategy, SmaCrossoverStrategy)

    def test_the_instance_name_is_applied(self) -> None:
        strategy = SmaCrossoverStrategy.from_params({}, name='my_instance')
        assert strategy.name == 'my_instance'
