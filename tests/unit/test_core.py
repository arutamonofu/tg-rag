import pytest
from pydantic import ValidationError

from tg_rag.core.config import Settings, get_settings
from tg_rag.core.logging import configure_logging


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    settings = Settings()

    assert settings.app_env == "dev"
    assert settings.log_level == "INFO"
    assert settings.database_url == "postgresql+psycopg://postgres:postgres@localhost:5432/tg_rag"


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "prod")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    settings = get_settings()

    assert settings.app_env == "prod"
    assert settings.log_level == "DEBUG"


def test_settings_invalid_app_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "unknown")

    with pytest.raises(ValidationError):
        Settings()


def test_configure_logging_modes() -> None:
    configure_logging(log_level="INFO", json_logs=False)
    configure_logging(log_level="DEBUG", json_logs=True)