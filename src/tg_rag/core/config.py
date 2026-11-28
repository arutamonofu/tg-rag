from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        extra='ignore'
    )

    app_env: Literal['dev', 'test', 'prod'] = 'dev'
    log_level: Literal['DEBUG', 'INFO', 'WARNING', 'ERROR'] = 'INFO'
    database_url: str = 'postgresql+psycopg://postgres:postgres@localhost:5432/tg_rag'


def get_settings() -> Settings:
    return Settings()