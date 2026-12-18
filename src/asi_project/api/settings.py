"""Konfiguracja aplikacji API ładowana ze zmiennych środowiskowych i pliku .env."""

from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from asi_project.api.schemas import PersistenceMode

DEFAULT_DATABASE_URL = "sqlite:///./data/predictions.db"
DEFAULT_PERSISTENCE_MODE: PersistenceMode = "disabled"
DEFAULT_PORT = 8000


class Settings(BaseSettings):
    """UstawieniaAPI pobierane z env"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    api_key: SecretStr | None = Field(default=None)
    persistence_mode: PersistenceMode = Field(default=DEFAULT_PERSISTENCE_MODE)
    database_url: str = Field(default=DEFAULT_DATABASE_URL)
    model_package_dir: Path | None = Field(default=None)
    port: int = Field(default=DEFAULT_PORT, ge=1, le=65535)

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_api_key_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("model_package_dir", mode="before")
    @classmethod
    def _empty_path_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def api_key_value(self) -> str:
        """Zwraca czystą wartość tokenu API_KEY (pusty string, jeśli nieustawiony)."""
        if self.api_key is None:
            return ""
        return self.api_key.get_secret_value().strip()


def get_settings() -> Settings:
    """Tworzy instancję ustawień z aktualnego środowiska i pliku `.env`."""
    return Settings()
