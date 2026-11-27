"""
src/config.py – Pydantic settings loaded from environment / .env file.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # PostgreSQL
    POSTGRES_HOST: str = Field(default="localhost")
    POSTGRES_PORT: int = Field(default=5432)
    POSTGRES_DB: str = Field(default="support_analytics")
    POSTGRES_USER: str = Field(default="support_admin")
    POSTGRES_PASSWORD: str = Field(default="change_me_local_dev")
    DATABASE_URL: str = Field(
        default="postgresql://support_admin:change_me_local_dev@localhost:5432/support_analytics"
    )

    # Embedding & LLM
    EMBEDDING_PROVIDER: str = Field(default="gemini")
    LLM_PROVIDER: str = Field(default="gemini")
    GEMINI_API_KEY: str = Field(default="")
    EMBEDDING_MODEL: str = Field(default="text-embedding-004")
    LLM_MODEL: str = Field(default="gemini-2.5-flash")

    # RAG settings
    CHUNK_SIZE: int = Field(default=500)
    CHUNK_OVERLAP: int = Field(default=100)
    TOP_K: int = Field(default=5)
    SIMILARITY_THRESHOLD: float = Field(default=0.3)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def database_url_safe(self) -> str:
        """DATABASE_URL with password masked for logging."""
        url = self.DATABASE_URL
        if self.POSTGRES_PASSWORD and self.POSTGRES_PASSWORD in url:
            url = url.replace(self.POSTGRES_PASSWORD, "***")
        return url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings: Settings = get_settings()
