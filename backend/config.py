"""Application configuration loaded from environment variables."""

from functools import lru_cache
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings with strict resource and upload ceilings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "PawLift"
    app_env: str = "development"
    log_level: str = "INFO"
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/pawlift"
    max_ram_mb: float = 400.0
    max_upload_bytes: int = 5 * 1024 * 1024
    simulated_sandbox_mode: bool = True
    secret_salt: str = "dev-only-salt"


def normalize_async_database_url(raw_url: str) -> tuple[str, dict]:
    """Normalize PostgreSQL URLs (including Neon) for SQLAlchemy + asyncpg."""
    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql+asyncpg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+asyncpg://" + url[len("postgresql://") :]

    connect_args: dict = {}
    if url.startswith("postgresql+asyncpg://"):
        parsed = urlparse(url)
        query = parse_qs(parsed.query, keep_blank_values=True)
        sslmode = query.pop("sslmode", [None])[0]
        channel_binding = query.pop("channel_binding", [None])[0]
        if sslmode in ("require", "verify-ca", "verify-full") or channel_binding:
            connect_args["ssl"] = "require"
        rebuilt_query = urlencode(query, doseq=True)
        url = urlunparse(parsed._replace(query=rebuilt_query))

    return url, connect_args


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
