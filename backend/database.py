"""Async SQLAlchemy engine, session management, and DB health checks."""

import time
from collections.abc import AsyncGenerator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from backend.config import get_settings, normalize_async_database_url


class Base(DeclarativeBase):
    """Base declarative class for all PawLift ORM models."""


def build_async_engine(database_url: str | None = None) -> AsyncEngine:
    """Create a configured async SQLAlchemy engine."""
    settings = get_settings()
    target_url = database_url or settings.database_url
    normalized_url, connect_args = normalize_async_database_url(target_url)

    kwargs: dict = {
        "echo": False,
        "pool_pre_ping": True,
    }
    if not normalized_url.startswith("sqlite"):
        connect_args.setdefault("timeout", 25)
        connect_args.setdefault("command_timeout", 25)
        kwargs["pool_size"] = 5
        kwargs["max_overflow"] = 5
        kwargs["pool_recycle"] = 240
    if connect_args:
        kwargs["connect_args"] = connect_args

    return create_async_engine(normalized_url, **kwargs)


engine = build_async_engine()
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Yield an async database session per request."""
    async with AsyncSessionLocal() as session:
        yield session


async def check_db_connection(
    target_engine: AsyncEngine | None = None,
) -> tuple[bool, float | None, str | None]:
    """Verify database connectivity with SELECT 1 and measure latency in ms."""
    active_engine = target_engine or engine
    start = time.perf_counter()
    try:
        async with active_engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return True, latency_ms, None
    except Exception as exc:  # noqa: BLE001 — health check must never crash
        settings = get_settings()
        detail = type(exc).__name__ if settings.app_env == "production" else f"{type(exc).__name__}: {exc}"
        return False, None, detail
