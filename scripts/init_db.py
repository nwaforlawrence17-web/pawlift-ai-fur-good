"""Idempotent PostgreSQL schema initializer for PawLift."""

import asyncio
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.database import Base, engine
import backend.models  # noqa: F401 — register all ORM tables on Base.metadata


async def init_schema() -> list[str]:
    """Create all tables in Base.metadata if they do not already exist."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return sorted(Base.metadata.tables.keys())


if __name__ == "__main__":
    tables = asyncio.run(init_schema())
    print(f"Schema initialized successfully. Tables ({len(tables)}): {', '.join(tables)}")
