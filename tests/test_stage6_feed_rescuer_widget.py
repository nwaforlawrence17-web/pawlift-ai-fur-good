"""Stage 6 tests: Uplift Feed (/), Rescuer Intake (/submit), and 1-line Widget (/widget-demo)."""

import sys
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.cache import read_cache
from backend.database import Base, get_db
from backend.main import app
from backend.ml_engine import ml_engine
from backend.models import Pet
from backend.security import pow_manager, rate_limiter
from scripts.seed_db import seed_database


@pytest_asyncio.fixture
async def stage6_client():
    """Isolated async SQLite DB + AsyncClient for Stage 6 page and API tests."""
    rate_limiter.reset()
    pow_manager.reset()
    read_cache.clear()
    ml_engine.load()

    test_engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with test_engine.begin() as conn:
        await conn.exec_driver_sql("PRAGMA foreign_keys=ON")
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(
        bind=test_engine, class_=AsyncSession, expire_on_commit=False
    )
    async with session_factory() as seed_sess:
        await seed_database(seed_sess)

    async def _override_get_db():
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = _override_get_db
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client, session_factory

    app.dependency_overrides.clear()
    await test_engine.dispose()


@pytest.mark.asyncio
async def test_stage6_pages_and_embed_widget_js(stage6_client) -> None:
    """Verify /, /submit, /widget-demo, and /embed/pawlift-widget.js serve 200 cleanly."""
    client, _ = stage6_client

    for route in ("/", "/submit", "/widget-demo"):
        resp = await client.get(route)
        assert resp.status_code == 200, f"{route} failed: {resp.status_code}"
        assert "Simulated Sandbox (No Real Charge)" in resp.text
        assert "Judge Mode" in resp.text

    r_js = await client.get("/embed/pawlift-widget.js")
    assert r_js.status_code == 200
    assert "javascript" in r_js.headers.get("content-type", "").lower()
    assert "attachShadow" in r_js.text


@pytest.mark.asyncio
async def test_uplift_feed_ranking_filtering_and_quarantine_exclusion(stage6_client) -> None:
    """Verify /api/pets/feed ranks by lift_per_dollar descending and hides quarantined pets."""
    client, session_factory = stage6_client

    # Quarantine one pet and confirm it is excluded from feed
    async with session_factory() as sess:
        target_pet = await sess.scalar(
            select(Pet).where(Pet.external_pet_id == "SYNTH-PET-002")
        )
        assert target_pet is not None
        target_pet.quarantine_status = "quarantined_duplicate"
        await sess.commit()

    r_all = await client.get("/api/pets/feed?limit=60")
    assert r_all.status_code == 200
    body = r_all.json()
    assert body["total_active_pets"] == 49
    ext_ids = [item["external_pet_id"] for item in body["items"]]
    assert "SYNTH-PET-002" not in ext_ids

    lpd_list = [item["best_lift_per_dollar"] for item in body["items"]]
    assert lpd_list == sorted(lpd_list, reverse=True)

    # Category & species filter checks
    r_med = await client.get("/api/pets/feed?category=medical_urgent&species=1")
    assert r_med.status_code == 200
    for item in r_med.json()["items"]:
        assert item["category_tag"] == "medical_urgent"
        assert item["species"] == 1


@pytest.mark.asyncio
async def test_widget_pet_endpoint_lookup_by_external_id_and_uuid(stage6_client) -> None:
    """Verify /api/widget/pet/{pet_ref} resolves external IDs, UUIDs, and 404s missing pets."""
    client, _ = stage6_client

    r_ext = await client.get("/api/widget/pet/SYNTH-PET-001")
    assert r_ext.status_code == 200
    w1 = r_ext.json()
    assert w1["external_pet_id"] == "SYNTH-PET-001"
    assert w1["is_simulated"] is True
    assert w1["top_bounty"] is not None

    r_uuid = await client.get(f"/api/widget/pet/{w1['pet_id']}")
    assert r_uuid.status_code == 200
    assert r_uuid.json()["external_pet_id"] == "SYNTH-PET-001"

    r_missing = await client.get("/api/widget/pet/NONEXISTENT-999")
    assert r_missing.status_code == 404
