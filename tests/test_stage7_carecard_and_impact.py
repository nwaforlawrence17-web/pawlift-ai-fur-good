"""Stage 7 tests: CareCard premium utility (/carecard) & live Economics (/impact)."""

import sys
import uuid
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
from backend.models import Pet, PetMoment
from backend.security import pow_manager, rate_limiter
from scripts.seed_db import seed_database


@pytest_asyncio.fixture
async def stage7_client():
    """Isolated async SQLite DB + AsyncClient for Stage 7 tests."""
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
async def test_carecard_and_impact_pages_and_copy_consistency(stage7_client) -> None:
    """Verify /carecard, /impact, carecard-qr.js, and clear counterfactual bundle copy."""
    client, _ = stage7_client

    for route in ("/carecard", "/impact"):
        r = await client.get(route)
        assert r.status_code == 200
        assert "Simulated Sandbox (No Real Charge)" in r.text

    r_qr = await client.get("/static/js/carecard-qr.js")
    assert r_qr.status_code == 200
    assert "renderCareCard" in r_qr.text

    r_studio = await client.get("/studio")
    assert "Full-Care Target (All Bounties Combined)" in r_studio.text


@pytest.mark.asyncio
async def test_carecard_budget_estimator_and_validation(stage7_client) -> None:
    """Verify /api/carecard/estimate scales by life stage and rejects bad payloads with 422."""
    client, _ = stage7_client

    r_adult = await client.post(
        "/api/carecard/estimate",
        json={"species": 1, "age_months": 24, "maturity_size": 2, "vaccinated": 1, "sterilized": 1},
    )
    assert r_adult.status_code == 200
    adult = r_adult.json()

    r_senior = await client.post(
        "/api/carecard/estimate",
        json={"species": 1, "age_months": 108, "maturity_size": 3, "vaccinated": 2, "sterilized": 2},
    )
    assert r_senior.status_code == 200
    senior = r_senior.json()
    assert senior["life_stage"] == "Senior (7+ yrs)"
    assert senior["total_annual_usd"] > adult["total_annual_usd"]

    assert (
        await client.post("/api/carecard/estimate", json={"species": 9, "age_months": -1})
    ).status_code == 422


@pytest.mark.asyncio
async def test_carecard_unlock_and_live_impact_telemetry(stage7_client) -> None:
    """Verify $3 CareCard unlock updates PetMoment and /api/impact/telemetry reconciles ledger."""
    client, session_factory = stage7_client

    async with session_factory() as sess:
        pet = await sess.scalar(select(Pet).limit(1))
        moment = PetMoment(
            matched_pet_id=pet.id,
            pawpularity_score=82.0,
            photo_diagnostics={"Eyes": 1},
            cosine_similarity=0.92,
            share_token=f"care-tok-{uuid.uuid4().hex[:8]}",
            client_ip_hash="ip-care",
            device_fingerprint_hash="fp-care",
        )
        sess.add(moment)
        await sess.commit()
        pet_id, moment_id = pet.id, moment.id

    ch = (await client.get("/api/security/pow-challenge")).json()
    r_unlock = await client.post(
        "/api/pledges",
        json={
            "idempotency_key": f"idem-care-{uuid.uuid4()}",
            "pledge_source": "carecard_premium",
            "pet_id": str(pet_id),
            "moment_id": str(moment_id),
            "gross_amount_cents": 300,
            "donor_alias": "CareCard Buyer",
            "pow_challenge": ch["challenge"],
            "pow_nonce": pow_manager.solve_for_testing(ch),
            "pow_signature": ch["signature"],
        },
    )
    assert r_unlock.status_code == 200, r_unlock.text
    receipt = r_unlock.json()
    assert receipt["net_shelter_payout_cents"] == 209
    assert receipt["platform_ops_fee_cents"] == 52

    async with session_factory() as sess:
        refreshed = await sess.scalar(select(PetMoment).where(PetMoment.id == moment_id))
        assert refreshed is not None and refreshed.carecard_unlocked is True

    r_tel = await client.get("/api/impact/telemetry")
    assert r_tel.status_code == 200
    tel = r_tel.json()
    assert tel["ledger_balanced"] is True
    assert tel["ledger_debit_sum_cents"] == 300
    assert tel["ledger_credit_sum_cents"] == 300
    assert tel["total_net_shelter_payout_cents"] == 209
    assert tel["total_platform_ops_cents"] == 52
    assert tel["memory_rss_mb"] < 400.0
    assert tel["monthly_ai_api_cost_usd"] == 0.0
    assert tel["cost_per_1000_mau_usd"] == 3.19
    assert len(tel["recent_pledges"]) == 1
