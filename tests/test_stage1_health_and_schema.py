"""Stage 1 tests: PostgreSQL DDL compilation, constraints, seeder, and GET /health."""

import sys
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.schema import CreateTable

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.database import Base
from backend.main import app
from backend.models import (
    AbuseAuditLog,
    LedgerEntry,
    LiftBounty,
    Pet,
    PetMoment,
    Pledge,
    Shelter,
    SponsorPool,
)
from scripts.seed_db import seed_database


@pytest_asyncio.fixture
async def async_session():
    """Create an isolated in-memory async SQLite database with FK enforcement."""
    test_engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)

    async with test_engine.begin() as conn:
        await conn.exec_driver_sql("PRAGMA foreign_keys=ON")
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(
        bind=test_engine, class_=AsyncSession, expire_on_commit=False
    )
    async with session_factory() as session:
        await session.execute(func.now())
        yield session

    await test_engine.dispose()


def test_postgres_ddl_compilation() -> None:
    """Verify all 8 tables compile cleanly to PostgreSQL DDL with expected constraints."""
    expected_tables = {
        "shelters",
        "pets",
        "lift_bounties",
        "sponsor_pools",
        "pledges",
        "ledger_entries",
        "pet_moments",
        "abuse_audit_logs",
    }
    assert expected_tables.issubset(set(Base.metadata.tables.keys()))

    pg_dialect = postgresql.dialect()
    compiled_sql = "\n".join(
        str(CreateTable(table).compile(dialect=pg_dialect))
        for table in Base.metadata.sorted_tables
    )
    assert "JSONB" in compiled_sql
    assert "UUID" in compiled_sql
    assert "ck_pledges_accounting_identity" in compiled_sql
    assert "ck_sponsor_is_simulated" in compiled_sql
    assert "ck_pets_age_months" in compiled_sql


@pytest.mark.asyncio
async def test_seeder_is_idempotent_and_populates_targets(
    async_session: AsyncSession,
) -> None:
    """Seeder must create 5 shelters, 50 rescue pets, bounties, and 3 sponsor pools once."""
    first_summary = await seed_database(async_session)
    assert first_summary["shelters_created"] == 5
    assert first_summary["pets_created"] == 50
    assert first_summary["bounties_created"] >= 50
    assert first_summary["pools_created"] == 3

    second_summary = await seed_database(async_session)
    assert second_summary == {
        "shelters_created": 0,
        "pets_created": 0,
        "bounties_created": 0,
        "pools_created": 0,
    }

    pet_count = await async_session.scalar(select(func.count(Pet.id)))
    pool_count = await async_session.scalar(select(func.count(SponsorPool.id)))
    shelter_count = await async_session.scalar(select(func.count(Shelter.id)))
    assert pet_count == 50
    assert pool_count == 3
    assert shelter_count == 5


@pytest.mark.asyncio
async def test_double_entry_ledger_and_constraints(
    async_session: AsyncSession,
) -> None:
    """Verify valid balanced pledge + ledger rows succeed and bad rows fail CHECKs."""
    await seed_database(async_session)
    pet = await async_session.scalar(select(Pet).limit(1))
    bounty = await async_session.scalar(
        select(LiftBounty).where(LiftBounty.pet_id == pet.id).limit(1)
    )
    assert pet is not None and bounty is not None
    shelter_id = pet.shelter_id
    pet_id = pet.id
    bounty_id = bounty.id

    # $10.00 gross donation => modeled Stripe fee = round(1000 * 0.029) + 30 = 59 cents
    # net_shelter_payout = 941 cents
    tx_group = uuid.uuid4()
    pledge = Pledge(
        idempotency_key="idem-test-001",
        pledge_source="bounty_donation",
        shelter_id=shelter_id,
        pet_id=pet_id,
        bounty_id=bounty_id,
        gross_amount_cents=1000,
        simulated_gateway_fee_cents=59,
        platform_ops_fee_cents=0,
        sponsor_match_amount_cents=0,
        net_shelter_payout_cents=941,
        is_simulated=True,
        client_ip_hash="hash-ip-1",
        device_fingerprint_hash="hash-fp-1",
        receipt_code="PL-TEST-0001",
    )
    async_session.add(pledge)
    await async_session.flush()

    entries = [
        LedgerEntry(
            transaction_group_id=tx_group,
            pledge_id=pledge.id,
            account_code="donor_clearing",
            direction="DEBIT",
            amount_cents=1000,
        ),
        LedgerEntry(
            transaction_group_id=tx_group,
            pledge_id=pledge.id,
            account_code="gateway_fee_expense",
            direction="CREDIT",
            amount_cents=59,
        ),
        LedgerEntry(
            transaction_group_id=tx_group,
            pledge_id=pledge.id,
            account_code="shelter_payout_payable",
            account_entity_id=shelter_id,
            direction="CREDIT",
            amount_cents=941,
        ),
    ]
    async_session.add_all(entries)

    moment = PetMoment(
        matched_pet_id=pet_id,
        pawpularity_score=78.5,
        photo_diagnostics={"Eyes": 1, "Face": 1, "Blur": 0},
        cosine_similarity=0.89,
        share_token="share-tok-001",
        client_ip_hash="hash-ip-1",
        device_fingerprint_hash="hash-fp-1",
    )
    audit = AbuseAuditLog(
        event_type="rate_limit_blocked",
        endpoint="/api/pledges",
        client_ip_hash="hash-ip-2",
        severity="medium",
        details={"window_seconds": 60, "attempts": 11},
    )
    async_session.add_all([moment, audit])
    await async_session.commit()

    # Check unbalanced pledge fails accounting identity CHECK constraint
    bad_pledge = Pledge(
        idempotency_key="idem-test-bad",
        pledge_source="bounty_donation",
        shelter_id=shelter_id,
        pet_id=pet_id,
        gross_amount_cents=1000,
        simulated_gateway_fee_cents=59,
        platform_ops_fee_cents=0,
        sponsor_match_amount_cents=0,
        net_shelter_payout_cents=999,  # intentionally unbalanced
        is_simulated=True,
        client_ip_hash="hash-ip-1",
        device_fingerprint_hash="hash-fp-1",
        receipt_code="PL-TEST-BAD",
    )
    async_session.add(bad_pledge)
    with pytest.raises(IntegrityError):
        await async_session.commit()
    await async_session.rollback()

    # Check negative age fails CHECK constraint
    bad_pet = Pet(
        shelter_id=shelter_id,
        rescuer_id="SYNTH-BAD",
        name="InvalidAge",
        species=1,
        age_months=-5,
        breed1="Mixed",
        gender=1,
        color1="Brown",
        maturity_size=2,
        fur_length=1,
        vaccinated=1,
        dewormed=1,
        sterilized=1,
        health=1,
        description="Invalid age test",
        photo_url="/static/seed/dog-01.jpg",
        photo_phash="0000000000000000",
        baseline_adoption_prob=0.3,
        projected_adoption_prob=0.5,
        pawpularity_score=50.0,
    )
    async_session.add(bad_pet)
    with pytest.raises(IntegrityError):
        await async_session.commit()
    await async_session.rollback()


def test_health_endpoint_ok_and_degraded() -> None:
    """Verify GET /health reports DB status and RAM < 400 MB without crashing."""
    with patch(
        "backend.main.check_db_connection",
        new=AsyncMock(return_value=(True, 4.2, None)),
    ):
        client = TestClient(app)
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["database_connected"] is True
        assert body["simulated_sandbox_mode"] is True
        assert body["memory_ceiling_mb"] == 400.0
        assert body["memory_rss_mb"] < 400.0
        assert body["memory_within_budget"] is True

    with patch(
        "backend.main.check_db_connection",
        new=AsyncMock(return_value=(False, None, "ConnectionRefusedError: test")),
    ):
        client = TestClient(app)
        resp = client.get("/health")
        assert resp.status_code == 503
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["database_connected"] is False
