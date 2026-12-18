"""Stage 4 tests: ACID double-entry ledger, PoW/honeypot, rate limits, caps, and duplicate quarantine."""

import sys
import uuid
from io import BytesIO
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
from PIL import Image, ImageDraw
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.database import Base, get_db
from backend.main import app
from backend.ml_engine import ml_engine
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
from backend.security import pow_manager, rate_limiter
from scripts.seed_db import seed_database


@pytest_asyncio.fixture
async def stage4_client():
    """Provide an isolated async DB session and AsyncClient with clean security state."""
    rate_limiter.reset()
    pow_manager.reset()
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


async def _solve_pow(client: httpx.AsyncClient) -> dict[str, str]:
    resp = await client.get("/api/security/pow-challenge")
    assert resp.status_code == 200
    ch = resp.json()
    nonce = pow_manager.solve_for_testing(ch)
    return {
        "pow_challenge": ch["challenge"],
        "pow_nonce": nonce,
        "pow_signature": ch["signature"],
    }


def _png_bytes(seed_color: tuple[int, int, int], shape: str = "circle") -> bytes:
    img = Image.new("RGB", (224, 224), color=seed_color)
    draw = ImageDraw.Draw(img)
    if shape == "circle":
        draw.ellipse([50, 50, 174, 174], fill=(240, 200, 160))
        draw.ellipse([85, 90, 100, 105], fill=(15, 15, 15))
        draw.ellipse([125, 90, 140, 105], fill=(15, 15, 15))
    else:
        draw.rectangle([20, 20, 204, 110], fill=(30, 80, 180))
        draw.polygon([(30, 200), (112, 40), (194, 200)], fill=(230, 110, 40))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.asyncio
async def test_acid_double_entry_pledge_and_carecard_split(stage4_client) -> None:
    """Verify bounty pledge + sponsor match and CareCard 80/20 split balance DEBIT==CREDIT."""
    client, session_factory = stage4_client
    async with session_factory() as sess:
        pet = await sess.scalar(select(Pet).limit(1))
        bounty = await sess.scalar(
            select(LiftBounty).where(LiftBounty.pet_id == pet.id, LiftBounty.status == "open").limit(1)
        )
        pool = await sess.scalar(
            select(SponsorPool).order_by(SponsorPool.remaining_budget_cents.desc()).limit(1)
        )
        pet_id, bounty_id, pool_id = pet.id, bounty.id, pool.id
        pool_initial = pool.remaining_budget_cents

    pow1 = await _solve_pow(client)
    resp = await client.post(
        "/api/pledges",
        json={
            "idempotency_key": f"idem-bounty-{uuid.uuid4()}",
            "pledge_source": "bounty_donation",
            "pet_id": str(pet_id),
            "bounty_id": str(bounty_id),
            "gross_amount_cents": 1000,
            "donor_alias": "Test Donor",
            "apply_sponsor_match": True,
            "sponsor_pool_id": str(pool_id),
            **pow1,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["is_simulated"] is True
    assert "Simulated Sandbox" in body["disclosure"]
    assert body["simulated_gateway_fee_cents"] == 59  # round(1000 * 0.029) + 30
    assert body["sponsor_match_amount_cents"] == 100
    assert body["net_shelter_payout_cents"] == 1041

    # CareCard $3.00 (300 cents) -> 39 fee, 261 net -> 209 (80%) shelter, 52 platform ops
    pow2 = await _solve_pow(client)
    r_care = await client.post(
        "/api/pledges",
        json={
            "idempotency_key": f"idem-care-{uuid.uuid4()}",
            "pledge_source": "carecard_premium",
            "pet_id": str(pet_id),
            "gross_amount_cents": 300,
            **pow2,
        },
    )
    assert r_care.status_code == 200, r_care.text
    care = r_care.json()
    assert care["simulated_gateway_fee_cents"] == 39
    assert care["net_shelter_payout_cents"] == 209
    assert care["platform_ops_fee_cents"] == 52

    async with session_factory() as sess:
        debits = await sess.scalar(
            select(func.sum(LedgerEntry.amount_cents)).where(LedgerEntry.direction == "DEBIT")
        )
        credits = await sess.scalar(
            select(func.sum(LedgerEntry.amount_cents)).where(LedgerEntry.direction == "CREDIT")
        )
        assert debits == credits == 1400  # 1000 + 100 + 300
        updated_pool = await sess.scalar(select(SponsorPool).where(SponsorPool.id == pool_id))
        assert updated_pool.remaining_budget_cents == pool_initial - 100


@pytest.mark.asyncio
async def test_honeypot_pow_replay_and_idempotency_blocked(stage4_client) -> None:
    """Verify honeypot, invalid PoW, PoW replay, and duplicate idempotency_key blocks."""
    client, session_factory = stage4_client
    async with session_factory() as sess:
        pet = await sess.scalar(select(Pet).limit(1))
        bounty = await sess.scalar(select(LiftBounty).where(LiftBounty.pet_id == pet.id).limit(1))
        pet_id, bounty_id = pet.id, bounty.id

    # 1) Honeypot populated -> 422
    pow1 = await _solve_pow(client)
    r_hp = await client.post(
        "/api/pledges",
        json={
            "idempotency_key": f"idem-hp-{uuid.uuid4()}",
            "pet_id": str(pet_id),
            "bounty_id": str(bounty_id),
            "gross_amount_cents": 500,
            "hp_website": "https://spam-bot.example",
            **pow1,
        },
    )
    assert r_hp.status_code == 422

    # 2) Bad PoW nonce -> 422
    pow2 = await _solve_pow(client)
    r_bad_pow = await client.post(
        "/api/pledges",
        json={
            "idempotency_key": f"idem-pow-{uuid.uuid4()}",
            "pet_id": str(pet_id),
            "bounty_id": str(bounty_id),
            "gross_amount_cents": 500,
            "pow_challenge": pow2["pow_challenge"],
            "pow_nonce": "bad-nonce",
            "pow_signature": "bad-sig",
        },
    )
    assert r_bad_pow.status_code == 422

    # 3) Valid pledge, then replay SAME PoW -> 422 replay_blocked
    pow3 = await _solve_pow(client)
    idem_key = f"idem-valid-{uuid.uuid4()}"
    r_ok = await client.post(
        "/api/pledges",
        json={
            "idempotency_key": idem_key,
            "pet_id": str(pet_id),
            "bounty_id": str(bounty_id),
            "gross_amount_cents": 500,
            **pow3,
        },
    )
    assert r_ok.status_code == 200

    r_pow_replay = await client.post(
        "/api/pledges",
        json={
            "idempotency_key": f"idem-new-{uuid.uuid4()}",
            "pet_id": str(pet_id),
            "bounty_id": str(bounty_id),
            "gross_amount_cents": 500,
            **pow3,
        },
    )
    assert r_pow_replay.status_code == 422

    # 4) Fresh PoW but SAME idempotency_key -> 409 Conflict replay_blocked
    pow4 = await _solve_pow(client)
    r_idem_replay = await client.post(
        "/api/pledges",
        json={
            "idempotency_key": idem_key,
            "pet_id": str(pet_id),
            "bounty_id": str(bounty_id),
            "gross_amount_cents": 500,
            **pow4,
        },
    )
    assert r_idem_replay.status_code == 409

    stats = (await client.get("/api/security/stats")).json()
    assert stats["events_by_type"].get("honeypot_triggered", 0) >= 1
    assert stats["events_by_type"].get("pow_failed", 0) >= 1
    assert stats["events_by_type"].get("replay_blocked", 0) >= 2


@pytest.mark.asyncio
async def test_rate_limit_429_and_sponsor_daily_cap(stage4_client) -> None:
    """Verify sliding-window HTTP 429 rate limit and daily SponsorPool cap enforcement."""
    client, session_factory = stage4_client
    async with session_factory() as sess:
        pet = await sess.scalar(select(Pet).limit(1))
        pool = await sess.scalar(select(SponsorPool).limit(1))
        # Set daily cap to $2.00 (200 cents) so 3rd match from distinct IPs hits cap
        pool.daily_cap_cents = 200
        pool.daily_spent_cents = 0
        pool_id = pool.id
        moments = []
        for i in range(8):
            m = PetMoment(
                matched_pet_id=pet.id,
                pawpularity_score=75.0,
                photo_diagnostics={"Eyes": 1},
                cosine_similarity=0.91,
                share_token=f"tok-cap-{i}",
                client_ip_hash=f"ip-{i}",
                device_fingerprint_hash=f"fp-{i}",
            )
            moments.append(m)
        sess.add_all(moments)
        await sess.commit()

    # 1) Same IP/device hits sliding-window rate limit (>5 requests/60s) -> HTTP 429
    statuses = []
    for i in range(7):
        pw = await _solve_pow(client)
        r = await client.post(
            "/api/share-match",
            headers={"x-forwarded-for": "203.0.113.10", "x-device-fingerprint": "dev-burst"},
            json={
                "idempotency_key": f"idem-burst-{i}",
                "share_token": f"tok-cap-{i}",
                "sponsor_pool_id": str(pool_id),
                **pw,
            },
        )
        statuses.append(r.status_code)
    assert 429 in statuses

    # 2) Distinct IP hits daily cap (2 matches already succeeded -> 200/200 cents spent) -> HTTP 429
    pw_cap = await _solve_pow(client)
    r_cap = await client.post(
        "/api/share-match",
        headers={"x-forwarded-for": "203.0.113.99", "x-device-fingerprint": "dev-fresh"},
        json={
            "idempotency_key": "idem-cap-hit",
            "share_token": "tok-cap-7",
            "sponsor_pool_id": str(pool_id),
            **pw_cap,
        },
    )
    assert r_cap.status_code == 429

    stats = (await client.get("/api/security/stats")).json()
    assert stats["events_by_type"].get("rate_limit_blocked", 0) >= 1
    assert stats["events_by_type"].get("daily_cap_enforced", 0) >= 1


@pytest.mark.asyncio
async def test_rescuer_submit_duplicate_phash_and_tfidf_quarantine(stage4_client) -> None:
    """Verify clean rescuer submit succeeds and pHash/TF-IDF duplicates get quarantined."""
    client, _ = stage4_client

    img_a = _png_bytes((100, 140, 180), shape="circle")
    img_b = _png_bytes((40, 90, 50), shape="polygon")

    unique_desc = (
        "Sweet three-legged brown stray dog rescued behind Taman Megah morning market, "
        "loves gentle belly rubs and quiet afternoon naps."
    )

    # 1) Clean submission -> active + bounties generated
    pw1 = await _solve_pow(client)
    r1 = await client.post(
        "/api/rescuer/submit",
        data={
            "name": "Taman",
            "species": "1",
            "age_months": "18",
            "breed1": "Malaysian Mixed Breed",
            "vaccinated": "2",
            "dewormed": "2",
            "sterilized": "2",
            "health": "2",
            "description": unique_desc,
            **pw1,
        },
        files={"file": ("taman.png", img_a, "image/png")},
    )
    assert r1.status_code == 200, r1.text
    b1 = r1.json()
    assert b1["quarantined"] is False
    assert b1["quarantine_status"] == "active"
    assert len(b1["bounties"]) >= 1

    # 2) Same photo (pHash match) with completely different text -> quarantined_duplicate
    pw2 = await _solve_pow(client)
    r2 = await client.post(
        "/api/rescuer/submit",
        data={
            "name": "TamanDuplicatePhoto",
            "species": "1",
            "age_months": "20",
            "breed1": "Terrier Mix",
            "description": "Completely unrelated short note about a terrier puppy in Penang.",
            **pw2,
        },
        files={"file": ("taman_copy.png", img_a, "image/png")},
    )
    assert r2.status_code == 200, r2.text
    b2 = r2.json()
    assert b2["quarantined"] is True
    assert b2["quarantine_status"] == "quarantined_duplicate"
    assert b2["bounties"] == []

    # 3) Distinct photo (different pHash) with near-identical text (TF-IDF match) -> quarantined
    pw3 = await _solve_pow(client)
    r3 = await client.post(
        "/api/rescuer/submit",
        data={
            "name": "TamanDuplicateText",
            "species": "1",
            "age_months": "18",
            "breed1": "Malaysian Mixed Breed",
            "description": unique_desc + " Needs loving foster home.",
            **pw3,
        },
        files={"file": ("distinct.png", img_b, "image/png")},
    )
    assert r3.status_code == 200, r3.text
    b3 = r3.json()
    assert b3["quarantined"] is True
    assert b3["quarantine_status"] == "quarantined_duplicate"
    assert b3["bounties"] == []

    stats = (await client.get("/api/security/stats")).json()
    assert stats["quarantined_pets_count"] == 2
    assert stats["events_by_type"].get("duplicate_phash_quarantined", 0) >= 1
    assert stats["events_by_type"].get("duplicate_tfidf_quarantined", 0) >= 1
