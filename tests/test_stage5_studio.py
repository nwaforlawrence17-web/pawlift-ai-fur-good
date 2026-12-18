"""Stage 5 tests: /studio page, static assets, /api/studio/analyze, and share/bounty funnel."""

import sys
import uuid
from io import BytesIO
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
from PIL import Image, ImageDraw
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.database import Base, get_db
from backend.main import app
from backend.ml_engine import ml_engine
from backend.models import PetMoment
from backend.security import pow_manager, rate_limiter
from scripts.seed_db import seed_database


@pytest_asyncio.fixture
async def studio_client():
    """Isolated async SQLite DB + AsyncClient for Stage 5 /studio flow tests."""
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


def _sample_pet_jpeg() -> bytes:
    img = Image.new("RGB", (240, 240), color=(235, 225, 200))
    draw = ImageDraw.Draw(img)
    draw.ellipse([50, 50, 190, 190], fill=(175, 115, 70))
    draw.ellipse([90, 95, 108, 113], fill=(20, 20, 20))
    draw.ellipse([132, 95, 150, 113], fill=(20, 20, 20))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.mark.asyncio
async def test_studio_page_and_static_assets_serve_200(studio_client) -> None:
    """Verify GET /studio and static JS/seed portraits render cleanly with sandbox badges."""
    client, _ = studio_client
    r_page = await client.get("/studio")
    assert r_page.status_code == 200
    html = r_page.text
    assert "Simulated Sandbox (No Real Charge)" in html
    assert "Dark Neon" in html
    assert "collector-card.js" in html
    assert "pawlift-pow.js" in html
    assert "<canvas" in html

    for asset_path in (
        "/static/js/pawlift-pow.js",
        "/static/js/collector-card.js",
        "/static/seed/dog-01.jpg",
        "/static/seed/cat-01.jpg",
    ):
        r_asset = await client.get(asset_path)
        assert r_asset.status_code == 200, f"Missing static asset: {asset_path}"


@pytest.mark.asyncio
async def test_studio_analyze_to_share_match_and_bounty_checkout(studio_client) -> None:
    """Verify full /studio funnel: upload -> PetMoment -> $1 share match -> bounty pledge."""
    client, session_factory = studio_client
    jpg = _sample_pet_jpeg()

    # 1) Upload photo to /api/studio/analyze
    r_analyze = await client.post(
        "/api/studio/analyze",
        data={"pet_name": "Kopi", "species_filter": "2"},
        files={"file": ("kopi.jpg", jpg, "image/jpeg")},
    )
    assert r_analyze.status_code == 200, r_analyze.text
    body = r_analyze.json()
    assert body["pet_name"] == "Kopi"
    assert body["is_simulated"] is True
    assert 0.0 <= body["pawpularity_display"] <= 100.0
    assert len(body["composition_flags"]) == 12
    assert body["shelter_twin"]["species"] == 2
    assert body["shelter_twin"]["top_bounty"] is not None

    share_token = body["share_token"]
    twin_pet_id = body["shelter_twin"]["pet_id"]
    bounty_id = body["shelter_twin"]["top_bounty"]["id"]

    # Confirm PetMoment persisted
    async with session_factory() as sess:
        moment = await sess.scalar(
            select(PetMoment).where(PetMoment.share_token == share_token)
        )
        assert moment is not None
        assert moment.share_match_claimed is False

    # 2) Trigger 1-click verified share match
    ch1 = (await client.get("/api/security/pow-challenge")).json()
    r_match = await client.post(
        "/api/share-match",
        json={
            "idempotency_key": f"idem-share-{uuid.uuid4()}",
            "share_token": share_token,
            "pow_challenge": ch1["challenge"],
            "pow_nonce": pow_manager.solve_for_testing(ch1),
            "pow_signature": ch1["signature"],
        },
    )
    assert r_match.status_code == 200, r_match.text
    match_receipt = r_match.json()
    assert match_receipt["sponsor_match_amount_cents"] == 100
    assert match_receipt["net_shelter_payout_cents"] == 100
    assert "Simulated Sandbox" in match_receipt["disclosure"]

    # 3) Fund Twin's Lift Bounty (if still open after $1 match)
    if match_receipt["bounty_status"] == "open":
        ch2 = (await client.get("/api/security/pow-challenge")).json()
        r_pledge = await client.post(
            "/api/pledges",
            json={
                "idempotency_key": f"idem-bounty-{uuid.uuid4()}",
                "pledge_source": "bounty_donation",
                "pet_id": twin_pet_id,
                "bounty_id": bounty_id,
                "gross_amount_cents": 500,
                "donor_alias": "Kopi Owner",
                "apply_sponsor_match": False,
                "pow_challenge": ch2["challenge"],
                "pow_nonce": pow_manager.solve_for_testing(ch2),
                "pow_signature": ch2["signature"],
            },
        )
        assert r_pledge.status_code == 200, r_pledge.text
        pledge_receipt = r_pledge.json()
        assert pledge_receipt["simulated_gateway_fee_cents"] == 45  # round(500*0.029)+30
        assert pledge_receipt["net_shelter_payout_cents"] == 455

    # 4) Invalid species_filter -> clean HTTP 422
    r_bad = await client.post(
        "/api/studio/analyze",
        data={"pet_name": "BadFilter", "species_filter": "99"},
        files={"file": ("kopi.jpg", jpg, "image/jpeg")},
    )
    assert r_bad.status_code == 422
