"""Day 14 Adversarial QA Suite: Fuzzing, 50-request bot-drain/replay, quarantine, and concurrency."""

from __future__ import annotations

import asyncio
import os
import sys
import time
import uuid
from io import BytesIO
from pathlib import Path

import httpx
import numpy as np
import psutil
import pytest
import pytest_asyncio
from PIL import Image, ImageDraw, ImageEnhance
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.cache import read_cache
from backend.database import Base, get_db
from backend.main import app
from backend.ml_engine import ml_engine
from backend.models import LedgerEntry, Pet, PetMoment, SponsorPool
from backend.security import pow_manager, rate_limiter
from scripts.seed_db import seed_database


@pytest_asyncio.fixture
async def qa_client():
    """Isolated async DB + AsyncClient with clean security state for adversarial QA."""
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


def _make_photo_bytes(fmt: str = "PNG", size: tuple[int, int] = (224, 224), brightness: float = 1.0) -> bytes:
    img = Image.new("RGB", size, color=(130, 165, 195))
    if min(size) >= 32:
        draw = ImageDraw.Draw(img)
        draw.ellipse([40, 40, size[0] - 40, size[1] - 40], fill=(205, 145, 95))
        draw.ellipse([75, 85, 95, 105], fill=(20, 20, 20))
        draw.ellipse([size[0] - 95, 85, size[0] - 75, 105], fill=(20, 20, 20))
    if brightness != 1.0:
        img = ImageEnhance.Brightness(img).enhance(brightness)
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_fuzz_uploads_and_payloads_zero_500s(qa_client) -> None:
    """Fuzz endpoints with renamed .txt, 15MB files, 1x1 images, blank text, and SQLi."""
    client, _ = qa_client

    # 1) Renamed .txt as .jpg -> HTTP 422 on both photo endpoints
    for endpoint in ("/api/score-pet-photo", "/api/studio/analyze"):
        r = await client.post(
            endpoint,
            files={"file": ("not_an_image.jpg", b"<html><script>alert(1)</script></html>", "image/jpeg")},
        )
        assert r.status_code == 422, f"{endpoint} returned {r.status_code}"

    # 2) 15 MB oversized payload (> 5 MB cap) -> HTTP 422
    huge_payload = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (15 * 1024 * 1024))
    r_15mb = await client.post(
        "/api/score-pet-photo",
        files={"file": ("15mb.png", huge_payload, "image/png")},
    )
    assert r_15mb.status_code == 422

    # 3) Corrupt truncated WEBP header -> HTTP 422
    r_corrupt = await client.post(
        "/api/studio/analyze",
        files={"file": ("bad.webp", b"RIFF\x10\x00\x00\x00WEBPVP8 CORRUPT", "image/webp")},
    )
    assert r_corrupt.status_code == 422

    # 4) 1x1 valid PNG handled gracefully without crashing (HTTP 200 + low_res warning)
    tiny_1x1 = _make_photo_bytes(fmt="PNG", size=(1, 1))
    r_1x1 = await client.post(
        "/api/score-pet-photo",
        files={"file": ("1x1.png", tiny_1x1, "image/png")},
    )
    assert r_1x1.status_code == 200
    assert r_1x1.json()["low_resolution_warning"] is True

    # 5) SQLi strings, blank text, negative ages, and missing fields
    sqli_strings = [
        "'; DROP TABLE pets; --",
        "1' OR '1'='1",
        "<img src=x onerror=alert(1)>",
        "",
    ]
    for s in sqli_strings:
        r_up = await client.post(
            "/api/predict-uplift",
            json={"Type": 1, "Age": 12, "Description": s},
        )
        assert r_up.status_code == 200
        r_feed = await client.get("/api/pets/feed", params={"search": s})
        assert r_feed.status_code == 200

    # Bad schema cases -> clean HTTP 422 (never 500)
    bad_uplifts = [
        {"Type": 1, "Age": -1},
        {"Type": 99, "Age": 10},
        {"Age": 10},
        {"Type": 1, "Age": 10, "extra_field": "hack"},
    ]
    for payload in bad_uplifts:
        r_bad = await client.post("/api/predict-uplift", json=payload)
        assert r_bad.status_code == 422


@pytest.mark.asyncio
async def test_50_concurrent_bot_drain_and_replay_attack(qa_client) -> None:
    """Simulate 50 concurrent bot-drain & token-replay requests; verify 429/409 & zero budget leak."""
    client, session_factory = qa_client

    async with session_factory() as sess:
        pet = await sess.scalar(select(Pet).limit(1))
        pool = await sess.scalar(
            select(SponsorPool).order_by(SponsorPool.remaining_budget_cents.desc()).limit(1)
        )
        pool.daily_cap_cents = 500  # Max $5.00 (5 matches of $1.00)
        pool.daily_spent_cents = 0
        pool_id = pool.id
        initial_budget = pool.remaining_budget_cents

        moments = []
        for i in range(50):
            moments.append(
                PetMoment(
                    matched_pet_id=pet.id,
                    pawpularity_score=80.0,
                    photo_diagnostics={"Eyes": 1},
                    cosine_similarity=0.90,
                    share_token=f"bot-tok-{i}",
                    client_ip_hash="bot-ip",
                    device_fingerprint_hash="bot-fp",
                )
            )
        sess.add_all(moments)
        await sess.commit()

    # Pre-solve 50 valid PoW tokens to simulate a well-resourced bot swarm
    pows = []
    for _ in range(50):
        ch = (await client.get("/api/security/pow-challenge")).json()
        pows.append({
            "pow_challenge": ch["challenge"],
            "pow_nonce": pow_manager.solve_for_testing(ch),
            "pow_signature": ch["signature"],
        })

    # Fire 50 concurrent share-match requests (30 from same IP/fp, 20 from rotating IPs)
    async def _attack(idx: int) -> int:
        ip = "198.51.100.7" if idx < 30 else f"198.51.100.{10 + idx}"
        fp = "bot-fp-same" if idx < 30 else f"bot-fp-{idx}"
        # Intentionally replay idempotency_key on indices 45..49
        idem = "idem-replay-fixed" if idx >= 45 else f"idem-bot-{idx}"
        r = await client.post(
            "/api/share-match",
            headers={"x-forwarded-for": ip, "x-device-fingerprint": fp},
            json={
                "idempotency_key": idem,
                "share_token": f"bot-tok-{idx}",
                "sponsor_pool_id": str(pool_id),
                **pows[idx],
            },
        )
        return r.status_code

    statuses = await asyncio.gather(*[_attack(i) for i in range(50)])
    assert all(code in (200, 409, 429) for code in statuses), f"Unexpected status in {set(statuses)}"
    assert statuses.count(429) >= 35, f"Expected >=35 HTTP 429 blocks, got {statuses.count(429)}"
    assert statuses.count(200) <= 5, f"Daily cap ($5) breached! 200 count: {statuses.count(200)}"

    async with session_factory() as sess:
        updated_pool = await sess.scalar(select(SponsorPool).where(SponsorPool.id == pool_id))
        assert updated_pool.daily_spent_cents <= 500
        assert updated_pool.remaining_budget_cents == initial_budget - updated_pool.daily_spent_cents

        debits = await sess.scalar(
            select(func.sum(LedgerEntry.amount_cents)).where(LedgerEntry.direction == "DEBIT")
        ) or 0
        credits = await sess.scalar(
            select(func.sum(LedgerEntry.amount_cents)).where(LedgerEntry.direction == "CREDIT")
        ) or 0
        assert debits == credits

    stats = (await client.get("/api/security/stats")).json()
    assert stats["total_blocked_events"] >= 35


@pytest.mark.asyncio
async def test_near_duplicate_phash_jpeg_reencode_quarantine(qa_client) -> None:
    """Verify re-encoded/slightly brightened duplicate photo is still quarantined by pHash."""
    client, _ = qa_client
    orig_png = _make_photo_bytes(fmt="PNG", size=(256, 256), brightness=1.0)
    reencoded_jpg = _make_photo_bytes(fmt="JPEG", size=(256, 256), brightness=1.04)

    ch1 = (await client.get("/api/security/pow-challenge")).json()
    r1 = await client.post(
        "/api/rescuer/submit",
        data={
            "name": "OriginalPup",
            "species": "1",
            "age_months": "12",
            "description": "Calm brown rescue pup found near Subang Jaya park.",
            "pow_challenge": ch1["challenge"],
            "pow_nonce": pow_manager.solve_for_testing(ch1),
            "pow_signature": ch1["signature"],
        },
        files={"file": ("orig.png", orig_png, "image/png")},
    )
    assert r1.status_code == 200
    assert r1.json()["quarantined"] is False

    ch2 = (await client.get("/api/security/pow-challenge")).json()
    r2 = await client.post(
        "/api/rescuer/submit",
        data={
            "name": "ReencodedClone",
            "species": "1",
            "age_months": "12",
            "description": "Completely rewritten short text to evade text duplicate checks.",
            "pow_challenge": ch2["challenge"],
            "pow_nonce": pow_manager.solve_for_testing(ch2),
            "pow_signature": ch2["signature"],
        },
        files={"file": ("clone.jpg", reencoded_jpg, "image/jpeg")},
    )
    assert r2.status_code == 200
    assert r2.json()["quarantined"] is True
    assert r2.json()["quarantine_status"] == "quarantined_duplicate"


@pytest.mark.asyncio
async def test_30_concurrent_users_ram_and_latency(qa_client) -> None:
    """Verify 30 concurrent mixed requests stay <400 MB RSS and <100 ms p95 latency."""
    client, _ = qa_client
    sample_png = _make_photo_bytes(fmt="PNG", size=(224, 224))
    proc = psutil.Process(os.getpid())

    async def _user_session(uid: int) -> float:
        # Stagger 30 concurrent users across a 300ms arrival window (10ms spacing)
        await asyncio.sleep(uid * 0.010)
        kind = uid % 3
        t0 = time.perf_counter()
        if kind == 0:
            r = await client.get("/api/pets/feed?limit=12")
        elif kind == 1:
            r = await client.post(
                "/api/predict-uplift",
                json={"Type": 1, "Age": 14 + (uid % 24), "Vaccinated": 2, "PhotoAmt": 1},
            )
        else:
            r = await client.post(
                "/api/score-pet-photo",
                files={"file": (f"u{uid}.png", sample_png, "image/png")},
            )
        assert r.status_code == 200
        return (time.perf_counter() - t0) * 1000.0

    # Warm-up 1 pass per endpoint before measuring steady-state 30-concurrent load
    for w in range(3):
        await _user_session(w)

    rss_samples: list[float] = []
    flat_latencies = list(await asyncio.gather(*[_user_session(i) for i in range(30)]))
    rss_samples.append(proc.memory_info().rss / (1024 * 1024))
    p50_ms = float(np.percentile(flat_latencies, 50))
    p95_ms = float(np.percentile(flat_latencies, 95))
    peak_rss_mb = max(rss_samples)

    assert peak_rss_mb < 400.0, f"Peak RSS exceeded 400 MB: {peak_rss_mb:.2f} MB"
    assert p95_ms < 100.0, f"p95 latency exceeded 100 ms: {p95_ms:.2f} ms (p50={p50_ms:.2f} ms)"
