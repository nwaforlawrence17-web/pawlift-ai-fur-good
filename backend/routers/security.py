"""Security & anti-abuse telemetry endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database import get_db
from backend.models import AbuseAuditLog, Pet, SponsorPool
from backend.schemas import (
    PowChallengeResponse,
    SecurityStatsResponse,
    SponsorPoolStatus,
)
from backend.security import DEFAULT_POW_DIFFICULTY_BITS, pow_manager

router = APIRouter(prefix="/api/security", tags=["security"])


@router.get("/pow-challenge", response_model=PowChallengeResponse)
async def get_pow_challenge(
    difficulty_bits: int = Query(default=DEFAULT_POW_DIFFICULTY_BITS, ge=DEFAULT_POW_DIFFICULTY_BITS, le=18),
) -> PowChallengeResponse:
    """Issue an HMAC-signed hashcash proof-of-work challenge for browser clients."""
    payload = pow_manager.issue_challenge(difficulty_bits=difficulty_bits)
    return PowChallengeResponse(**payload)


@router.get("/stats", response_model=SecurityStatsResponse)
async def get_security_stats(
    db: AsyncSession = Depends(get_db),
) -> SecurityStatsResponse:
    """Return live anti-abuse telemetry, quarantine counts, and sponsor pool caps."""
    grouped_rows = (
        await db.execute(
            select(AbuseAuditLog.event_type, func.count(AbuseAuditLog.id)).group_by(
                AbuseAuditLog.event_type
            )
        )
    ).all()
    events_by_type = {event_type: int(cnt) for event_type, cnt in grouped_rows}
    total_blocked = sum(events_by_type.values())

    quarantined_count = (
        await db.scalar(
            select(func.count(Pet.id)).where(
                Pet.quarantine_status.in_(["quarantined_duplicate", "flagged_abuse"])
            )
        )
        or 0
    )
    active_count = (
        await db.scalar(
            select(func.count(Pet.id)).where(Pet.quarantine_status == "active")
        )
        or 0
    )

    pools = (await db.scalars(select(SponsorPool).order_by(SponsorPool.sponsor_name.asc()))).all()
    pool_statuses = [
        SponsorPoolStatus(
            id=str(p.id),
            sponsor_name=p.sponsor_name,
            campaign_title=p.campaign_title,
            total_budget_cents=int(p.total_budget_cents),
            remaining_budget_cents=int(p.remaining_budget_cents),
            daily_cap_cents=int(p.daily_cap_cents),
            daily_spent_cents=int(p.daily_spent_cents),
            is_active=bool(p.is_active),
            is_simulated=bool(p.is_simulated),
        )
        for p in pools
    ]

    return SecurityStatsResponse(
        total_blocked_events=total_blocked,
        events_by_type=events_by_type,
        quarantined_pets_count=int(quarantined_count),
        active_pets_count=int(active_count),
        sponsor_pools=pool_statuses,
    )
