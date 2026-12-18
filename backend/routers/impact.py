"""Stage 7 API router: CareCard annual vet budget estimator & live /impact telemetry."""

from __future__ import annotations

import json
import os
from pathlib import Path

import psutil
from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.cache import read_cache
from backend.config import get_settings
from backend.database import get_db
from backend.models import (
    AbuseAuditLog,
    LedgerEntry,
    LiftBounty,
    Pet,
    Pledge,
    Shelter,
    SponsorPool,
)
from backend.schemas import (
    CareCardBudgetLineItem,
    CareCardEstimateRequest,
    CareCardEstimateResponse,
    ImpactTelemetryResponse,
    RecentLedgerItem,
    SponsorPoolStatus,
)

router = APIRouter(prefix="/api", tags=["impact"])

VISION_METRICS_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "vision_metrics.json"
)


def _read_vision_p50_ms() -> float:
    try:
        data = json.loads(VISION_METRICS_PATH.read_text(encoding="utf-8"))
        return float(data.get("single_image_p50_ms", 8.6))
    except Exception:
        return 8.6


@router.post("/carecard/estimate", response_model=CareCardEstimateResponse)
async def estimate_carecard_budget(
    payload: CareCardEstimateRequest,
) -> CareCardEstimateResponse:
    """Estimate itemized annual care & vet budget by species, maturity size, and age."""
    is_dog = payload.species == 1
    species_label = "Dog" if is_dog else "Cat"

    if payload.age_months < 12:
        life_stage = "Puppy / Kitten (<1 yr)"
        stage_vet_mult = 1.25
    elif payload.age_months >= 84:
        life_stage = "Senior (7+ yrs)"
        stage_vet_mult = 1.45
    else:
        life_stage = "Adult (1–7 yrs)"
        stage_vet_mult = 1.0

    size_mult = 1.0 + 0.22 * (payload.maturity_size - 1) if is_dog else 1.0
    breed_lower = payload.breed.lower()
    purebred_mult = 1.12 if ("mix" not in breed_lower and "domestic" not in breed_lower) else 1.0

    preventive_usd = round((110.0 if is_dog else 85.0) * stage_vet_mult, 2)
    parasite_usd = round((80.0 if is_dog else 60.0) * size_mult, 2)
    nutrition_usd = round((280.0 if is_dog else 210.0) * size_mult, 2)
    emergency_usd = round((210.0 if is_dog else 160.0) * stage_vet_mult * purebred_mult, 2)

    line_items = [
        CareCardBudgetLineItem(
            category="Preventive Vet Checkups & Core Boosters",
            annual_usd=preventive_usd,
            notes=f"Annual wellness exams & boosters tailored for {life_stage.lower()}.",
        ),
        CareCardBudgetLineItem(
            category="Deworming, Tick & Flea Protection",
            annual_usd=parasite_usd,
            notes="Year-round tropical parasite prophylaxis.",
        ),
        CareCardBudgetLineItem(
            category="Balanced Nutrition & Basic Supplies",
            annual_usd=nutrition_usd,
            notes=f"Scaled for {species_label.lower()} size tier {payload.maturity_size}.",
        ),
        CareCardBudgetLineItem(
            category="Emergency Vet & Diagnostics Reserve",
            annual_usd=emergency_usd,
            notes="Recommended annual contingency fund for acute illness or injury.",
        ),
    ]

    if payload.vaccinated != 1:
        line_items.append(
            CareCardBudgetLineItem(
                category="Initial Core Vaccination Series (Year 1 Catch-Up)",
                annual_usd=45.0,
                notes="One-time catch-up series because vaccination is currently incomplete.",
            )
        )
    if payload.sterilized != 1 and payload.age_months >= 6:
        line_items.append(
            CareCardBudgetLineItem(
                category="Pre-Adoption / Year-1 Spay or Neuter",
                annual_usd=85.0 if is_dog else 60.0,
                notes="Reduces long-term reproductive health risks and improves placement odds.",
            )
        )

    total_annual = round(sum(item.annual_usd for item in line_items), 2)
    monthly_avg = round(total_annual / 12.0, 2)
    senior_note = (
        "Senior pets (7+ years) benefit from twice-yearly blood panels and dental checks."
        if payload.age_months >= 84
        else "Keeping preventive vaccines and parasite protection current minimizes surprise vet bills."
    )

    return CareCardEstimateResponse(
        species_label=species_label,
        life_stage=life_stage,
        total_annual_usd=total_annual,
        monthly_avg_usd=monthly_avg,
        line_items=line_items,
        senior_risk_note=senior_note,
    )


@router.get("/impact/telemetry", response_model=ImpactTelemetryResponse)
async def get_impact_telemetry(
    db: AsyncSession = Depends(get_db),
) -> ImpactTelemetryResponse:
    """Return live double-entry financial totals, anti-abuse counts, and cost/1k MAU."""
    cached = read_cache.get("impact:telemetry")
    if cached is not None:
        return cached

    settings = get_settings()

    pledge_agg = (
        await db.execute(
            select(
                func.count(Pledge.id),
                func.coalesce(func.sum(Pledge.gross_amount_cents), 0),
                func.coalesce(func.sum(Pledge.simulated_gateway_fee_cents), 0),
                func.coalesce(func.sum(Pledge.platform_ops_fee_cents), 0),
                func.coalesce(func.sum(Pledge.sponsor_match_amount_cents), 0),
                func.coalesce(func.sum(Pledge.net_shelter_payout_cents), 0),
            )
        )
    ).one()

    debit_sum = int(
        (
            await db.scalar(
                select(func.coalesce(func.sum(LedgerEntry.amount_cents), 0)).where(
                    LedgerEntry.direction == "DEBIT"
                )
            )
        )
        or 0
    )
    credit_sum = int(
        (
            await db.scalar(
                select(func.coalesce(func.sum(LedgerEntry.amount_cents), 0)).where(
                    LedgerEntry.direction == "CREDIT"
                )
            )
        )
        or 0
    )

    active_pets = int(
        (await db.scalar(select(func.count(Pet.id)).where(Pet.quarantine_status == "active")))
        or 0
    )
    quarantined_pets = int(
        (
            await db.scalar(
                select(func.count(Pet.id)).where(
                    Pet.quarantine_status.in_(["quarantined_duplicate", "flagged_abuse"])
                )
            )
        )
        or 0
    )
    open_bounties = int(
        (await db.scalar(select(func.count(LiftBounty.id)).where(LiftBounty.status == "open")))
        or 0
    )
    funded_bounties = int(
        (await db.scalar(select(func.count(LiftBounty.id)).where(LiftBounty.status == "funded")))
        or 0
    )

    abuse_rows = (
        await db.execute(
            select(AbuseAuditLog.event_type, func.count(AbuseAuditLog.id)).group_by(
                AbuseAuditLog.event_type
            )
        )
    ).all()
    abuse_by_type = {etype: int(cnt) for etype, cnt in abuse_rows}

    pools = (
        await db.scalars(select(SponsorPool).order_by(SponsorPool.sponsor_name.asc()))
    ).all()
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

    recent_rows = (
        await db.execute(
            select(Pledge, Pet.name, Shelter.name)
            .join(Pet, Pledge.pet_id == Pet.id)
            .join(Shelter, Pledge.shelter_id == Shelter.id)
            .order_by(Pledge.created_at.desc())
            .limit(12)
        )
    ).all()
    recent_pledges = [
        RecentLedgerItem(
            receipt_code=pledge.receipt_code,
            pledge_source=pledge.pledge_source,
            pet_name=pet_name,
            shelter_name=shelter_name,
            gross_amount_cents=pledge.gross_amount_cents,
            simulated_gateway_fee_cents=pledge.simulated_gateway_fee_cents,
            platform_ops_fee_cents=pledge.platform_ops_fee_cents,
            sponsor_match_amount_cents=pledge.sponsor_match_amount_cents,
            net_shelter_payout_cents=pledge.net_shelter_payout_cents,
            created_at=pledge.created_at.isoformat() if pledge.created_at else "",
            is_simulated=pledge.is_simulated,
        )
        for pledge, pet_name, shelter_name in recent_rows
    ]

    rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    monthly_hosting_usd = 3.19  # Fly.io shared-cpu-1x 512MB ($3.19/mo) + Neon Free ($0.00/mo)
    monthly_ai_api_usd = 0.0    # Zero runtime LLM/Vision API calls + $0 Canvas cards

    resp = ImpactTelemetryResponse(
        total_pledges_count=int(pledge_agg[0]),
        total_gross_cents=int(pledge_agg[1]),
        total_gateway_fees_cents=int(pledge_agg[2]),
        total_platform_ops_cents=int(pledge_agg[3]),
        total_sponsor_matches_cents=int(pledge_agg[4]),
        total_net_shelter_payout_cents=int(pledge_agg[5]),
        ledger_debit_sum_cents=debit_sum,
        ledger_credit_sum_cents=credit_sum,
        ledger_balanced=(debit_sum == credit_sum),
        active_pets_count=active_pets,
        quarantined_pets_count=quarantined_pets,
        open_bounties_count=open_bounties,
        funded_bounties_count=funded_bounties,
        abuse_events_total=sum(abuse_by_type.values()),
        abuse_events_by_type=abuse_by_type,
        sponsor_pools=pool_statuses,
        recent_pledges=recent_pledges,
        memory_rss_mb=rss_mb,
        memory_ceiling_mb=settings.max_ram_mb,
        cpu_vision_p50_ms=_read_vision_p50_ms(),
        monthly_hosting_cost_usd=monthly_hosting_usd,
        monthly_ai_api_cost_usd=monthly_ai_api_usd,
        cost_per_1000_mau_usd=monthly_hosting_usd,
    )
    read_cache.set("impact:telemetry", resp)
    return resp
