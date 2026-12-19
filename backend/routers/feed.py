"""Stage 6 API router: Lift-per-dollar Uplift Feed & 1-line Embeddable Widget data."""

from __future__ import annotations

import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.cache import read_cache
from backend.database import get_db
from backend.models import LiftBounty, Pet, Shelter
from backend.schemas import (
    FeedBountyItem,
    FeedPetItem,
    FeedResponse,
    WidgetPetResponse,
)

router = APIRouter(prefix="/api", tags=["feed"])


def _bounty_to_schema(b: LiftBounty) -> FeedBountyItem:
    return FeedBountyItem(
        id=str(b.id),
        bounty_type=b.bounty_type,
        title=b.title,
        explanation_text=b.explanation_text,
        target_amount_cents=b.target_amount_cents,
        funded_amount_cents=b.funded_amount_cents,
        predicted_prob_before=b.predicted_prob_before,
        predicted_prob_after=b.predicted_prob_after,
        delta_prob=b.delta_prob,
        lift_per_dollar=b.lift_per_dollar,
        status=b.status,
    )


@router.get("/pets/feed", response_model=FeedResponse)
async def get_uplift_feed(
    category: Literal["all", "invisible_gem", "medical_urgent", "longest_waiting"] = "all",
    species: int | None = Query(default=None, ge=1, le=2),
    search: str | None = Query(default=None, max_length=80),
    limit: int = Query(default=24, ge=1, le=60),
    db: AsyncSession = Depends(get_db),
) -> FeedResponse:
    """Return active shelter pets ranked by highest counterfactual lift-per-dollar."""
    cache_key = f"feed:{category}:{species}:{search or ''}:{limit}"
    cached = read_cache.get(cache_key)
    if cached is not None:
        return cached

    stmt = (
        select(Pet)
        .options(selectinload(Pet.shelter), selectinload(Pet.lift_bounties))
        .where(Pet.quarantine_status == "active")
    )
    if category != "all":
        stmt = stmt.where(Pet.category_tag == category)
    if species is not None:
        stmt = stmt.where(Pet.species == species)
    if search and search.strip():
        raw_term = search.strip()
        term = f"%{raw_term}%"
        try:
            parsed_uuid = uuid.UUID(raw_term)
            stmt = stmt.where(Pet.id == parsed_uuid)
        except ValueError:
            stmt = stmt.where(
                Pet.name.ilike(term)
                | Pet.breed1.ilike(term)
                | Pet.description.ilike(term)
                | Pet.external_pet_id.ilike(term)
            )

    pets = (await db.scalars(stmt)).all()
    total_active = (
        await db.scalar(select(func.count(Pet.id)).where(Pet.quarantine_status == "active"))
        or 0
    )
    total_open_bounties = (
        await db.scalar(select(func.count(LiftBounty.id)).where(LiftBounty.status == "open"))
        or 0
    )

    items: list[FeedPetItem] = []
    for pet in pets:
        sorted_bounties = sorted(
            pet.lift_bounties,
            key=lambda b: (b.status == "open", b.lift_per_dollar),
            reverse=True,
        )
        open_bounties = [b for b in sorted_bounties if b.status == "open"]
        best_lpd = max((b.lift_per_dollar for b in open_bounties), default=0.0)
        items.append(
            FeedPetItem(
                id=str(pet.id),
                external_pet_id=pet.external_pet_id,
                name=pet.name,
                species=pet.species,
                breed1=pet.breed1,
                age_months=pet.age_months,
                color1=pet.color1,
                shelter_id=str(pet.shelter_id),
                shelter_name=pet.shelter.name if pet.shelter else "Partner Shelter",
                city=pet.shelter.city if pet.shelter else "Petaling Jaya",
                state=pet.shelter.state if pet.shelter else "Selangor",
                photo_url=pet.photo_url,
                description=pet.description,
                days_waiting=pet.days_waiting,
                category_tag=pet.category_tag,
                pawpularity_score=pet.pawpularity_score,
                baseline_adoption_prob=pet.baseline_adoption_prob,
                projected_adoption_prob=pet.projected_adoption_prob,
                best_lift_per_dollar=round(best_lpd, 4),
                bounties=[_bounty_to_schema(b) for b in sorted_bounties],
            )
        )

    items.sort(key=lambda item: (item.best_lift_per_dollar, item.days_waiting), reverse=True)
    resp = FeedResponse(
        items=items[:limit],
        total_active_pets=int(total_active),
        total_open_bounties=int(total_open_bounties),
    )
    read_cache.set(cache_key, resp)
    return resp


@router.get("/widget/pet/{pet_ref}", response_model=WidgetPetResponse)
async def get_widget_pet(
    pet_ref: str,
    db: AsyncSession = Depends(get_db),
) -> WidgetPetResponse:
    """Resolve an active pet by UUID or external_pet_id for the 1-line embeddable widget."""
    stmt = (
        select(Pet)
        .options(selectinload(Pet.shelter), selectinload(Pet.lift_bounties))
        .where(Pet.quarantine_status == "active")
    )
    try:
        parsed_uuid = uuid.UUID(pet_ref)
        stmt = stmt.where(Pet.id == parsed_uuid)
    except ValueError:
        stmt = stmt.where(Pet.external_pet_id == pet_ref)

    pet = await db.scalar(stmt)
    if pet is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Active pet '{pet_ref}' not found.",
        )

    ranked_bounties = sorted(
        pet.lift_bounties,
        key=lambda b: (b.status == "open", b.lift_per_dollar),
        reverse=True,
    )
    top_bounty = _bounty_to_schema(ranked_bounties[0]) if ranked_bounties else None

    return WidgetPetResponse(
        pet_id=str(pet.id),
        external_pet_id=pet.external_pet_id,
        name=pet.name,
        species=pet.species,
        breed1=pet.breed1,
        age_months=pet.age_months,
        shelter_name=pet.shelter.name if pet.shelter else "Partner Shelter",
        city=pet.shelter.city if pet.shelter else "Petaling Jaya",
        state=pet.shelter.state if pet.shelter else "Selangor",
        photo_url=pet.photo_url,
        pawpularity_score=pet.pawpularity_score,
        baseline_adoption_prob=pet.baseline_adoption_prob,
        projected_adoption_prob=pet.projected_adoption_prob,
        top_bounty=top_bounty,
    )
