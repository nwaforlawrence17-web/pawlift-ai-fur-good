"""Stage 5 /studio API router: photo scoring, PetMoment persistence & Shelter Twin reveal."""

from __future__ import annotations

import secrets

import anyio
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import get_settings
from backend.database import get_db
from backend.ml_engine import ml_engine
from backend.models import LiftBounty, Pet, PetMoment, Shelter, SponsorPool
from backend.schemas import (
    StudioAnalyzeResponse,
    StudioBountySummary,
    StudioTwinProfile,
)
from backend.security import extract_client_hashes, log_abuse_event, rate_limiter
from backend.validators import read_bounded_upload, validate_and_decode_image

router = APIRouter(prefix="/api/studio", tags=["studio"])


def _parse_species_filter(raw: str | None) -> int | None:
    if raw is None or not raw.strip():
        return None
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="species_filter must be 1 (Dog), 2 (Cat), or empty.",
        ) from exc
    if val not in (1, 2):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="species_filter must be 1 (Dog) or 2 (Cat).",
        )
    return val


@router.post("/analyze", response_model=StudioAnalyzeResponse)
async def analyze_studio_photo(
    request: Request,
    file: UploadFile = File(...),
    pet_name: str = Form(default="My Pet", max_length=60),
    species_filter: str | None = Form(default=None),
    db: AsyncSession = Depends(get_db),
) -> StudioAnalyzeResponse:
    """Score a pet owner's photo, create a PetMoment, and reveal the closest Shelter Twin."""
    settings = get_settings()
    ip_hash, fp_hash = extract_client_hashes(request)
    allowed, retry_after = rate_limiter.check_and_record(
        scope="studio_analyze",
        identities=[ip_hash, fp_hash],
        max_requests=30,
        window_seconds=60,
    )
    if not allowed:
        await log_abuse_event(
            db,
            event_type="rate_limit_blocked",
            endpoint="/api/studio/analyze",
            client_ip_hash=ip_hash,
            device_fingerprint_hash=fp_hash,
            severity="medium",
            details={"scope": "studio_analyze", "retry_after_seconds": retry_after},
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many photo analyses. Retry after {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )

    parsed_species = _parse_species_filter(species_filter)
    raw_bytes = await read_bounded_upload(file, max_bytes=settings.max_upload_bytes)
    rgb_image, mime_type, _phash = await anyio.to_thread.run_sync(
        validate_and_decode_image, raw_bytes
    )

    try:
        vision = await ml_engine.score_pet_photo_async(
            image=rgb_image,
            top_k=3,
            species_filter=parsed_species,
        )
    finally:
        rgb_image.close()

    top_twin = vision["shelter_twins"][0] if vision["shelter_twins"] else None
    matched_pet: Pet | None = None
    if top_twin and top_twin.get("external_pet_id"):
        matched_pet = await db.scalar(
            select(Pet).where(
                Pet.external_pet_id == top_twin["external_pet_id"],
                Pet.quarantine_status == "active",
            )
        )
    effective_species = (
        parsed_species if parsed_species is not None else vision.get("effective_species_filter")
    )
    if matched_pet is None:
        fallback_stmt = select(Pet).where(Pet.quarantine_status == "active")
        if effective_species is not None:
            fallback_stmt = fallback_stmt.where(Pet.species == effective_species)
        matched_pet = await db.scalar(
            fallback_stmt.order_by(Pet.days_waiting.desc()).limit(1)
        )

    if matched_pet is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active shelter pets available for twin matching.",
        )

    shelter = await db.scalar(select(Shelter).where(Shelter.id == matched_pet.shelter_id))
    open_bounty = await db.scalar(
        select(LiftBounty)
        .where(LiftBounty.pet_id == matched_pet.id, LiftBounty.status == "open")
        .order_by(LiftBounty.lift_per_dollar.desc())
        .limit(1)
    )
    active_pool = await db.scalar(
        select(SponsorPool)
        .where(SponsorPool.is_active.is_(True), SponsorPool.remaining_budget_cents >= 100)
        .order_by(SponsorPool.remaining_budget_cents.desc())
        .limit(1)
    )

    share_token = f"share-{secrets.token_hex(8)}"
    cosine_sim = float(top_twin["cosine_similarity"]) if top_twin else 0.75
    diagnostics_dict = {
        item["name"]: int(item["active"]) for item in vision["composition_flags"]
    }

    moment = PetMoment(
        matched_pet_id=matched_pet.id,
        pawpularity_score=float(vision["pawpularity_display"]),
        photo_diagnostics=diagnostics_dict,
        cosine_similarity=cosine_sim,
        share_token=share_token,
        client_ip_hash=ip_hash,
        device_fingerprint_hash=fp_hash,
    )
    db.add(moment)
    await db.commit()

    bounty_summary = (
        StudioBountySummary(
            id=str(open_bounty.id),
            bounty_type=open_bounty.bounty_type,
            title=open_bounty.title,
            target_amount_cents=open_bounty.target_amount_cents,
            funded_amount_cents=open_bounty.funded_amount_cents,
            delta_prob=open_bounty.delta_prob,
            lift_per_dollar=open_bounty.lift_per_dollar,
            explanation_text=open_bounty.explanation_text,
        )
        if open_bounty is not None
        else None
    )

    twin_profile = StudioTwinProfile(
        pet_id=str(matched_pet.id),
        external_pet_id=matched_pet.external_pet_id,
        name=matched_pet.name,
        species=matched_pet.species,
        breed1=matched_pet.breed1,
        age_months=matched_pet.age_months,
        shelter_name=shelter.name if shelter else "Partner Rescue Shelter",
        city=shelter.city if shelter else "Petaling Jaya",
        state=shelter.state if shelter else "Selangor",
        photo_url=matched_pet.photo_url,
        days_waiting=matched_pet.days_waiting,
        category_tag=matched_pet.category_tag,
        baseline_adoption_prob=matched_pet.baseline_adoption_prob,
        projected_adoption_prob=matched_pet.projected_adoption_prob,
        cosine_similarity=cosine_sim,
        top_bounty=bounty_summary,
    )

    return StudioAnalyzeResponse(
        moment_id=str(moment.id),
        share_token=share_token,
        pet_name=pet_name.strip() or "My Pet",
        mime_type=mime_type,
        pawpularity_score=float(vision["pawpularity_score"]),
        pawpularity_display=float(vision["pawpularity_display"]),
        low_resolution_warning=bool(vision["low_resolution_warning"]),
        composition_flags=vision["composition_flags"],
        detected_species=str(vision["detected_species"]),
        detected_species_confidence=float(vision["detected_species_confidence"]),
        species_probs=dict(vision["species_probs"]),
        non_pet_warning=bool(vision["non_pet_warning"]),
        species_warning=vision.get("species_warning"),
        effective_species_filter=vision.get("effective_species_filter"),
        coaching_tips=vision["coaching_tips"],
        inference_ms=float(vision["inference_ms"]),
        shelter_twin=twin_profile,
        sponsor_match_cents=active_pool.match_per_share_cents if active_pool else 100,
        sponsor_name=active_pool.sponsor_name if active_pool else "PawLift Sandbox Sponsor",
        is_simulated=True,
    )
