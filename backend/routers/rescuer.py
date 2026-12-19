"""Rescuer intake endpoint with live ML scoring & pHash/TF-IDF duplicate quarantine."""

from __future__ import annotations

import base64
import hashlib
import uuid
from io import BytesIO

import anyio
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from PIL import Image
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.cache import read_cache
from backend.config import get_settings
from backend.database import get_db
from backend.ml_engine import ml_engine
from backend.models import LiftBounty, Pet, Shelter
from backend.schemas import BountyRecommendation, RescuerSubmitResponse
from backend.security import (
    detect_duplicate_appeal,
    enforce_anti_bot_guards,
    extract_client_hashes,
    log_abuse_event,
)
from backend.validators import read_bounded_upload, validate_and_decode_image

router = APIRouter(prefix="/api/rescuer", tags=["rescuer"])

_COLOR_MAP = {
    "black": 1,
    "brown": 2,
    "golden": 3,
    "yellow": 4,
    "cream": 5,
    "gray": 6,
    "grey": 6,
    "white": 7,
}


def _color_to_code(color_name: str) -> int:
    return _COLOR_MAP.get(color_name.strip().lower(), 2)


def _encode_thumbnail_data_url(rgb_image: Image.Image, max_edge: int = 320, quality: int = 72) -> str:
    """Encode a compact JPEG data URI so uploaded rescuer photos persist without ephemeral disk."""
    thumb = rgb_image.copy()
    thumb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buf = BytesIO()
    thumb.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _breed_to_code(breed_name: str) -> int:
    lowered = breed_name.strip().lower()
    if any(tok in lowered for tok in ("mix", "mongrel", "askal", "domestic")):
        return 307
    return 265


@router.post("/submit", response_model=RescuerSubmitResponse)
async def submit_rescuer_pet(
    request: Request,
    name: str = Form(..., min_length=1, max_length=100),
    species: int = Form(..., ge=1, le=2),
    age_months: int = Form(..., ge=0, le=360),
    breed1: str = Form(default="Malaysian Mixed Breed", max_length=100),
    gender: int = Form(default=1, ge=1, le=3),
    color1: str = Form(default="Brown", max_length=40),
    maturity_size: int = Form(default=2, ge=1, le=4),
    fur_length: int = Form(default=1, ge=1, le=3),
    vaccinated: int = Form(default=2, ge=1, le=3),
    dewormed: int = Form(default=2, ge=1, le=3),
    sterilized: int = Form(default=2, ge=1, le=3),
    health: int = Form(default=1, ge=1, le=3),
    fee_myr: int = Form(default=0, ge=0, le=10000),
    description: str = Form(default="", max_length=5000),
    rescuer_id: str = Form(default="WEB-RESCUER-01", max_length=64),
    shelter_id: uuid.UUID | None = Form(default=None),
    pow_challenge: str = Form(...),
    pow_nonce: str = Form(...),
    pow_signature: str = Form(...),
    hp_website: str | None = Form(default=None, max_length=200),
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
) -> RescuerSubmitResponse:
    """Validate rescuer pet submission, quarantine duplicates, and compute Lift Bounties."""
    settings = get_settings()
    ip_hash, fp_hash = extract_client_hashes(request)

    await enforce_anti_bot_guards(
        session=db,
        endpoint="/api/rescuer/submit",
        client_ip_hash=ip_hash,
        device_fingerprint_hash=fp_hash,
        scope="rescuer_submit",
        max_requests=8,
        window_seconds=60,
        honeypot_value=hp_website,
        pow_challenge=pow_challenge,
        pow_nonce=pow_nonce,
        pow_signature=pow_signature,
    )

    try:
        raw_bytes = await read_bounded_upload(file, max_bytes=settings.max_upload_bytes)
    except HTTPException as exc:
        if "size" in str(exc.detail).lower():
            await log_abuse_event(
                db,
                event_type="oversized_upload_rejected",
                endpoint="/api/rescuer/submit",
                client_ip_hash=ip_hash,
                device_fingerprint_hash=fp_hash,
                severity="low",
                details={"detail": exc.detail},
            )
        raise

    try:
        rgb_image, _mime, phash_hex = await anyio.to_thread.run_sync(
            validate_and_decode_image, raw_bytes
        )
    except HTTPException as exc:
        await log_abuse_event(
            db,
            event_type="invalid_mime_rejected",
            endpoint="/api/rescuer/submit",
            client_ip_hash=ip_hash,
            device_fingerprint_hash=fp_hash,
            severity="low",
            details={"detail": exc.detail},
        )
        raise

    try:
        if shelter_id is not None:
            shelter = await db.scalar(select(Shelter).where(Shelter.id == shelter_id))
        else:
            shelter = await db.scalar(select(Shelter).order_by(Shelter.created_at.asc()).limit(1))
        if shelter is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No valid shelter found for rescuer submission.",
            )

        vision = await ml_engine.score_pet_photo_async(rgb_image, top_k=1)
        diagnostics_dict = {
            item["name"]: int(item["active"]) for item in vision["composition_flags"]
        }
        pawpularity_score = round(float(vision["pawpularity_score"]), 2)

        is_dup, dup_event, dup_reason = await detect_duplicate_appeal(
            session=db,
            phash_hex=phash_hex,
            description=description,
        )

        uplift = await ml_engine.predict_uplift_async(
            {
                "Type": species,
                "Age": age_months,
                "Breed1": _breed_to_code(breed1),
                "Breed2": 0,
                "Gender": gender,
                "Color1": _color_to_code(color1),
                "Color2": 0,
                "Color3": 0,
                "MaturitySize": maturity_size,
                "FurLength": fur_length,
                "Vaccinated": vaccinated,
                "Dewormed": dewormed,
                "Sterilized": sterilized,
                "Health": health,
                "Quantity": 1,
                "Fee": fee_myr,
                "VideoAmt": 0,
                "PhotoAmt": 1,
                "Description": description,
                "photo_quality_proxy": pawpularity_score / 100.0,
            }
        )

        quarantine_status = "quarantined_duplicate" if is_dup else "active"
        category_tag = (
            "medical_urgent"
            if health != 1
            else ("longest_waiting" if age_months >= 48 else "invisible_gem")
        )
        tfidf_sig = hashlib.sha256(description.strip().lower().encode()).hexdigest()[:32]
        photo_data_url = _encode_thumbnail_data_url(rgb_image)

        pet = Pet(
            shelter_id=shelter.id,
            external_pet_id=f"RESCUER-{uuid.uuid4().hex[:8].upper()}",
            rescuer_id=rescuer_id.strip() or "WEB-RESCUER-01",
            name=name.strip(),
            species=species,
            age_months=age_months,
            breed1=breed1.strip() or "Malaysian Mixed Breed",
            breed2=None,
            gender=gender,
            color1=color1.strip() or "Brown",
            maturity_size=maturity_size,
            fur_length=fur_length,
            vaccinated=vaccinated,
            dewormed=dewormed,
            sterilized=sterilized,
            health=health,
            fee_myr=fee_myr,
            photo_amt=1,
            description=description.strip(),
            photo_url=photo_data_url,
            photo_phash=phash_hex,
            description_tfidf_sig=tfidf_sig,
            baseline_adoption_prob=float(uplift["baseline_adoption_prob"]),
            projected_adoption_prob=float(uplift["projected_combined_prob"]),
            pawpularity_score=pawpularity_score,
            photo_diagnostics=diagnostics_dict,
            category_tag=category_tag,
            quarantine_status=quarantine_status,
            quarantine_reason=dup_reason,
            days_waiting=0,
            is_synthetic=False,
        )
        db.add(pet)
        await db.flush()

        created_bounties: list[BountyRecommendation] = []
        if not is_dup:
            for b in uplift["bounties"][:3]:
                db.add(
                    LiftBounty(
                        pet_id=pet.id,
                        bounty_type=b["bounty_type"],
                        title=b["title"],
                        explanation_text=b["explanation_text"],
                        target_amount_cents=int(b["cost_cents"]),
                        funded_amount_cents=0,
                        predicted_prob_before=float(b["predicted_prob_before"]),
                        predicted_prob_after=float(b["predicted_prob_after"]),
                        delta_prob=float(b["delta_prob"]),
                        lift_per_dollar=float(b["lift_per_dollar"]),
                        status="open",
                    )
                )
                created_bounties.append(BountyRecommendation(**b))
        else:
            await log_abuse_event(
                db,
                event_type=dup_event or "duplicate_phash_quarantined",
                endpoint="/api/rescuer/submit",
                client_ip_hash=ip_hash,
                device_fingerprint_hash=fp_hash,
                severity="high",
                details={"pet_id": str(pet.id), "reason": dup_reason, "phash": phash_hex},
            )

        if not is_dup:
            await db.commit()
        read_cache.clear()

        return RescuerSubmitResponse(
            pet_id=str(pet.id),
            name=pet.name,
            quarantined=is_dup,
            quarantine_status=quarantine_status,
            quarantine_reason=dup_reason,
            phash=phash_hex,
            pawpularity_score=pawpularity_score,
            baseline_adoption_prob=float(uplift["baseline_adoption_prob"]),
            projected_adoption_prob=float(uplift["projected_combined_prob"]),
            bounties=created_bounties,
            non_pet_warning=bool(vision.get("non_pet_warning", False)),
            species_warning=vision.get("species_warning"),
        )
    finally:
        rgb_image.close()
