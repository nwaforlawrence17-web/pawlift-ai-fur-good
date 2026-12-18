"""CPU-only ML inference endpoints: POST /api/score-pet-photo & POST /api/predict-uplift."""

from __future__ import annotations

import anyio
from fastapi import APIRouter, File, Query, UploadFile

from backend.config import get_settings
from backend.ml_engine import ml_engine
from backend.schemas import (
    PredictUpliftRequest,
    PredictUpliftResponse,
    ScorePetPhotoResponse,
)
from backend.validators import read_bounded_upload, validate_and_decode_image

router = APIRouter(prefix="/api", tags=["inference"])


@router.post("/score-pet-photo", response_model=ScorePetPhotoResponse)
async def score_pet_photo_endpoint(
    file: UploadFile = File(...),
    top_k: int = Query(default=3, ge=1, le=10),
    species_filter: int | None = Query(default=None, ge=1, le=2),
) -> ScorePetPhotoResponse:
    """Validate uploaded photo, score Pawpularity + 12 flags, and match Shelter Twins."""
    settings = get_settings()
    raw_bytes = await read_bounded_upload(file, max_bytes=settings.max_upload_bytes)
    rgb_image, mime_type, phash_hex = await anyio.to_thread.run_sync(
        validate_and_decode_image, raw_bytes
    )
    try:
        result = await ml_engine.score_pet_photo_async(
            image=rgb_image,
            top_k=top_k,
            species_filter=species_filter,
        )
    finally:
        rgb_image.close()

    return ScorePetPhotoResponse(
        mime_type=mime_type,
        phash=phash_hex,
        **result,
    )


@router.post("/predict-uplift", response_model=PredictUpliftResponse)
async def predict_uplift_endpoint(
    payload: PredictUpliftRequest,
) -> PredictUpliftResponse:
    """Compute exact counterfactual adoption probability uplift and lift-per-dollar bounties."""
    result = await ml_engine.predict_uplift_async(payload.to_model_dict())
    return PredictUpliftResponse(**result)
