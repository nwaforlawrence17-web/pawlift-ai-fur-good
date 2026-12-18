"""Shared CPU-only preprocessing for tabular+text AdoptionSpeed and ONNX vision models.

Both the Kaggle Notebook / offline trainers and the live FastAPI endpoints MUST
import these exact functions and constants to guarantee < 1e-5 numerical parity.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from PIL import Image

# Canonical PetFinder.my Adoption Prediction feature order (24 numeric/engineered features)
NUMERIC_FEATURE_NAMES: tuple[str, ...] = (
    "Type",
    "Age",
    "Breed1",
    "Breed2",
    "Gender",
    "Color1",
    "Color2",
    "Color3",
    "MaturitySize",
    "FurLength",
    "Vaccinated",
    "Dewormed",
    "Sterilized",
    "Health",
    "Quantity",
    "Fee",
    "VideoAmt",
    "PhotoAmt",
    "desc_len",
    "desc_word_count",
    "has_description",
    "is_mixed_breed",
    "care_completeness",
    "photo_quality_proxy",
)

# Canonical Kaggle Pawpularity 12 binary composition flags
PAWPULARITY_FLAGS: tuple[str, ...] = (
    "Subject Focus",
    "Eyes",
    "Face",
    "Near",
    "Action",
    "Accessory",
    "Group",
    "Collage",
    "Human",
    "Occlusion",
    "Info",
    "Blur",
)

# 3-class photo subject classifier classes (ONNX 4th output: species_logits)
SPECIES_CLASSES: tuple[str, ...] = ("Dog", "Cat", "Other")
NON_PET_WARNING_THRESHOLD: float = 0.60

IMAGE_SIZE: tuple[int, int] = (224, 224)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

_WHITESPACE_RE = re.compile(r"\s+")


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Parse numeric field safely without raising on None, NaN, or empty string."""
    if value is None:
        return default
    if isinstance(value, bool):
        return float(int(value))
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if np.isnan(parsed) or np.isinf(parsed):
        return default
    return parsed


def clean_description(text: Any) -> str:
    """Normalize rescue pet description text deterministically."""
    if text is None:
        return ""
    raw = str(text).strip().lower()
    return _WHITESPACE_RE.sub(" ", raw)


def compute_care_completeness(vaccinated: float, dewormed: float, sterilized: float) -> float:
    """Fraction of core preventive care actions confirmed completed (code == 1)."""
    done = float(vaccinated == 1.0) + float(dewormed == 1.0) + float(sterilized == 1.0)
    return done / 3.0


def extract_tabular_row(record: dict[str, Any]) -> list[float]:
    """Extract the exact 24-element numeric feature vector for a single pet record."""
    pet_type = _safe_float(record.get("Type", record.get("species")), 1.0)
    age = max(0.0, _safe_float(record.get("Age", record.get("age_months")), 12.0))
    breed1 = _safe_float(record.get("Breed1", record.get("breed1_code")), 307.0)
    breed2 = _safe_float(record.get("Breed2", record.get("breed2_code")), 0.0)
    gender = _safe_float(record.get("Gender", record.get("gender")), 1.0)
    color1 = _safe_float(record.get("Color1", record.get("color1_code")), 1.0)
    color2 = _safe_float(record.get("Color2", record.get("color2_code")), 0.0)
    color3 = _safe_float(record.get("Color3", record.get("color3_code")), 0.0)
    maturity = _safe_float(record.get("MaturitySize", record.get("maturity_size")), 2.0)
    fur = _safe_float(record.get("FurLength", record.get("fur_length")), 1.0)
    vaccinated = _safe_float(record.get("Vaccinated", record.get("vaccinated")), 2.0)
    dewormed = _safe_float(record.get("Dewormed", record.get("dewormed")), 2.0)
    sterilized = _safe_float(record.get("Sterilized", record.get("sterilized")), 2.0)
    health = _safe_float(record.get("Health", record.get("health")), 1.0)
    quantity = max(1.0, _safe_float(record.get("Quantity"), 1.0))
    fee = max(0.0, _safe_float(record.get("Fee", record.get("fee_myr")), 0.0))
    video_amt = max(0.0, _safe_float(record.get("VideoAmt"), 0.0))
    photo_amt = max(0.0, _safe_float(record.get("PhotoAmt", record.get("photo_amt")), 1.0))

    desc = clean_description(record.get("Description", record.get("description", "")))
    desc_len = float(len(desc))
    desc_word_count = float(len(desc.split())) if desc else 0.0
    has_description = 1.0 if desc_len >= 20.0 else 0.0
    is_mixed_breed = 1.0 if (breed2 > 0.0 or breed1 == 307.0) else 0.0
    care_completeness = compute_care_completeness(vaccinated, dewormed, sterilized)

    if "photo_quality_proxy" in record and record["photo_quality_proxy"] is not None:
        photo_quality_proxy = float(np.clip(_safe_float(record["photo_quality_proxy"], 0.5), 0.0, 1.0))
    elif "pawpularity_score" in record and record["pawpularity_score"] is not None:
        photo_quality_proxy = float(np.clip(_safe_float(record["pawpularity_score"], 50.0) / 100.0, 0.0, 1.0))
    else:
        photo_quality_proxy = float(min(1.0, 0.30 + 0.14 * min(photo_amt, 5.0)))

    return [
        pet_type,
        age,
        breed1,
        breed2,
        gender,
        color1,
        color2,
        color3,
        maturity,
        fur,
        vaccinated,
        dewormed,
        sterilized,
        health,
        quantity,
        fee,
        video_amt,
        photo_amt,
        desc_len,
        desc_word_count,
        has_description,
        is_mixed_breed,
        care_completeness,
        photo_quality_proxy,
    ]


def extract_tabular_matrix(records: list[dict[str, Any]]) -> np.ndarray:
    """Build deterministic (N, 24) float32 tabular feature matrix."""
    if not records:
        return np.empty((0, len(NUMERIC_FEATURE_NAMES)), dtype=np.float32)
    rows = [extract_tabular_row(r) for r in records]
    return np.asarray(rows, dtype=np.float32)


def extract_descriptions(records: list[dict[str, Any]]) -> list[str]:
    """Extract normalized description strings matching tabular row order."""
    return [clean_description(r.get("Description", r.get("description", ""))) for r in records]


def preprocess_image_nchw(image: Image.Image) -> np.ndarray:
    """Resize and ImageNet-normalize a PIL image to (1, 3, 224, 224) float32 NCHW."""
    rgb = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    nchw = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]
    normalized = (nchw - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(normalized, dtype=np.float32)
