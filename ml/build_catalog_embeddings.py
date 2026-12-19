"""Stage 2: Precompute L2-normalized 128-d catalog embeddings (<2 MB .npy matrix).

Uses the exported INT8 MobileNetV3-Small ONNX model over catalog pet photos (or
deterministic seeded synthetic photos matching seeded pet diagnostics when local
Kaggle images are not mounted).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFilter

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.preprocessing import PAWPULARITY_FLAGS, preprocess_image_nchw

INT8_ONNX_PATH = ROOT_DIR / "backend" / "models" / "pawpularity_mobilenetv3_int8.onnx"
EMBEDDINGS_PATH = ROOT_DIR / "backend" / "models" / "catalog_embeddings.npy"
INDEX_PATH = ROOT_DIR / "backend" / "models" / "catalog_index.json"


def _render_seeded_pet_image(species: int, diagnostics: dict[str, Any], seed_idx: int) -> Image.Image:
    """Create deterministic visual signature image for seeded catalog pets."""
    rng = np.random.default_rng(7000 + seed_idx)
    bg = (180, 195, 210) if species == 1 else (210, 190, 175)
    img = Image.new("RGB", (224, 224), color=bg)
    draw = ImageDraw.Draw(img)
    coat = tuple(int(c) for c in rng.integers(45, 215, size=3))
    r = 66 if diagnostics.get("Near", 0) else 46
    draw.ellipse([112 - r, 112 - r, 112 + r, 112 + r], fill=coat)
    if diagnostics.get("Eyes", 0) == 1:
        draw.ellipse([88, 92, 102, 106], fill=(20, 20, 20))
        draw.ellipse([122, 92, 136, 106], fill=(20, 20, 20))
    if diagnostics.get("Blur", 0) == 1:
        img = img.filter(ImageFilter.GaussianBlur(radius=2.2))
    return img


async def _fetch_seeded_pets_from_db() -> list[dict[str, Any]]:
    """Fetch active pets from database ordered by embedding_index/external_pet_id."""
    from sqlalchemy import select

    from backend.database import AsyncSessionLocal, engine
    from backend.models import Pet

    try:
        async with AsyncSessionLocal() as session:
            rows = (
                await session.scalars(
                    select(Pet).where(Pet.quarantine_status == "active").order_by(Pet.embedding_index.asc())
                )
            ).all()
            return [
                {
                    "pet_id": str(p.id),
                    "external_pet_id": p.external_pet_id,
                    "name": p.name,
                    "species": p.species,
                    "photo_url": p.photo_url,
                    "photo_diagnostics": p.photo_diagnostics,
                    "embedding_index": p.embedding_index if p.embedding_index is not None else idx,
                }
                for idx, p in enumerate(rows)
            ]
    finally:
        await engine.dispose()


def build_embeddings(
    from_db: bool = True,
    catalog_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute and persist L2-normalized (N, 128) float32 embedding matrix."""
    if not INT8_ONNX_PATH.exists():
        raise FileNotFoundError(f"ONNX model not found at {INT8_ONNX_PATH}. Run train_pawpularity_onnx.py first.")

    session = ort.InferenceSession(str(INT8_ONNX_PATH), providers=["CPUExecutionProvider"])

    if from_db:
        try:
            catalog_items = asyncio.run(_fetch_seeded_pets_from_db())
        except Exception:
            catalog_items = []
    else:
        catalog_items = []

    if not catalog_items:
        # Fallback deterministic 50-item index using canonical seed names & portrait paths
        from scripts.seed_db import CAT_NAMES, DOG_NAMES

        catalog_items = [
            {
                "pet_id": None,
                "external_pet_id": f"SYNTH-PET-{i + 1:03d}",
                "name": DOG_NAMES[i] if i < 25 else CAT_NAMES[i - 25],
                "species": 1 if i < 25 else 2,
                "photo_url": f"/static/seed/{'dog' if i < 25 else 'cat'}-{(i % 10) + 1:02d}.jpg",
                "photo_diagnostics": {flag: int((i + j) % 2 == 0) for j, flag in enumerate(PAWPULARITY_FLAGS)},
                "embedding_index": i,
            }
            for i in range(50)
        ]

    seed_dir = ROOT_DIR / "frontend" / "static" / "seed"
    batch_tensors: list[np.ndarray] = []
    for idx, item in enumerate(catalog_items):
        candidate_img = None
        if catalog_dir is not None and item.get("external_pet_id"):
            p = catalog_dir / f"{item['external_pet_id']}.jpg"
            if p.exists():
                candidate_img = Image.open(p)
        if candidate_img is None and item.get("photo_url", "").startswith("/static/seed/"):
            seed_file = seed_dir / Path(item["photo_url"]).name
            if seed_file.exists():
                candidate_img = Image.open(seed_file)
        if candidate_img is None:
            candidate_img = _render_seeded_pet_image(
                species=int(item["species"]),
                diagnostics=item.get("photo_diagnostics") or {},
                seed_idx=idx,
            )
        batch_tensors.append(preprocess_image_nchw(candidate_img)[0])
        candidate_img.close()

    x_batch = np.asarray(batch_tensors, dtype=np.float32)
    scores, logits, embeddings, _species_logits = session.run(None, {"image": x_batch})

    # Re-normalize defensively to unit L2 norm
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    norm_embeddings = (embeddings / norms).astype(np.float32)

    EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, norm_embeddings)

    index_payload = [
        {
            "row_index": idx,
            "pet_id": item["pet_id"],
            "external_pet_id": item["external_pet_id"],
            "name": item["name"],
            "species": item["species"],
            "predicted_pawpularity": round(float(scores[idx]), 2),
        }
        for idx, item in enumerate(catalog_items)
    ]
    INDEX_PATH.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")

    return {
        "num_catalog_pets": int(norm_embeddings.shape[0]),
        "embedding_dim": int(norm_embeddings.shape[1]),
        "embeddings_size_kb": round(EMBEDDINGS_PATH.stat().st_size / 1024.0, 2),
        "max_norm_deviation": round(float(np.max(np.abs(np.linalg.norm(norm_embeddings, axis=1) - 1.0))), 7),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 128-d catalog embeddings matrix.")
    parser.add_argument("--no-db", action="store_true")
    parser.add_argument("--catalog-dir", type=Path, default=None)
    args = parser.parse_args()

    summary = build_embeddings(from_db=not args.no_db, catalog_dir=args.catalog_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
