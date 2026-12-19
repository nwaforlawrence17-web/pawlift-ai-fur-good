"""Generate reproducible Kaggle Notebook (ml/pawlift_kaggle_notebook.ipynb)."""

from __future__ import annotations

import json
from pathlib import Path

NOTEBOOK_PATH = Path(__file__).resolve().parent / "pawlift_kaggle_notebook.ipynb"


def _md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def _code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def build_notebook() -> dict:
    """Build valid nbformat v4.5 Jupyter/Kaggle Notebook dict."""
    cells = [
        _md_cell(
            """
# PawLift: Visibility Arbitrage & Counterfactual Adoption Uplift
**Competition:** PetFinder.my – AI Fur Good Kaggle Hackathon

This notebook trains and exports both lightweight CPU models powering PawLift:
1. **Tabular + Text Adoption Model (`LightGBM`)** trained on official `PetFinder.my Adoption Prediction` using **5-fold `GroupKFold` grouped strictly by `RescuerID`** to prevent rescuer leakage, benchmarked against **Dummy** and **L2 Logistic/Linear** baselines.
2. **Counterfactual Uplift Calculator** computing exact `ΔP(Adopted ≤ 30 days)` per dollar for actionable micro-bounties (`Vaccinated`, `Dewormed`, `Sterilized`, `PhotoAmt`, `PhotoQuality`, `Health`).
3. **Vision Pawpularity + Species Guard Model (`INT8 MobileNetV3-Small ONNX`)** trained on `PetFinder.my Pawpularity` (+ optional Adoption Prediction Dog/Cat images & non-pet samples) predicting Pawpularity (0–100), 12 composition flags, L2-normalized **128-d Shelter Twin embeddings**, and a 3-class **`species_logits` (`Dog` / `Cat` / `Other`)** head for auto-matching and polite non-pet warnings.
4. **Notebook-to-API Parity Fixture Export (`parity_reference.json`)** verifying `< 1e-5` numerical delta between this Notebook and the live FastAPI endpoints.
            """
        ),
        _code_cell(
            """
import json
import os
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
from PIL import Image

from ml.preprocessing import NUMERIC_FEATURE_NAMES, PAWPULARITY_FLAGS, preprocess_image_nchw
from ml.train_adoption import train_and_export as train_adoption_model
from ml.train_pawpularity_onnx import train_and_export_onnx
from ml.counterfactual import compute_counterfactual_uplifts
from ml.build_catalog_embeddings import build_embeddings

# Auto-detect Kaggle input directories (supports both /kaggle/input/competitions/... and /kaggle/input/...)
def _first_existing(*candidates: Path) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return candidates[-1]

ADOPTION_CSV = _first_existing(
    Path("/kaggle/input/competitions/petfinder-adoption-prediction/train/train.csv"),
    Path("/kaggle/input/petfinder-adoption-prediction/train/train.csv"),
    Path("data/raw/petfinder-adoption-prediction/train/train.csv"),
)
ADOPTION_DIR = ADOPTION_CSV.parent.parent

PAWPULARITY_DIR = _first_existing(
    Path("/kaggle/input/competitions/petfinder-pawpularity-score"),
    Path("/kaggle/input/petfinder-pawpularity-score"),
    Path("data/raw/petfinder-pawpularity-score"),
)

# Auto-detect attached non-pet ("Other") dataset (e.g., Labelled Faces in the Wild)
NON_PET_DIR = None
for cand in sorted(Path("/kaggle/input/datasets").glob("*/*")) if Path("/kaggle/input/datasets").exists() else []:
    if any(k in str(cand).lower() for k in ("lfw", "face", "non_pet", "other")):
        NON_PET_DIR = cand
        break
if NON_PET_DIR is None:
    for cand in sorted(Path("/kaggle/input").glob("*")) if Path("/kaggle/input").exists() else []:
        if any(k in str(cand).lower() for k in ("lfw", "face", "non_pet", "other")):
            NON_PET_DIR = cand
            break

print("Adoption CSV:", ADOPTION_CSV, "| exists:", ADOPTION_CSV.exists())
print("Pawpularity Dir:", PAWPULARITY_DIR, "| exists:", PAWPULARITY_DIR.exists())
print("Non-pet (Other) Dir:", NON_PET_DIR)
            """
        ),
        _md_cell(
            """
## 1. Leakage-Free AdoptionSpeed Model (`GroupKFold(RescuerID)`) & Baselines
We predict binary `adopted_30d = (AdoptionSpeed <= 2)` using `GroupKFold(n_splits=5)` grouped by `RescuerID`.
TF-IDF + TruncatedSVD text features are fitted strictly inside each training fold to guarantee zero validation leakage.
            """
        ),
        _code_cell(
            """
adoption_report = train_adoption_model(
    data_csv=ADOPTION_CSV,
    synthetic_fallback=not ADOPTION_CSV.exists(),
    n_splits=5,
    use_monotonic=True,
)
print(json.dumps(adoption_report, indent=2))
            """
        ),
        _md_cell(
            """
## 2. Counterfactual Uplift Calculator Demo
We flip actionable care and photo features (`Vaccinated`, `Dewormed`, `Sterilized`, `PhotoAmt`, `PhotoQuality`, `Health`)
and rank micro-bounties by `ΔP(Adopted ≤ 30d) / cost_usd`.
            """
        ),
        _code_cell(
            """
bundle = joblib.load("backend/models/adoption_lgbm.joblib")
sample_pet = {
    "Type": 1,
    "Age": 18,
    "Breed1": 307,
    "Breed2": 0,
    "Gender": 1,
    "Color1": 1,
    "Color2": 0,
    "Color3": 0,
    "MaturitySize": 2,
    "FurLength": 1,
    "Vaccinated": 2,
    "Dewormed": 2,
    "Sterilized": 2,
    "Health": 1,
    "Quantity": 1,
    "Fee": 0,
    "VideoAmt": 0,
    "PhotoAmt": 1,
    "Description": "Gentle black mixed-breed rescue waiting in Klang Valley.",
    "photo_quality_proxy": 0.42,
}
uplift_result = compute_counterfactual_uplifts(bundle, sample_pet)
print(json.dumps(uplift_result, indent=2))
            """
        ),
        _md_cell(
            """
## 3. INT8 MobileNetV3-Small ONNX Export & 128-d Shelter Twin Embeddings
We train a multi-task MobileNetV3-Small network (Pawpularity 0–100 + 12 composition flags + L2-normalized 128-d embedding + 3-class `Dog`/`Cat`/`Other` `species_logits` head),
export to ONNX, apply static QDQ INT8 quantization, and precompute the `<2 MB` catalog `.npy` embedding matrix.
            """
        ),
        _code_cell(
            """
vision_report = train_and_export_onnx(
    data_dir=PAWPULARITY_DIR,
    synthetic_fallback=not (PAWPULARITY_DIR / "train.csv").exists(),
    epochs=4,
    max_samples=5000,
    adoption_dir=ADOPTION_DIR if ADOPTION_DIR.exists() else None,
    non_pet_dir=NON_PET_DIR,
    use_pretrained_backbone=not bool(os.environ.get("PAWLIFT_NO_PRETRAINED")),
)
print(json.dumps(vision_report, indent=2))

emb_summary = build_embeddings(from_db=False)
print(json.dumps(emb_summary, indent=2))
            """
        ),
        _md_cell(
            """
## 4. Export Notebook-to-API Parity Fixture (`< 1e-5` Verification)
We save deterministic inputs and exact Notebook outputs to `backend/models/parity_reference.json`
so FastAPI CI tests prove `< 1e-5` numerical equivalence.
            """
        ),
        _code_cell(
            """
ort_sess = ort.InferenceSession(
    "backend/models/pawpularity_mobilenetv3_int8.onnx",
    providers=["CPUExecutionProvider"],
)
synthetic_img = Image.new("RGB", (224, 224), color=(110, 130, 145))
img_tensor = preprocess_image_nchw(synthetic_img)
paw_score, flag_logits, embedding, species_logits = ort_sess.run(None, {"image": img_tensor})

parity_fixture = {
    "sample_pet": sample_pet,
    "expected_uplift": uplift_result,
    "test_image_rgb": [110, 130, 145],
    "expected_pawpularity": float(paw_score[0]),
    "expected_flag_logits": [float(v) for v in flag_logits[0]],
    "expected_embedding_head8": [float(v) for v in embedding[0][:8]],
    "expected_species_logits": [float(v) for v in species_logits[0]],
}
Path("backend/models/parity_reference.json").write_text(
    json.dumps(parity_fixture, indent=2), encoding="utf-8"
)
print("Saved backend/models/parity_reference.json")
            """
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    nb = build_notebook()
    NOTEBOOK_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Wrote {NOTEBOOK_PATH} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
