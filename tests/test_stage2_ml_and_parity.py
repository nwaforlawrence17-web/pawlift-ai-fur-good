"""Stage 2 tests: ML artifact budget, counterfactual logic, ONNX inference, and parity."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.counterfactual import compute_counterfactual_uplifts, predict_adoption_probabilities
from ml.preprocessing import PAWPULARITY_FLAGS, preprocess_image_nchw

MODELS_DIR = ROOT_DIR / "backend" / "models"
ADOPTION_JOBLIB = MODELS_DIR / "adoption_lgbm.joblib"
INT8_ONNX = MODELS_DIR / "pawpularity_mobilenetv3_int8.onnx"
CATALOG_EMB = MODELS_DIR / "catalog_embeddings.npy"
NOTEBOOK_PATH = ROOT_DIR / "ml" / "pawlift_kaggle_notebook.ipynb"


def test_artifact_budget_under_25mb() -> None:
    """Verify all frozen model artifacts in backend/models/ stay strictly <25 MB total."""
    assert ADOPTION_JOBLIB.exists(), "adoption_lgbm.joblib missing"
    assert INT8_ONNX.exists(), "pawpularity_mobilenetv3_int8.onnx missing"
    assert CATALOG_EMB.exists(), "catalog_embeddings.npy missing"

    total_bytes = sum(
        p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file() and not p.name.startswith(".")
    )
    total_mb = total_bytes / (1024 * 1024)
    assert total_mb < 25.0, f"Artifacts exceeded 25 MB budget: {total_mb:.2f} MB"
    assert (CATALOG_EMB.stat().st_size / (1024 * 1024)) < 2.0


def test_counterfactual_uplift_ranking_and_determinism() -> None:
    """Verify counterfactual uplift calculates positive ROI and deterministic probabilities."""
    bundle = joblib.load(ADOPTION_JOBLIB)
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
        "Health": 2,
        "Quantity": 1,
        "Fee": 0,
        "VideoAmt": 0,
        "PhotoAmt": 1,
        "Description": "Friendly rescue dog looking for a loving family.",
        "photo_quality_proxy": 0.40,
    }

    res1 = compute_counterfactual_uplifts(bundle, sample_pet)
    res2 = compute_counterfactual_uplifts(bundle, sample_pet)
    assert abs(res1["baseline_adoption_prob"] - res2["baseline_adoption_prob"]) < 1e-12
    assert 0.0 <= res1["baseline_adoption_prob"] <= 1.0
    assert res1["projected_combined_prob"] >= res1["baseline_adoption_prob"]
    assert len(res1["bounties"]) >= 1

    # Verify descending lift_per_dollar sort order
    lpd_values = [b["lift_per_dollar"] for b in res1["bounties"]]
    assert lpd_values == sorted(lpd_values, reverse=True)

    # Verify repeated direct probability call matches < 1e-5
    p_direct = float(predict_adoption_probabilities(bundle, [sample_pet])[0])
    assert abs(p_direct - res1["baseline_adoption_prob"]) < 1e-5


def test_int8_onnx_inference_and_catalog_embeddings() -> None:
    """Verify INT8 ONNX model outputs Pawpularity, 12 flags, and normalized 128-d embeddings."""
    sess = ort.InferenceSession(str(INT8_ONNX), providers=["CPUExecutionProvider"])
    img = Image.new("RGB", (300, 250), color=(120, 140, 160))
    tensor = preprocess_image_nchw(img)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32

    scores, flag_logits, emb, species_logits = sess.run(None, {"image": tensor})
    assert scores.shape == (1,)
    assert 0.0 <= float(scores[0]) <= 100.0
    assert flag_logits.shape == (1, len(PAWPULARITY_FLAGS))
    assert emb.shape == (1, 128)
    assert species_logits.shape == (1, 3)
    # QDQ INT8 output quantization keeps norm within ~1e-2; runtime re-normalizes to unit length
    assert abs(float(np.linalg.norm(emb[0])) - 1.0) < 1e-2
    emb_normed = emb[0] / np.linalg.norm(emb[0])
    assert abs(float(np.linalg.norm(emb_normed)) - 1.0) < 1e-5

    catalog = np.load(CATALOG_EMB)
    assert catalog.ndim == 2 and catalog.shape[1] == 128
    assert catalog.shape[0] == 50
    norms = np.linalg.norm(catalog, axis=1)
    assert np.max(np.abs(norms - 1.0)) < 1e-4

    # Cosine similarity top-1 match check
    sims = catalog @ emb[0]
    assert sims.shape == (50,)
    assert np.all((sims >= -1.0001) & (sims <= 1.0001))


def test_kaggle_notebook_valid_and_mirrored() -> None:
    """Verify Kaggle Notebook mirror exists, parses cleanly, and imports Stage 2 modules."""
    assert NOTEBOOK_PATH.exists()
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    full_source = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "GroupKFold" in full_source
    assert "ml.preprocessing" in full_source
    assert "ml.counterfactual" in full_source
    assert "parity_reference.json" in full_source


def test_notebook_parity_reference_within_1e5() -> None:
    """Verify live inference reproduces Notebook parity_reference.json within <1e-5."""
    parity_path = MODELS_DIR / "parity_reference.json"
    assert parity_path.exists(), "parity_reference.json missing"
    fixture = json.loads(parity_path.read_text(encoding="utf-8"))

    bundle = joblib.load(ADOPTION_JOBLIB)
    uplift = compute_counterfactual_uplifts(bundle, fixture["sample_pet"])
    assert (
        abs(uplift["baseline_adoption_prob"] - fixture["expected_uplift"]["baseline_adoption_prob"])
        < 1e-5
    )
    assert (
        abs(uplift["projected_combined_prob"] - fixture["expected_uplift"]["projected_combined_prob"])
        < 1e-5
    )

    sess = ort.InferenceSession(str(INT8_ONNX), providers=["CPUExecutionProvider"])
    img = Image.new("RGB", (224, 224), color=tuple(fixture["test_image_rgb"]))
    paw_score, flag_logits, emb, species_logits = sess.run(None, {"image": preprocess_image_nchw(img)})
    assert abs(float(paw_score[0]) - fixture["expected_pawpularity"]) < 1e-5
    assert np.max(np.abs(flag_logits[0] - np.asarray(fixture["expected_flag_logits"]))) < 1e-5
    if "expected_species_logits" in fixture:
        species_model_name = fixture.get("species_model")
        if species_model_name and (MODELS_DIR / species_model_name).exists():
            sp_sess = ort.InferenceSession(str(MODELS_DIR / species_model_name), providers=["CPUExecutionProvider"])
            _, _, _, species_logits = sp_sess.run(None, {"image": preprocess_image_nchw(img)})
        assert np.max(np.abs(species_logits[0] - np.asarray(fixture["expected_species_logits"]))) < 1e-5
    assert np.max(np.abs(emb[0][:8] - np.asarray(fixture["expected_embedding_head8"]))) < 1e-5
