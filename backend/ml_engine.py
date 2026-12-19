"""CPU-only ML inference engine for PawLift (ONNX Runtime + LightGBM + numpy)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import anyio
import joblib
import numpy as np
import onnxruntime as ort
from PIL import Image

from ml.counterfactual import compute_counterfactual_uplifts
from ml.preprocessing import (
    NON_PET_WARNING_THRESHOLD,
    PAWPULARITY_FLAGS,
    SPECIES_CLASSES,
    preprocess_image_nchw,
)

MODELS_DIR = Path(__file__).resolve().parent / "models"
ADOPTION_JOBLIB_PATH = MODELS_DIR / "adoption_lgbm.joblib"
INT8_ONNX_PATH = MODELS_DIR / "pawpularity_mobilenetv3_int8.onnx"
SPECIES_ONNX_PATH = MODELS_DIR / "species_mobilenetv3_int8.onnx"
CATALOG_EMBEDDINGS_PATH = MODELS_DIR / "catalog_embeddings.npy"
CATALOG_INDEX_PATH = MODELS_DIR / "catalog_index.json"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x)
    exp_vals = np.exp(np.clip(shifted, -40.0, 40.0))
    return exp_vals / np.maximum(np.sum(exp_vals), 1e-12)


def _build_photo_coaching_tips(flags_dict: dict[str, int], width: int, height: int) -> list[str]:
    """Generate concise, actionable composition tips from predicted Pawpularity flags."""
    tips: list[str] = []
    if min(width, height) < 160:
        tips.append("Low-resolution photo detected; use at least a 400x400 daylight photo for clearer details.")
    if flags_dict.get("Eyes", 1) == 0:
        tips.append("Eyes are unclear or shadowed; shoot at eye level facing soft natural light.")
    if flags_dict.get("Face", 1) == 0:
        tips.append("Center your pet's face clearly in the frame to improve adopter connection.")
    if flags_dict.get("Blur", 0) == 1:
        tips.append("Motion blur detected; tap to focus and hold steady for a crisp portrait.")
    if flags_dict.get("Occlusion", 0) == 1:
        tips.append("Foreground clutter or bars partially block your pet; shoot in an open area.")
    if flags_dict.get("Near", 0) == 0:
        tips.append("Move slightly closer so your pet fills more of the frame.")
    if not tips:
        tips.append("Great framing! Clear eyes and balanced composition ready for sharing.")
    return tips


class PawLiftMLEngine:
    """Thread-safe singleton holding lightweight CPU inference models (<400 MB RAM)."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self._adoption_bundle: dict[str, Any] | None = None
        self._ort_session: ort.InferenceSession | None = None
        self._species_session: ort.InferenceSession | None = None
        self._catalog_embeddings: np.ndarray | None = None
        self._catalog_index: list[dict[str, Any]] = []
        self._cpu_limiter = anyio.CapacityLimiter(max(4, min(8, os.cpu_count() or 4)))

    @property
    def is_loaded(self) -> bool:
        return (
            self._adoption_bundle is not None
            and self._ort_session is not None
            and self._catalog_embeddings is not None
        )

    def load(self) -> None:
        """Load frozen joblib, INT8 ONNX, and 128-d catalog embedding artifacts."""
        if self.is_loaded:
            return

        adoption_path = self.models_dir / "adoption_lgbm.joblib"
        onnx_path = self.models_dir / "pawpularity_mobilenetv3_int8.onnx"
        species_onnx_path = self.models_dir / "species_mobilenetv3_int8.onnx"
        emb_path = self.models_dir / "catalog_embeddings.npy"
        index_path = self.models_dir / "catalog_index.json"

        self._adoption_bundle = joblib.load(adoption_path)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._ort_session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

        if species_onnx_path.exists():
            self._species_session = ort.InferenceSession(
                str(species_onnx_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )

        raw_emb = np.load(emb_path).astype(np.float32)
        norms = np.maximum(np.linalg.norm(raw_emb, axis=1, keepdims=True), 1e-12)
        self._catalog_embeddings = (raw_emb / norms).astype(np.float32)

        if index_path.exists():
            self._catalog_index = json.loads(index_path.read_text(encoding="utf-8"))
        else:
            self._catalog_index = [
                {"row_index": i, "external_pet_id": f"SYNTH-PET-{i + 1:03d}", "name": f"Pet-{i + 1}", "species": 1 if i < 25 else 2}
                for i in range(len(self._catalog_embeddings))
            ]

    def score_pet_photo(
        self,
        image: Image.Image,
        top_k: int = 3,
        species_filter: int | None = None,
    ) -> dict[str, Any]:
        """Run CPU INT8 ONNX inference + cosine-similarity Shelter Twin matching."""
        self.load()
        assert self._ort_session is not None
        assert self._catalog_embeddings is not None

        width, height = image.size
        t0 = time.perf_counter()
        tensor = preprocess_image_nchw(image)
        scores, flag_logits, embedding, species_logits = self._ort_session.run(
            None, {"image": tensor}
        )
        if self._species_session is not None:
            _, _, _, species_logits = self._species_session.run(
                None, {"image": tensor}
            )

        raw_score = float(np.clip(scores[0], 0.0, 100.0))
        logits_vec = flag_logits[0].astype(np.float64)
        flag_probs = _sigmoid(logits_vec)

        species_vec = species_logits[0].astype(np.float64)
        species_probs_arr = _softmax(species_vec)
        top_sp_idx = int(np.argmax(species_probs_arr))
        detected_species = SPECIES_CLASSES[top_sp_idx]
        detected_conf = float(species_probs_arr[top_sp_idx])
        other_prob = float(species_probs_arr[2]) if len(species_probs_arr) > 2 else 0.0
        non_pet_warning = top_sp_idx == 2 and other_prob >= NON_PET_WARNING_THRESHOLD
        species_warning = (
            "No dog or cat clearly detected in this photo — if that is scenery or an object, try a clear pet portrait for accurate scores and twin matching."
            if non_pet_warning
            else None
        )

        flags_list: list[dict[str, Any]] = []
        flags_binary: dict[str, int] = {}
        for idx, flag_name in enumerate(PAWPULARITY_FLAGS):
            prob = float(flag_probs[idx])
            active = 1 if prob >= 0.5 else 0
            flags_binary[flag_name] = active
            flags_list.append(
                {
                    "name": flag_name,
                    "active": bool(active),
                    "probability": round(prob, 4),
                    "logit": round(float(logits_vec[idx]), 6),
                }
            )

        raw_emb = embedding[0].astype(np.float32)
        emb_norm = raw_emb / max(float(np.linalg.norm(raw_emb)), 1e-12)
        sims = self._catalog_embeddings @ emb_norm

        # When caller selects "All Pets" (species_filter is None), auto-route Dog/Cat predictions.
        effective_species_filter = species_filter
        if effective_species_filter is None:
            if top_sp_idx == 0:
                effective_species_filter = 1
            elif top_sp_idx == 1:
                effective_species_filter = 2

        candidate_indices = list(range(len(self._catalog_index)))
        if effective_species_filter is not None:
            filtered = [
                i for i in candidate_indices
                if self._catalog_index[i].get("species") == effective_species_filter
            ]
            if filtered:
                candidate_indices = filtered

        ranked = sorted(candidate_indices, key=lambda idx: float(sims[idx]), reverse=True)[:top_k]
        twins = [
            {
                "row_index": int(self._catalog_index[idx]["row_index"]),
                "pet_id": self._catalog_index[idx].get("pet_id"),
                "external_pet_id": self._catalog_index[idx].get("external_pet_id"),
                "name": self._catalog_index[idx].get("name", f"Shelter Pet #{idx + 1}"),
                "species": int(self._catalog_index[idx].get("species", 1)),
                "cosine_similarity": round(float(np.clip(sims[idx], -1.0, 1.0)), 6),
            }
            for idx in ranked
        ]

        inference_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "pawpularity_score": float(scores[0]),
            "pawpularity_display": round(raw_score, 2),
            "image_width": width,
            "image_height": height,
            "low_resolution_warning": min(width, height) < 160,
            "composition_flags": flags_list,
            "flag_logits": [float(v) for v in logits_vec],
            "embedding_head8": [float(v) for v in embedding[0][:8]],
            "detected_species": detected_species,
            "detected_species_confidence": round(detected_conf, 4),
            "species_probs": {
                name: round(float(prob), 4)
                for name, prob in zip(SPECIES_CLASSES, species_probs_arr)
            },
            "species_logits": [float(v) for v in species_vec],
            "non_pet_warning": non_pet_warning,
            "species_warning": species_warning,
            "effective_species_filter": effective_species_filter,
            "coaching_tips": _build_photo_coaching_tips(flags_binary, width, height),
            "shelter_twins": twins,
            "inference_ms": inference_ms,
        }

    def predict_uplift(self, pet_record: dict[str, Any]) -> dict[str, Any]:
        """Run exact counterfactual LightGBM uplift calculation matching Notebook."""
        self.load()
        assert self._adoption_bundle is not None

        t0 = time.perf_counter()
        result = compute_counterfactual_uplifts(self._adoption_bundle, pet_record)
        result["inference_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return result

    async def score_pet_photo_async(
        self,
        image: Image.Image,
        top_k: int = 3,
        species_filter: int | None = None,
    ) -> dict[str, Any]:
        """Run vision inference off the event loop under a bounded CPU limiter."""
        return await anyio.to_thread.run_sync(
            lambda: self.score_pet_photo(image, top_k=top_k, species_filter=species_filter),
            limiter=self._cpu_limiter,
        )

    async def predict_uplift_async(self, pet_record: dict[str, Any]) -> dict[str, Any]:
        """Run tabular counterfactual inference off the event loop under a bounded CPU limiter."""
        return await anyio.to_thread.run_sync(
            lambda: self.predict_uplift(pet_record),
            limiter=self._cpu_limiter,
        )


ml_engine = PawLiftMLEngine()
