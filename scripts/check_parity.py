"""Automated Notebook-to-API parity verifier (< 1e-5 numerical delta gate)."""

from __future__ import annotations

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.main import app

PARITY_REF_PATH = ROOT_DIR / "backend" / "models" / "parity_reference.json"
PARITY_TOLERANCE = 1e-5


def verify_parity_against_client(
    post_json,
    post_file,
    fixture_path: Path = PARITY_REF_PATH,
) -> dict[str, Any]:
    """Compare live API outputs against Notebook parity_reference.json within <1e-5."""
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))

    # 1) Tabular + Text Counterfactual Uplift Parity
    uplift_resp = post_json("/api/predict-uplift", fixture["sample_pet"])
    assert uplift_resp.status_code == 200, f"predict-uplift failed: {uplift_resp.text}"
    uplift_body = uplift_resp.json()

    expected_uplift = fixture["expected_uplift"]
    delta_base = abs(uplift_body["baseline_adoption_prob"] - expected_uplift["baseline_adoption_prob"])
    delta_proj = abs(uplift_body["projected_combined_prob"] - expected_uplift["projected_combined_prob"])
    bounty_deltas = [
        abs(api_b["delta_prob"] - ref_b["delta_prob"])
        for api_b, ref_b in zip(uplift_body["bounties"], expected_uplift["bounties"])
    ]
    max_uplift_delta = max([delta_base, delta_proj, *bounty_deltas], default=0.0)
    assert max_uplift_delta < PARITY_TOLERANCE, f"Uplift parity failed: {max_uplift_delta}"

    # 2) Vision INT8 ONNX Parity (lossless PNG preserves exact RGB pixel values)
    rgb = tuple(fixture["test_image_rgb"])
    buf = BytesIO()
    Image.new("RGB", (224, 224), color=rgb).save(buf, format="PNG")
    buf.seek(0)

    photo_resp = post_file("/api/score-pet-photo", ("parity_test.png", buf.getvalue(), "image/png"))
    assert photo_resp.status_code == 200, f"score-pet-photo failed: {photo_resp.text}"
    photo_body = photo_resp.json()

    delta_paw = abs(photo_body["pawpularity_score"] - fixture["expected_pawpularity"])
    delta_logits = float(
        np.max(
            np.abs(
                np.asarray(photo_body["flag_logits"])
                - np.asarray(fixture["expected_flag_logits"])
            )
        )
    )
    delta_emb = float(
        np.max(
            np.abs(
                np.asarray(photo_body["embedding_head8"])
                - np.asarray(fixture["expected_embedding_head8"])
            )
        )
    )
    delta_species = (
        float(
            np.max(
                np.abs(
                    np.asarray(photo_body["species_logits"])
                    - np.asarray(fixture["expected_species_logits"])
                )
            )
        )
        if "expected_species_logits" in fixture
        else 0.0
    )
    max_vision_delta = max(delta_paw, delta_logits, delta_emb, delta_species)
    assert max_vision_delta < PARITY_TOLERANCE, f"Vision parity failed: {max_vision_delta}"

    return {
        "parity_tolerance": PARITY_TOLERANCE,
        "max_uplift_delta": max_uplift_delta,
        "max_vision_delta": max_vision_delta,
        "uplift_inference_ms": uplift_body["inference_ms"],
        "vision_inference_ms": photo_body["inference_ms"],
        "passed": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify <1e-5 Notebook-to-API parity.")
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional live server base URL (e.g. https://pawlift.fly.dev). Uses in-process ASGI if omitted.",
    )
    args = parser.parse_args()

    if args.base_url:
        base = args.base_url.rstrip("/")
        with httpx.Client(base_url=base, timeout=30.0) as client:
            summary = verify_parity_against_client(
                post_json=lambda path, payload: client.post(path, json=payload),
                post_file=lambda path, file_tuple: client.post(path, files={"file": file_tuple}),
            )
    else:
        with TestClient(app) as client:
            summary = verify_parity_against_client(
                post_json=lambda path, payload: client.post(path, json=payload),
                post_file=lambda path, file_tuple: client.post(path, files={"file": file_tuple}),
            )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
