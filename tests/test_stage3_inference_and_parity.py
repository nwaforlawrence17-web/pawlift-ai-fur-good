"""Stage 3 tests: FastAPI inference endpoints, edge-case HTTP 422 validation, latency, and parity."""

import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.main import app
from scripts.check_parity import verify_parity_against_client


def _encode_image(size: tuple[int, int], fmt: str, color: tuple[int, int, int] = (120, 140, 160)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color=color).save(buf, format=fmt)
    return buf.getvalue()


def test_score_pet_photo_formats_latency_and_twins() -> None:
    """Verify JPEG/PNG/WEBP scoring, Shelter Twin matches, and <30ms warm CPU latency."""
    with TestClient(app) as client:
        for fmt, mime, ext in [
            ("JPEG", "image/jpeg", "jpg"),
            ("PNG", "image/png", "png"),
            ("WEBP", "image/webp", "webp"),
        ]:
            payload = _encode_image((256, 256), fmt=fmt)
            resp = client.post(
                "/api/score-pet-photo?top_k=3&species_filter=1",
                files={"file": (f"pet.{ext}", payload, mime)},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["mime_type"] == mime
            assert 0.0 <= body["pawpularity_score"] <= 100.0
            assert len(body["composition_flags"]) == 12
            assert body["detected_species"] in ("Dog", "Cat", "Other")
            assert len(body["species_logits"]) == 3
            assert abs(sum(body["species_probs"].values()) - 1.0) < 1e-2
            assert len(body["shelter_twins"]) == 3
            assert all(t["species"] == 1 for t in body["shelter_twins"])

        # Auto-species routing when species_filter is omitted
        r_auto = client.post(
            "/api/score-pet-photo",
            files={"file": ("auto.jpg", _encode_image((224, 224), fmt="JPEG"), "image/jpeg")},
        )
        assert r_auto.status_code == 200
        auto_body = r_auto.json()
        if auto_body["detected_species"] == "Dog":
            assert auto_body["effective_species_filter"] == 1
            assert all(t["species"] == 1 for t in auto_body["shelter_twins"])
        elif auto_body["detected_species"] == "Cat":
            assert auto_body["effective_species_filter"] == 2
            assert all(t["species"] == 2 for t in auto_body["shelter_twins"])


def test_non_pet_warning_when_other_high_confidence(monkeypatch) -> None:
    """Verify polite non_pet_warning fires when species_logits predicts 'Other' >= 0.60."""
    from backend.ml_engine import ml_engine

    ml_engine.load()
    real_sess = ml_engine._ort_session
    assert real_sess is not None

    class _FakeOtherSession:
        def run(self, output_names, input_feed):
            scores, flags, emb, _ = real_sess.run(output_names, input_feed)
            # Force high confidence on class 2 ("Other")
            fake_sp = np.array([[-3.0, -3.0, 4.0]], dtype=np.float32)
            return scores, flags, emb, fake_sp

    monkeypatch.setattr(ml_engine, "_ort_session", _FakeOtherSession())
    with TestClient(app) as client:
        resp = client.post(
            "/api/score-pet-photo",
            files={"file": ("scenery.jpg", _encode_image((224, 224), fmt="JPEG"), "image/jpeg")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["detected_species"] == "Other"
        assert body["non_pet_warning"] is True
        assert body["species_warning"] and "dog or cat" in body["species_warning"].lower()
        assert body["effective_species_filter"] is None

        # Warm inference latency check across 5 calls (median must be < 30 ms)
        png_bytes = _encode_image((224, 224), fmt="PNG")
        latencies = []
        for _ in range(5):
            r = client.post("/api/score-pet-photo", files={"file": ("warm.png", png_bytes, "image/png")})
            assert r.status_code == 200
            latencies.append(r.json()["inference_ms"])
        assert float(np.median(latencies)) < 30.0, f"Warm vision latency too high: {latencies}"


def test_score_pet_photo_edge_cases_never_500() -> None:
    """Verify renamed .txt, corrupt bytes, empty file, >5MB file -> 422; 1x1 image -> clean 200."""
    with TestClient(app) as client:
        # 1) Text file disguised as .jpg
        r_txt = client.post(
            "/api/score-pet-photo",
            files={"file": ("fake.jpg", b"This is plain text pretending to be a JPEG!", "image/jpeg")},
        )
        assert r_txt.status_code == 422

        # 2) Corrupt JPEG header followed by garbage
        r_corrupt = client.post(
            "/api/score-pet-photo",
            files={"file": ("broken.jpg", b"\xff\xd8\xff\xe0\x00\x10CORRUPT_DATA", "image/jpeg")},
        )
        assert r_corrupt.status_code == 422

        # 3) Empty file
        r_empty = client.post(
            "/api/score-pet-photo",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert r_empty.status_code == 422

        # 4) Oversized file (> 5 MB)
        oversized = b"\x89PNG\r\n\x1a\n" + (b"0" * (5 * 1024 * 1024 + 128))
        r_big = client.post(
            "/api/score-pet-photo",
            files={"file": ("huge.png", oversized, "image/png")},
        )
        assert r_big.status_code == 422

        # 5) 1x1 valid PNG handled gracefully without crashing
        tiny_png = _encode_image((1, 1), fmt="PNG")
        r_tiny = client.post(
            "/api/score-pet-photo",
            files={"file": ("tiny.png", tiny_png, "image/png")},
        )
        assert r_tiny.status_code == 200
        assert r_tiny.json()["low_resolution_warning"] is True


def test_predict_uplift_validation_and_edge_cases() -> None:
    """Verify valid Kaggle/snake_case payloads, SQLi/blank text safety, and 422 rejections."""
    with TestClient(app) as client:
        # Valid Kaggle-style payload with SQL-injection text & blank edge cases
        sqli_payload = {
            "Type": 2,
            "Age": 24,
            "Vaccinated": 2,
            "Dewormed": 2,
            "Sterilized": 2,
            "Health": 2,
            "PhotoAmt": 1,
            "Description": "'; DROP TABLE pets; --",
        }
        r_ok = client.post("/api/predict-uplift", json=sqli_payload)
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert 0.0 <= body["baseline_adoption_prob"] <= 1.0
        assert body["inference_ms"] < 30.0
        assert len(body["bounties"]) >= 1

        # Valid snake_case payload with blank description
        snake_payload = {
            "species": 1,
            "age_months": 6,
            "vaccinated": 2,
            "description": "",
        }
        assert client.post("/api/predict-uplift", json=snake_payload).status_code == 200

        # Invalid negative age -> HTTP 422
        assert client.post("/api/predict-uplift", json={"Type": 1, "Age": -3}).status_code == 422

        # Missing required fields -> HTTP 422
        assert client.post("/api/predict-uplift", json={"Description": "Missing type and age"}).status_code == 422

        # Extra unexpected field rejected cleanly -> HTTP 422
        assert client.post(
            "/api/predict-uplift",
            json={"Type": 1, "Age": 12, "unknown_injection_field": "x"},
        ).status_code == 422


def test_notebook_to_api_parity_under_1e5() -> None:
    """Execute automated parity checker against live FastAPI TestClient."""
    with TestClient(app) as client:
        summary = verify_parity_against_client(
            post_json=lambda path, payload: client.post(path, json=payload),
            post_file=lambda path, file_tuple: client.post(path, files={"file": file_tuple}),
        )
    assert summary["passed"] is True
    assert summary["max_uplift_delta"] < 1e-5
    assert summary["max_vision_delta"] < 1e-5
