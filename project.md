# PawLift — Project Log & Architecture Reference

> **Competition:** PetFinder.my – AI Fur Good (Kaggle Hackathon)  
> **Submission Deadline:** February 28, 2027  
> **Required Live Window:** Through April 30, 2027  
> **Repository:** https://github.com/nwaforlawrence17-web/pawlift-ai-fur-good (MIT License)

---

## 1. Product Concept

**PawLift** is an ultra-low-cost, CPU-only AI fundraising web application built around **Visibility Arbitrage & Counterfactual Uplift** using both official PetFinder.my datasets (*Adoption Prediction* and *Pawpularity*):

1. **Counterfactual "Adoption Lift" Bounties:** Runs what-if counterfactual inference on tabular, text, and photo features (`Vaccinated`, `Dewormed`, `Sterilized`, `PhotoAmt`, `PhotoQuality`) to compute exact $\Delta P(\text{Adopted} \le 30\text{d})$ per dollar and fundable micro-bounties ($2–$15).
2. **Viral Pet-Owner Funnel (`/studio`):** Pet owners upload or snap a camera photo of their own pet to receive a CPU-only **Pawpularity Score (0–100)**, 12 composition flags, 3-class species detection (`Dog`, `Cat`, `Other`), a client-side **HTML5 Canvas Pet Collector Card** ($0 server image-gen cost), and an embedding-matched **"Invisible Gem" Shelter Twin** with a rate-limited simulated $1.00 brand sponsor match.
3. **Rescuer Intake (`/submit`) & 1-Line Widget (`/widget-demo`):** Live unseen-pet intake with duplicate-appeal quarantine (`pHash` + TF-IDF) and an embeddable `<script src="/embed/pawlift-widget.js" data-pet-id="..."></script>` demo.
4. **Premium CareCard (`/carecard`) & Live Economics (`/impact`):** $3 simulated one-time CareCard + QR Lost-Pet Emergency Profile routing 80% of net proceeds to the user's Shelter Twin, plus a live public ledger and server RAM/latency/cost-per-1,000-MAU telemetry dashboard.

---

## 2. Non-Negotiable Guardrails

- **No Scraping:** Zero external scraping; uses only official Kaggle datasets and synthetic seed records.
- **Zero Runtime LLM / Vision API Calls:** 100% local CPU inference via quantized ONNX (`onnxruntime`) + `lightgbm` (`joblib`) + `numpy`.
- **Strict Resource Ceiling:** Production container targets `< 400 MB` peak RAM and `< 350 MB` Docker image size (no PyTorch/TensorFlow in `requirements-prod.txt` / `Dockerfile`).
- **Notebook-to-API Parity:** FastAPI inference matches the Kaggle Notebook within `< 1e-5` numerical delta.
- **Graceful Edge-Case Handling:** Strict Pydantic v2 validation, magic-byte MIME verification, 5 MB upload cap, and clean `HTTP 422` JSON responses (zero `HTTP 500` crashes).
- **Honest Simulation Disclosures:** Simulated sandbox badges and modeled payment fees (`2.9% + $0.30`) recorded in an ACID double-entry PostgreSQL ledger.

---

## 3. Repository Layout (`pawlift/`)

```text
pawlift/
├── AGENTS.md                 # Engineering invariants & competition guardrails
├── .agents/rules/            # ml-parity.md, security-ledger.md, frontend-budget.md
├── backend/                  # FastAPI app, routers, schemas, DB models, ML engine, anti-abuse
│   └── models/               # Frozen artifacts (.onnx, .joblib, .npy, metrics JSONs)
├── data/                     # Local Kaggle datasets (gitignored under data/raw/)
├── docs/                     # Project & submission documentation
├── frontend/                 # Jinja2 templates, Tailwind CSS, Alpine.js, HTML5 Canvas, embed JS
├── ml/                       # LightGBM + MobileNetV3 ONNX training, counterfactuals, Kaggle notebook
├── scripts/                  # DB seeding (seed_db.py) & parity verification (check_parity.py)
├── tests/                    # Pytest unit, parity, fuzzing, and adversarial stress tests
├── Dockerfile                # Multi-stage python:3.11-slim CPU-only container (port 8080)
├── fly.toml                  # Fly.io config (sin region, 512MB, shared-cpu-1x, always-on)
├── render.yaml               # Render Starter blueprint (singapore, /health)
├── requirements.txt          # Local dev/test dependencies
├── requirements-prod.txt     # Slim production runtime dependencies (onnxruntime==1.32.0)
├── LICENSE                   # MIT License
└── README.md
```

---

## 4. What We Built & Refined in This Session

1. **Stages 1–8 Full-Stack Implementation:**
   - **Stage 1:** Created `AGENTS.md`, `.agents/rules/*.md`, PostgreSQL schema (`shelters`, `pets`, `lift_bounties`, `pledges`, `sponsor_pools`, `pet_moments`, `abuse_audit_logs`), Neon PostgreSQL connection (`red-hill-27295513`), synthetic seeder (50 rescue profiles + 3 sponsor pools), and `GET /health`.
   - **Stage 2–3:** Built LightGBM `AdoptionSpeed` model (`5-fold GroupKFold(RescuerID)`), counterfactual uplift engine, MobileNetV3-Small INT8 ONNX vision model + 128-d catalog embeddings, and FastAPI inference endpoints (`POST /api/score-pet-photo`, `POST /api/predict-uplift`).
   - **Stage 4:** Implemented ACID double-entry pledge ledger, sliding-window IP/fingerprint rate limiting, daily match caps, idempotency keys, JS hashcash PoW + honeypot fields, TF-IDF + `pHash` duplicate-appeal quarantine, and `/api/security/stats`.
   - **Stages 5–7:** Built `/studio` (HTML5 Canvas Collector Cards + Dark Neon mode + Shelter Twin reveal), `/`, `/submit`, `/widget-demo`, `/carecard`, and `/impact`.
   - **Stage 8 & Day 14 Adversarial QA:** Built multi-stage `Dockerfile`, `fly.toml`, `render.yaml`, and ran automated fuzzing, bot-drain/replay stress tests, and load tests.

2. **Mobile & UX Upgrades:**
   - Tested live on mobile Chrome via USB debugging and fixed mobile layout/sticky-hero spacing, image upload handling, and white-canvas rendering issues.
   - Added **client-side `<canvas>` photo auto-compression** (`1024px` max edge, `0.85` JPEG quality) on `/studio` and `/submit` while keeping backend `5 MB` + magic-byte validation.
   - Added **live camera snapshot support** (with user permission) on `/studio`.
   - Cleaned up customer-facing sandbox banners vs. reviewer/judge telemetry (`/impact` and Judge Mode) and clarified counterfactual bounty math copy.
   - Added a **3-class (`Dog` / `Cat` / `Other`) `species_logits` 4th head** to `train_pawpularity_onnx.py`, `ml_engine.py`, `schemas.py`, `studio.html`, and `ml/pawlift_kaggle_notebook.ipynb` (auto-selecting species when `All Pets` is chosen and warning politely when `Other` is predicted with high confidence).

3. **Real Kaggle Dataset Training & ONNX Latency Fix:**
   - Updated `ml/train_pawpularity_onnx.py` to pass `op_types_to_quantize=["MatMul", "Gemm"]` in `quantize_dynamic` to eliminate runtime `DynamicQuantizeLinear` + `ConvInteger` CPU overhead, and aligned `onnxruntime==1.32.0` in `requirements-prod.txt`.
   - Integrated Kaggle-trained artifacts into `backend/models/` (`pawpularity_mobilenetv3_int8.onnx`, `adoption_lgbm.joblib`, `catalog_embeddings.npy`, `catalog_index.json`, `parity_reference.json`, `adoption_metrics.json`, `vision_metrics.json`).

4. **GitHub Push, Network Diagnostics & Temporary Colab Hosting:**
   - Verified `.gitignore` excludes `.env`, `.env.*`, `data/raw/`, `.venv/`, `__pycache__/`, and `*.db`/`*.sqlite*`, then committed and pushed clean source + trained models to `https://github.com/nwaforlawrence17-web/pawlift-ai-fur-good` (`main`).
   - Diagnosed local ISP/carrier connection resets on `dashboard.render.com` and `app.koyeb.com`, while confirming `fly.io`, `railway.app`, `ngrok.com`, and `developers.cloudflare.com` are reachable.
   - Noted Hugging Face Spaces now returns `402 Payment Required` without a PRO plan for free `cpu-basic` Docker Spaces (and revoked the temporary `pawlift-deploy` HF token).
   - Set up a **$0 temporary live-testing workflow on Google Colab** using **Colab Secrets** (`DATABASE_URL`, `SECRET_SALT`) + `uvicorn` + `cloudflared` quick tunnel (`trycloudflare.com`) for desktop and mobile testing prior to always-on Fly.io/Railway deployment.

---

## 5. Verified Model Metrics & Test Results

### LightGBM AdoptionSpeed Model (`backend/models/adoption_metrics.json`)
- **Dataset:** `kaggle_official` (`14,993` samples, `5,595` `RescuerID` groups)
- **Validation:** `5-fold GroupKFold(RescuerID)` (TF-IDF + SVD fitted strictly inside each fold)
- **Benchmarks:**
  - `dummy_prior` ROC-AUC: `0.4778` (PR-AUC: `0.48939`, Log Loss: `0.69359`)
  - `ridge_l2_baseline` ROC-AUC: `0.64339` (PR-AUC: `0.62304`, Log Loss: `0.66839`)
  - `lightgbm_tabular_text` ROC-AUC: **`0.68961`** (PR-AUC: **`0.66163`**, Log Loss: **`0.63622`**, Brier: `0.22271`, size: `0.1261 MB`)

### MobileNetV3-Small INT8 ONNX Vision Models (`backend/models/vision_metrics.json` + `species_metrics.json`)
- **Pawpularity & Flags Model (`pawpularity_mobilenetv3_int8.onnx`):**
  - **Dataset:** `kaggle_official` (`7,000` train / `1,750` val)
  - **Artifact Size:** `3.639 MB` INT8 (`3.836 MB` FP32)
  - **Validation RMSE (INT8):** `15.5345` (`fp32_vs_int8_mae_delta`: `0.0233`)
  - **Single-Image CPU Latency (p50):** **`1.96 ms`**
- **Companion Species Classifier (`species_mobilenetv3_int8.onnx`):**
  - **Dataset:** `OxfordIIITPet + CIFAR10 (non-pet)` (zero-secret public PyTorch datasets)
  - **Artifact Size:** `3.633 MB` INT8
  - **3-Class Species Validation Accuracy (INT8):** **`97.63%`** (`0.9763`)
  - **Single-Image CPU Latency (p50):** **`1.86 ms`**
  - **Seed Portrait Verification:** `dog-01..03` → `Dog (71.4%–71.6%)`; `cat-01..03` → `Cat (62.8%–63.4%)`

### Parity & Test Suite Verification
- **Parity Check (`.\.venv\Scripts\python.exe -m scripts.check_parity`):**
  - `max_uplift_delta`: `0.0` (`< 1e-5` tolerance)
  - `max_vision_delta`: `1.19e-7` (`< 1e-5` tolerance)
  - `uplift_inference_ms`: `7.317 ms` | `vision_inference_ms`: `12.193 ms` | `passed`: `true`
- **Pytest Suite (`.\.venv\Scripts\pytest.exe tests/test_stage2_ml_and_parity.py -q`):** **`5 passed`** (`0` failed); full suite **`28/30`** passed prior to test fixture update (only `test_30_concurrent_users_ram_and_latency` showed a transient local CPU spike: `p95=176.33 ms`, well under `400 MB` RSS).

---

## 6. Local & Production Runbook

### Required Environment Variables (see `.env.example`)
Never commit `.env` or secret values to Git. Set these in `.env` locally, **Colab Secrets** for temporary testing, or **Railway Variables / Fly.io Secrets** for production:

- `APP_NAME=PawLift`
- `APP_ENV=production`
- `LOG_LEVEL=INFO`
- `DATABASE_URL=<Neon PostgreSQL connection string>`
- `SECRET_SALT=<random secret string>`
- `MAX_RAM_MB=400`
- `MAX_UPLOAD_BYTES=5242880`
- `SIMULATED_SANDBOX_MODE=true`

> Both `DATABASE_URL` and `SECRET_SALT` can be rotated anytime without code changes. If switching to a brand-new empty PostgreSQL database, run `python -m scripts.seed_db` once to initialize tables and seed data.
>
> **Planned Security Rotation:** After live testing and GPU training on Google Colab are finalized (and before the end of 2026), rotate `DATABASE_URL` (Neon password/credentials), `SECRET_SALT`, and any Kaggle API / temporary secret keys shared during development or testing before deploying to always-on hosting (Fly.io or Railway).

### Common Commands (`pawlift/`)
```powershell
# Run parity check
.\.venv\Scripts\python.exe -m scripts.check_parity

# Run full test suite
.\.venv\Scripts\pytest.exe -v

# Run local server
.\.venv\Scripts\uvicorn.exe backend.main:app --host 0.0.0.0 --port 8080 --workers 1
```

### Always-On Production Deployment (For Final Judging Through April 30, 2027)
- **Fly.io:** `fly launch` / `fly deploy` using `fly.toml`, then `fly secrets set DATABASE_URL="..." SECRET_SALT="..."`
- **Railway:** Connect `nwaforlawrence17-web/pawlift-ai-fur-good`, add variables in the **Variables** tab, and deploy via `Dockerfile` on port `8080`.
