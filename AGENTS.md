# PawLift — Always-On Engineering Invariants & Competition Rules

You are building **PawLift** for the **PetFinder.my – AI Fur Good** Kaggle Hackathon.
Every change across ML, backend, database, frontend, and deployment MUST obey these 7 non-negotiable guardrails:

1. **NO SCRAPING:** Never scrape `PetFinder.my` or any external site (instant disqualification). Use only official Kaggle competition/starter datasets (`Adoption Prediction` + `Pawpularity`) and synthetic seed records derived from their distributions.
2. **ZERO RUNTIME LLM / VISION API CALLS:** All live inference must run locally on CPU using quantized ONNX (`onnxruntime`) + `lightgbm` (`joblib`) + `numpy`. Zero per-request external token or vision API costs.
3. **STRICT RESOURCE CEILING:** The production container must stay under **400 MB peak RAM** and **<350 MB Docker image size**. Never install PyTorch or TensorFlow in the production Dockerfile; train offline (Colab Pro / Kaggle Notebook) and commit only `<25 MB` total exported artifacts to `/backend/models/`.
4. **NOTEBOOK-TO-API PARITY:** FastAPI inference endpoints must execute the exact exported models and preprocessing logic from the reproducible Kaggle Notebook, verified to `< 1e-5` numerical delta.
5. **GRACEFUL EDGE-CASE HANDLING:** Enforce strict Pydantic v2 validation, true MIME-type inspection, and 5 MB image upload caps. Corrupt files, oversized payloads, missing fields, negative ages, or SQL-injection strings must return clean **HTTP 422 JSON** responses—never HTTP 500 crashes.
6. **HONEST SIMULATION DISCLOSURES:** Every checkout, sponsor pool, and payout UI must display a `"Simulated Sandbox (No Real Charge)"` badge and record realistic payment fees (`2.9% + $0.30`) in the database ledger.
7. **OPEN-SOURCE COMPLIANCE:** Keep all code clean and MIT-licensed. Never commit hardcoded secrets, API keys, `.env` files, or personal credentials to Git.

## Architecture & Stage Discipline
- **Backend:** Python 3.11+, FastAPI, Pydantic v2, SQLAlchemy async + Neon PostgreSQL (`asyncpg`), `onnxruntime`, `lightgbm`, `Pillow`, `imagehash`.
- **Frontend:** Server-rendered Jinja2 HTML5 + Tailwind CSS + Alpine.js + client-side HTML5 Canvas (zero heavy SPA build tools).
- **Money Precision:** Store all currency values in integer USD cents (`BIGINT`/`INTEGER`); never use floats for ledger arithmetic.
