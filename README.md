# PawLift — Visibility Arbitrage & Counterfactual Adoption Uplift

**Built for the PetFinder.my – AI Fur Good Kaggle Hackathon** (MIT Licensed).

PawLift converts pet-owner photo moments and shelter care gaps into measurable **30-day adoption probability upgrades** using CPU-only ML (`LightGBM` + `INT8 MobileNetV3-Small ONNX` + `numpy`), Neon PostgreSQL double-entry accounting, and browser-side HTML5 Canvas rendering (`$0` server image-gen or LLM/Vision API costs).

---

## Key Features
- **Shelter Uplift Feed (`/`):** Active rescue pets ranked by counterfactual `ΔP(Adopted ≤ 30d) / cost_usd` with interactive What-If micro-bounty toggles.
- **PawScore & Shelter Twin Studio (`/studio`):** `<10 ms` CPU Pawpularity scoring (`0–100`), 12 composition flags, client-side HTML5 Canvas Collector Cards, 128-d cosine Shelter Twin matching, and `$1.00` simulated share matches.
- **Rescuer Intake Portal (`/submit`):** Live counterfactual bounty generation with perceptual hash (`pHash`) and TF-IDF duplicate-appeal quarantine.
- **1-Line Embeddable Widget (`/widget-demo`):** Drop-in `<script src="/embed/pawlift-widget.js" data-pet-id="SYNTH-PET-001"></script>` Shadow DOM widget for partner listings.
- **CareCard Emergency Kit (`/carecard`):** `$3.00` simulated QR Lost-Pet Emergency PNG + itemized annual vet/care budget routing **80% of net proceeds (`$2.09`)** to the Shelter Twin.
- **Live Impact & Cost Telemetry (`/impact`):** Real-time ACID double-entry ledger reconciliation (`DEBIT == CREDIT`), anti-abuse audit counts, live RSS RAM vs. `400 MB` ceiling, and `$3.19 / 1,000 MAU` operating cost breakdown.

---

## Quickstart (Local Development)
```powershell
cd pawlift
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
Copy-Item .env.example .env  # Add your Neon DATABASE_URL
.\.venv\Scripts\python.exe -m scripts.seed_db
.\.venv\Scripts\uvicorn.exe backend.main:app --reload
```
Open `http://127.0.0.1:8000` in your browser.

### Verify Tests & Notebook-to-API Parity
```powershell
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe -m scripts.check_parity
```

### Offline ML Training & Kaggle Notebook
See [ml/pawlift_kaggle_notebook.ipynb](ml/pawlift_kaggle_notebook.ipynb) and [ml/error_analysis.md](ml/error_analysis.md). All production model artifacts in `backend/models/` total **`1.30 MB`** (`< 25 MB` budget).

### Cloud Deployment (Fly.io / Render + Neon Postgres)
- **Fly.io:** `fly launch --copy-config` (uses [fly.toml](fly.toml) in `sin` region, `512 MB` RAM, slim multi-stage [Dockerfile](Dockerfile)) + `fly secrets set DATABASE_URL=... SECRET_SALT=...`.
- **Render:** Connect repository using [render.yaml](render.yaml).
- **Disclosure:** All checkouts, sponsor pools, and Stripe fees (`2.9% + $0.30`) operate strictly in a **Simulated Sandbox (No Real Charge)**.
