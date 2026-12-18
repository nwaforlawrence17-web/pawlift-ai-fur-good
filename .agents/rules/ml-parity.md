---
trigger: model_decision
description: Rules for training, counterfactual uplift calculation, ONNX INT8 export, and <1e-5 Notebook-to-API parity.
---

# ML Pipeline & Notebook-to-API Parity Rules

1. **Leakage-Free Cross-Validation:** Always split `Adoption Prediction` data using `GroupKFold(n_splits=5)` grouped strictly by `RescuerID`. Benchmark LightGBM against Dummy and Ridge baselines and log honest error analysis (mixed breeds, missing descriptions, dark-fur/low-light photos).
2. **Artifact Budget (<25 MB Total):** Export the Pawpularity + 12-flag vision model as quantized INT8 ONNX (`~10 MB`), the LightGBM tabular+text model + TF-IDF/preprocessing pipeline via `joblib`, and normalized 128-d catalog embeddings as a `<2 MB` `.npy` file in `/backend/models/`.
3. **Exact Preprocessing Reuse:** Share or mirror identical image resizing, normalization, tokenization, and feature engineering between `/ml/` and `/backend/`. Never drift preprocessing constants.
4. **Numerical Parity Gate (`< 1e-5`):** Every model update must pass `scripts/check_parity.py` verifying `max(abs(api_output - notebook_output)) < 1e-5` across tabular, counterfactual uplift, and ONNX vision predictions.
5. **Counterfactual Realism:** Only flip actionable care/photo features (`Vaccinated`, `Dewormed`, `Sterilized`, `PhotoAmt`, `PhotoQuality`/composition flags) using realistic micro-bounty costs (`$2–$15`).
