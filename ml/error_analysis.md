# PawLift ML Error Analysis & Validation Report

## 1. Leakage Prevention Strategy
- **Grouped Cross-Validation (`GroupKFold(n_splits=5)` by `RescuerID`):** A single shelter or rescuer frequently uploads dozens of pets with near-identical photography styles, templated descriptions, and identical intake care policies. Random K-Fold splits leak rescuer identity across train and validation sets, inflating ROC-AUC artificially. Grouping strictly by `RescuerID` forces every validation fold to generalize to unseen shelters (`set(train_rescuers).isdisjoint(val_rescuers)` asserted per fold).
- **In-Fold Text Vectorization:** `TfidfVectorizer(max_features=200, ngram_range=(1, 2), min_df=2)` and `TruncatedSVD(n_components=16)` are fitted strictly on each fold's training split before transforming the validation split.

## 2. Benchmark Comparison (Dummy vs. Ridge vs. LightGBM)
Results below are from `backend/models/adoption_metrics.json` (`data_source: synthetic_kaggle_distribution`, `n=3,000`, `180` RescuerID groups, `5-fold GroupKFold`):

| Model | ROC-AUC | PR-AUC | LogLoss | Brier |
| :--- | :---: | :---: | :---: | :---: |
| DummyClassifier (Prior) | 0.47776 | 0.53759 | 0.68815 | 0.24750 |
| RidgeClassifier (L2 Baseline) | 0.72083 | 0.74556 | 0.63236 | 0.22042 |
| LightGBM (Tabular + TF-IDF SVD) | 0.70894 | 0.73454 | **0.61933** | **0.21503** |

*Note: On the local synthetic smoke distribution, LightGBM achieves the best probability calibration (`LogLoss 0.61933`, `Brier 0.21503`), which is critical for accurate counterfactual `ΔP(Adopted ≤ 30d)` estimation. Re-run `python -m ml.train_adoption` in Colab Pro / Kaggle Notebook once official PetFinder.my CSVs are mounted in `data/raw/` to record competition dataset scores.*

## 3. Honest Failure-Mode & Slice Error Analysis (Out-of-Fold LightGBM)
Observed per-slice OOF metrics from `backend/models/adoption_metrics.json`:

| Slice | Count | Positive Rate | ROC-AUC | PR-AUC | LogLoss | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Overall OOF | 3,000 | 0.5523 | 0.70894 | 0.73454 | 0.61933 | 0.21503 |
| Mixed Breed (`Breed1==307` or `Breed2>0`) | 1,752 | 0.5285 | 0.70442 | 0.70999 | 0.62638 | 0.21817 |
| Short/Missing Description (`desc_len < 20`) | 830 | 0.4663 | 0.71653 | 0.65490 | 0.62067 | 0.21506 |
| Low Photo Count (`PhotoAmt <= 1`) | 888 | 0.4471 | **0.67875** | **0.62796** | **0.63778** | **0.22345** |
| Dark Coat Proxy (`Color1 in {1, 2}`) | 880 | 0.5364 | 0.72822 | 0.74361 | 0.60898 | 0.21021 |

**Key Takeaways:**
1. **Low-Photo & Poor-Visibility Listings (`PhotoAmt <= 1`):** This is the hardest slice (`ROC-AUC 0.67875`, `PR-AUC 0.62796`, `Brier 0.22345`). Single-photo listings lack visual proof of temperament and coat health, lowering both baseline adoption rate (`44.7%` vs `55.2%`) and model confidence—directly motivating PawLift's `$3` Clear-Eye Photo Retake micro-bounty.
2. **Mixed Breeds (`n=1,752`):** Slightly lower PR-AUC (`0.70999` vs `0.73454` overall) because mixed-breed adopters rely heavily on photo composition and narrative cues rather than breed codes.
3. **Short or Missing Descriptions (`n=830`):** Lower PR-AUC (`0.65490`) and lower baseline adoption rate (`46.6%`) when TF-IDF+SVD features are uninformative; highlights why rescuer intake should prompt for concrete temperament details.
4. **Dark-Fur / Low-Light Photos (Real Kaggle Failure Mode):** In official PetFinder.my photos, dark coats under poor indoor shelter lighting often lose eye/face contrast (`Eyes=0`, `Blur=1`), suppressing Pawpularity predictions. PawLift treats low visual contrast as a fixable photo-retake opportunity rather than a permanent pet penalty.

## 4. Counterfactual Assumptions & Limitations
- Counterfactual predictions measure **observational associational shift** conditioned on listing attributes rather than a randomized controlled trial (RCT).
- Actionable interventions are capped at realistic micro-bounty costs (`$3–$15`) and constrained to physically plausible transitions (e.g., `Sterilized` is only suggested for pets `Age >= 6` months).

## 5. INT8 Quantization & Vision Telemetry
Observed metrics from `backend/models/vision_metrics.json` (`QDQ INT8` MobileNetV3-Small):
- **Model Size:** `3.835 MB` (FP32) -> **`1.165 MB`** (QDQ INT8)
- **CPU Inference Latency:** **`3.71 ms` p50** per `224x224` image (`onnxruntime` `CPUExecutionProvider`)
- **Quantization Drift:** `fp32_vs_int8_mae_delta = 0.0` (at 4 decimals) on validation batch (`val_rmse_int8 = 14.3037` on synthetic data)
- **Catalog Embeddings:** `50 × 128` L2-normalized `float32` matrix (`25.12 KB`, max unit-norm deviation `1e-07`).
