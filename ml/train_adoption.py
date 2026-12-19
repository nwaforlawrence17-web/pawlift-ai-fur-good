"""Stage 2: Train leakage-free LightGBM AdoptionSpeed model with GroupKFold(RescuerID).

Benchmarks LightGBM against Dummy and Logistic/Ridge baselines and computes
stratified error analysis across mixed breeds, short descriptions, and low-photo/dark-fur slices.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.preprocessing import NUMERIC_FEATURE_NAMES, extract_descriptions, extract_tabular_matrix

DEFAULT_DATA_PATH = ROOT_DIR / "data" / "raw" / "petfinder-adoption-prediction" / "train" / "train.csv"
ARTIFACT_PATH = ROOT_DIR / "backend" / "models" / "adoption_lgbm.joblib"
METRICS_PATH = ROOT_DIR / "backend" / "models" / "adoption_metrics.json"


def load_kaggle_adoption_csv(csv_path: Path) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Load official PetFinder.my Adoption Prediction train.csv without pandas dependency."""
    records: list[dict[str, Any]] = []
    targets: list[int] = []
    groups: list[str] = []

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            speed = int(float(row["AdoptionSpeed"]))
            records.append(row)
            # Binary target: 1 = Adopted within 30 days (AdoptionSpeed in {0, 1, 2})
            targets.append(1 if speed <= 2 else 0)
            groups.append(str(row.get("RescuerID") or row.get("PetID") or len(groups)))

    return records, np.asarray(targets, dtype=np.int32), np.asarray(groups)


def generate_synthetic_adoption_dataset(
    n_rows: int = 3000, seed: int = 42
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Generate Kaggle-schema synthetic records when official CSVs are not mounted locally."""
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    targets: list[int] = []
    groups: list[str] = []

    desc_snips_good = [
        "Friendly vaccinated puppy rescued near Klang Valley, playful and great with families.",
        "Gentle house-trained tabby cat, dewormed and ready for indoor adoption.",
        "Energetic rescued dog, healthy checkup completed, loves walks and gentle children.",
    ]
    desc_snips_poor = ["", "needs home", "rescued dog"]

    n_rescuers = 180
    rescuer_bias = rng.normal(0.0, 0.35, size=n_rescuers)

    for idx in range(n_rows):
        rescuer_idx = int(rng.integers(0, n_rescuers))
        rescuer_id = f"SYNTH_RESCUER_{rescuer_idx:03d}"
        species = int(rng.choice([1, 2]))
        age = int(rng.choice([2, 3, 5, 8, 12, 18, 24, 36, 48, 72, 96]))
        breed1 = int(rng.choice([307, 265, 266, 179, 205, 109]))
        breed2 = int(rng.choice([0, 0, 307, 266]))
        color1 = int(rng.choice([1, 2, 3, 4, 5, 6, 7]))  # 1=Black, 2=Brown
        vaccinated = int(rng.choice([1, 2, 3], p=[0.42, 0.45, 0.13]))
        dewormed = int(rng.choice([1, 2, 3], p=[0.45, 0.45, 0.10]))
        sterilized = int(rng.choice([1, 2, 3], p=[0.35, 0.55, 0.10]))
        health = int(rng.choice([1, 2, 3], p=[0.80, 0.16, 0.04]))
        photo_amt = int(rng.integers(0, 7))
        fee = int(rng.choice([0, 0, 50, 100, 150]))
        has_good_desc = rng.random() > 0.28
        desc = str(rng.choice(desc_snips_good if has_good_desc else desc_snips_poor))
        photo_quality = float(np.clip(0.32 + 0.10 * min(photo_amt, 5) + rng.normal(0.0, 0.12), 0.05, 0.98))

        logit = (
            -0.35
            + rescuer_bias[rescuer_idx]
            + (0.52 if vaccinated == 1 else -0.18)
            + (0.42 if dewormed == 1 else -0.12)
            + (0.55 if sterilized == 1 else -0.10)
            + (-0.65 if health != 1 else 0.15)
            + 0.14 * min(photo_amt, 5)
            + 0.85 * (photo_quality - 0.5)
            + (0.40 if has_good_desc else -0.35)
            + (-0.014 * min(age, 96))
            + (-0.20 if breed1 == 307 or breed2 > 0 else 0.18)
            + (-0.15 if color1 == 1 else 0.05)
        )
        prob = 1.0 / (1.0 + np.exp(-logit))
        adopted_30d = int(rng.random() < prob)

        records.append(
            {
                "PetID": f"SYNTH_{idx:05d}",
                "RescuerID": rescuer_id,
                "Type": species,
                "Age": age,
                "Breed1": breed1,
                "Breed2": breed2,
                "Gender": int(rng.choice([1, 2, 3])),
                "Color1": color1,
                "Color2": int(rng.choice([0, 2, 7])),
                "Color3": 0,
                "MaturitySize": int(rng.choice([1, 2, 3])),
                "FurLength": int(rng.choice([1, 2, 3])),
                "Vaccinated": vaccinated,
                "Dewormed": dewormed,
                "Sterilized": sterilized,
                "Health": health,
                "Quantity": 1,
                "Fee": fee,
                "VideoAmt": int(rng.random() < 0.08),
                "PhotoAmt": photo_amt,
                "Description": desc,
                "photo_quality_proxy": photo_quality,
            }
        )
        targets.append(adopted_30d)
        groups.append(rescuer_id)

    return records, np.asarray(targets, dtype=np.int32), np.asarray(groups)


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute classification discrimination and calibration metrics."""
    clipped = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, clipped)), 5),
        "pr_auc": round(float(average_precision_score(y_true, clipped)), 5),
        "log_loss": round(float(log_loss(y_true, clipped)), 5),
        "brier": round(float(brier_score_loss(y_true, clipped)), 5),
    }


def _slice_error_analysis(
    x_tab: np.ndarray, y_true: np.ndarray, y_prob: np.ndarray
) -> dict[str, dict[str, float | int]]:
    """Evaluate LightGBM OOF performance on challenging real-world slices."""
    idx_breed1 = NUMERIC_FEATURE_NAMES.index("Breed1")
    idx_breed2 = NUMERIC_FEATURE_NAMES.index("Breed2")
    idx_desc_len = NUMERIC_FEATURE_NAMES.index("desc_len")
    idx_photo_amt = NUMERIC_FEATURE_NAMES.index("PhotoAmt")
    idx_color1 = NUMERIC_FEATURE_NAMES.index("Color1")

    slices = {
        "overall": np.ones(len(y_true), dtype=bool),
        "mixed_breed": (x_tab[:, idx_breed2] > 0) | (x_tab[:, idx_breed1] == 307),
        "short_or_missing_description": x_tab[:, idx_desc_len] < 20,
        "low_photo_count_le_1": x_tab[:, idx_photo_amt] <= 1,
        "dark_coat_proxy_color1_black_brown": np.isin(x_tab[:, idx_color1], [1.0, 2.0]),
    }

    report: dict[str, dict[str, float | int]] = {}
    for name, mask in slices.items():
        count = int(mask.sum())
        if count < 20 or len(np.unique(y_true[mask])) < 2:
            report[name] = {"count": count, "insufficient_class_variety": 1}
            continue
        metrics = _compute_metrics(y_true[mask], y_prob[mask])
        metrics["count"] = count
        metrics["positive_rate"] = round(float(y_true[mask].mean()), 4)
        report[name] = metrics
    return report


def _build_monotone_constraints(n_svd: int = 16) -> list[int]:
    """Domain-grounded monotonic constraints to prevent Simpson's Paradox counterfactual inversions."""
    constraints = [0] * (len(NUMERIC_FEATURE_NAMES) + n_svd)
    pos_features = ("PhotoAmt", "care_completeness", "photo_quality_proxy")
    neg_features = ("Health",)  # 1=Healthy, 2=Minor Injury, 3=Serious Injury
    for fname in pos_features:
        constraints[NUMERIC_FEATURE_NAMES.index(fname)] = 1
    for fname in neg_features:
        constraints[NUMERIC_FEATURE_NAMES.index(fname)] = -1
    return constraints


def train_and_export(
    data_csv: Path | None = None,
    synthetic_fallback: bool = False,
    n_splits: int = 5,
    use_monotonic: bool = True,
) -> dict[str, Any]:
    """Run GroupKFold(RescuerID) CV benchmarks and export production LightGBM bundle."""
    target_csv = data_csv or DEFAULT_DATA_PATH
    if target_csv.exists():
        records, y, groups = load_kaggle_adoption_csv(target_csv)
        data_source = "kaggle_official"
    elif synthetic_fallback:
        records, y, groups = generate_synthetic_adoption_dataset(n_rows=3000, seed=42)
        data_source = "synthetic_kaggle_distribution"
    else:
        raise FileNotFoundError(
            f"Kaggle CSV not found at {target_csv}. Place official Kaggle data there "
            "or pass --synthetic-fallback for local smoke artifact generation."
        )

    x_tab = extract_tabular_matrix(records)
    descriptions = extract_descriptions(records)

    gkf = GroupKFold(n_splits=n_splits)
    oof_dummy = np.zeros(len(y), dtype=np.float64)
    oof_ridge = np.zeros(len(y), dtype=np.float64)
    oof_lgbm = np.zeros(len(y), dtype=np.float64)
    oof_lgbm_mono = np.zeros(len(y), dtype=np.float64)

    monotone_constraints = _build_monotone_constraints(n_svd=16)

    lgbm_params = dict(
        n_estimators=140,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=35,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(x_tab, y, groups=groups)):
        # Strict RescuerID separation check to guarantee zero group leakage
        tr_rescuers = set(groups[tr_idx].tolist())
        va_rescuers = set(groups[va_idx].tolist())
        assert tr_rescuers.isdisjoint(va_rescuers), f"RescuerID leakage in fold {fold_idx}"

        tfidf = TfidfVectorizer(max_features=200, ngram_range=(1, 2), min_df=2)
        svd = TruncatedSVD(n_components=16, random_state=42)
        tr_desc = [descriptions[i] for i in tr_idx]
        va_desc = [descriptions[i] for i in va_idx]

        x_tr_svd = svd.fit_transform(tfidf.fit_transform(tr_desc)).astype(np.float32)
        x_va_svd = svd.transform(tfidf.transform(va_desc)).astype(np.float32)

        x_tr = np.hstack([x_tab[tr_idx], x_tr_svd])
        x_va = np.hstack([x_tab[va_idx], x_va_svd])

        dummy = DummyClassifier(strategy="prior")
        dummy.fit(x_tr, y[tr_idx])
        oof_dummy[va_idx] = dummy.predict_proba(x_va)[:, 1]

        ridge = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RidgeClassifier(alpha=10.0, random_state=42)),
        ])
        ridge.fit(x_tr, y[tr_idx])
        raw_margin = ridge.decision_function(x_va)
        oof_ridge[va_idx] = 1.0 / (1.0 + np.exp(-raw_margin))

        lgbm = LGBMClassifier(**lgbm_params)
        lgbm.fit(x_tr, y[tr_idx])
        oof_lgbm[va_idx] = lgbm.predict_proba(x_va)[:, 1]

        lgbm_mono = LGBMClassifier(**lgbm_params, monotone_constraints=monotone_constraints)
        lgbm_mono.fit(x_tr, y[tr_idx])
        oof_lgbm_mono[va_idx] = lgbm_mono.predict_proba(x_va)[:, 1]

    benchmarks = {
        "dummy_prior": _compute_metrics(y, oof_dummy),
        "ridge_l2_baseline": _compute_metrics(y, oof_ridge),
        "lightgbm_tabular_text": _compute_metrics(y, oof_lgbm),
        "lightgbm_monotonic_counterfactual": _compute_metrics(y, oof_lgbm_mono),
    }
    primary_oof = oof_lgbm_mono if use_monotonic else oof_lgbm
    error_slices = _slice_error_analysis(x_tab, y, primary_oof)

    # Fit final production bundle on full dataset
    final_tfidf = TfidfVectorizer(max_features=200, ngram_range=(1, 2), min_df=2)
    final_svd = TruncatedSVD(n_components=16, random_state=42)
    x_full_svd = final_svd.fit_transform(final_tfidf.fit_transform(descriptions)).astype(np.float32)
    x_full = np.hstack([x_tab, x_full_svd])

    final_params = dict(lgbm_params)
    if use_monotonic:
        final_params["monotone_constraints"] = monotone_constraints
    final_model = LGBMClassifier(**final_params)
    final_model.fit(x_full, y)

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": final_model,
        "tfidf": final_tfidf,
        "svd": final_svd,
        "numeric_feature_names": list(NUMERIC_FEATURE_NAMES),
        "data_source": data_source,
        "use_monotonic": bool(use_monotonic),
        "target_definition": "Adopted within 30 days (AdoptionSpeed <= 2)",
    }
    joblib.dump(bundle, ARTIFACT_PATH, compress=3)

    report = {
        "data_source": data_source,
        "num_samples": int(len(y)),
        "num_rescuer_groups": int(len(set(groups.tolist()))),
        "cv_strategy": f"{n_splits}-fold GroupKFold(RescuerID)",
        "exported_model": "lightgbm_monotonic_counterfactual" if use_monotonic else "lightgbm_tabular_text",
        "benchmarks": benchmarks,
        "error_analysis_slices": error_slices,
        "artifact_size_mb": round(ARTIFACT_PATH.stat().st_size / (1024 * 1024), 4),
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PawLift AdoptionSpeed LightGBM model.")
    parser.add_argument("--data-csv", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--synthetic-fallback", action="store_true")
    args = parser.parse_args()

    report = train_and_export(data_csv=args.data_csv, synthetic_fallback=args.synthetic_fallback)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
