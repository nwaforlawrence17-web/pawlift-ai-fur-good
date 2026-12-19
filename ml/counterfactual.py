"""Counterfactual Uplift Engine for PawLift micro-bounty ROI calculation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ml.preprocessing import extract_descriptions, extract_tabular_matrix


@dataclass(frozen=True)
class InterventionSpec:
    """Defines an actionable care or photo intervention and its micro-bounty cost."""

    bounty_type: str
    title: str
    cost_cents: int
    explanation_template: str


INTERVENTION_CATALOG: tuple[InterventionSpec, ...] = (
    InterventionSpec(
        bounty_type="vaccination",
        title="Core Vaccine Pack",
        cost_cents=600,
        explanation_template=(
            "Completing core vaccinations raises predicted 30-day adoption odds "
            "from {before_pct:.1f}% to {after_pct:.1f}% (+{delta_pct:.1f} pts for ${cost_usd:.2f})."
        ),
    ),
    InterventionSpec(
        bounty_type="deworming",
        title="Deworming & Flea Course",
        cost_cents=500,
        explanation_template=(
            "Verified deworming treatment increases predicted 30-day adoption odds "
            "from {before_pct:.1f}% to {after_pct:.1f}% (+{delta_pct:.1f} pts for ${cost_usd:.2f})."
        ),
    ),
    InterventionSpec(
        bounty_type="sterilization",
        title="Spay / Neuter Voucher",
        cost_cents=1500,
        explanation_template=(
            "Pre-adoption sterilization increases predicted 30-day adoption odds "
            "from {before_pct:.1f}% to {after_pct:.1f}% (+{delta_pct:.1f} pts for ${cost_usd:.2f})."
        ),
    ),
    InterventionSpec(
        bounty_type="photo_retake",
        title="Clear-Eye Studio Photo Retake",
        cost_cents=300,
        explanation_template=(
            "Adding clear daylight eye-level photos raises predicted 30-day adoption odds "
            "from {before_pct:.1f}% to {after_pct:.1f}% (+{delta_pct:.1f} pts for ${cost_usd:.2f})."
        ),
    ),
    InterventionSpec(
        bounty_type="medical_care",
        title="Vet Clearance & Minor Injury Care",
        cost_cents=1200,
        explanation_template=(
            "Documented vet clearance upgrades health status and lifts predicted 30-day adoption odds "
            "from {before_pct:.1f}% to {after_pct:.1f}% (+{delta_pct:.1f} pts for ${cost_usd:.2f})."
        ),
    ),
)


def build_combined_feature_matrix(
    records: list[dict[str, Any]],
    tfidf_vectorizer: Any,
    svd_transformer: Any,
) -> np.ndarray:
    """Concatenate deterministic tabular features and TF-IDF+SVD text components."""
    x_tab = extract_tabular_matrix(records)
    descriptions = extract_descriptions(records)
    x_tfidf = tfidf_vectorizer.transform(descriptions)
    x_svd = svd_transformer.transform(x_tfidf).astype(np.float32)
    return np.hstack([x_tab, x_svd]).astype(np.float32)


def predict_adoption_probabilities(
    artifact: dict[str, Any],
    records: list[dict[str, Any]],
) -> np.ndarray:
    """Predict P(Adopted <= 30 days) using the exported LightGBM + TF-IDF/SVD artifact."""
    features = build_combined_feature_matrix(
        records=records,
        tfidf_vectorizer=artifact["tfidf"],
        svd_transformer=artifact["svd"],
    )
    probs = artifact["model"].predict_proba(features)[:, 1]
    return np.asarray(probs, dtype=np.float64)


def _apply_intervention(record: dict[str, Any], bounty_type: str) -> dict[str, Any] | None:
    """Return a counterfactual copy of record with the intervention applied, or None if already satisfied."""
    mutated = dict(record)
    if bounty_type == "vaccination":
        if float(mutated.get("Vaccinated", mutated.get("vaccinated", 2))) == 1.0:
            return None
        mutated["Vaccinated"] = 1
        return mutated

    if bounty_type == "deworming":
        if float(mutated.get("Dewormed", mutated.get("dewormed", 2))) == 1.0:
            return None
        mutated["Dewormed"] = 1
        return mutated

    if bounty_type == "sterilization":
        age = float(mutated.get("Age", mutated.get("age_months", 12)))
        if age < 6.0 or float(mutated.get("Sterilized", mutated.get("sterilized", 2))) == 1.0:
            return None
        mutated["Sterilized"] = 1
        return mutated

    if bounty_type == "photo_retake":
        current_photos = float(mutated.get("PhotoAmt", mutated.get("photo_amt", 1)))
        current_quality = mutated.get("photo_quality_proxy")
        if current_quality is None and mutated.get("pawpularity_score") is not None:
            current_quality = float(mutated["pawpularity_score"]) / 100.0
        if current_photos >= 4.0 and (current_quality is not None and float(current_quality) >= 0.85):
            return None
        mutated["PhotoAmt"] = max(4, int(current_photos))
        mutated["photo_quality_proxy"] = 0.90
        return mutated

    if bounty_type == "medical_care":
        if float(mutated.get("Health", mutated.get("health", 1))) == 1.0:
            return None
        mutated["Health"] = 1
        return mutated

    return None


def compute_counterfactual_uplifts(
    artifact: dict[str, Any],
    pet_record: dict[str, Any],
    min_delta: float = 0.001,
) -> dict[str, Any]:
    """Compute exact counterfactual uplift and lift-per-dollar ROI for a pet listing."""
    candidate_records: list[dict[str, Any]] = [dict(pet_record)]
    applicable_specs: list[InterventionSpec] = []

    for spec in INTERVENTION_CATALOG:
        mutated = _apply_intervention(pet_record, spec.bounty_type)
        if mutated is not None:
            candidate_records.append(mutated)
            applicable_specs.append(spec)

    probs = predict_adoption_probabilities(artifact, candidate_records)
    baseline_prob = float(probs[0])

    bounties: list[dict[str, Any]] = []
    positive_specs: list[InterventionSpec] = []
    for idx, spec in enumerate(applicable_specs, start=1):
        after_prob = float(probs[idx])
        delta = round(after_prob - baseline_prob, 6)
        cost_usd = spec.cost_cents / 100.0
        lift_per_dollar = round(delta / cost_usd, 6)
        if delta >= min_delta:
            positive_specs.append(spec)
        bounties.append(
            {
                "bounty_type": spec.bounty_type,
                "title": spec.title,
                "cost_cents": spec.cost_cents,
                "cost_usd": cost_usd,
                "predicted_prob_before": round(baseline_prob, 6),
                "predicted_prob_after": round(after_prob, 6),
                "delta_prob": delta,
                "lift_per_dollar": lift_per_dollar,
                "explanation_text": spec.explanation_template.format(
                    before_pct=baseline_prob * 100.0,
                    after_pct=after_prob * 100.0,
                    delta_pct=max(0.0, delta) * 100.0,
                    cost_usd=cost_usd,
                ),
            }
        )

    bounties.sort(key=lambda item: item["lift_per_dollar"], reverse=True)
    positive_bounties = [b for b in bounties if b["delta_prob"] >= min_delta]
    ranked_bounties = positive_bounties if positive_bounties else bounties

    if len(positive_specs) > 1:
        combined_record = dict(pet_record)
        for spec in positive_specs:
            applied = _apply_intervention(combined_record, spec.bounty_type)
            if applied is not None:
                combined_record = applied
        combined_prob = float(predict_adoption_probabilities(artifact, [combined_record])[0])
        best_single = max(b["predicted_prob_after"] for b in positive_bounties)
        projected_combined = max(combined_prob, best_single)
        total_cost_cents = sum(b["cost_cents"] for b in positive_bounties[:3])
    elif ranked_bounties:
        projected_combined = ranked_bounties[0]["predicted_prob_after"]
        total_cost_cents = ranked_bounties[0]["cost_cents"]
    else:
        projected_combined = baseline_prob
        total_cost_cents = 0

    return {
        "baseline_adoption_prob": round(baseline_prob, 6),
        "projected_combined_prob": round(max(baseline_prob, projected_combined), 6),
        "total_bundle_cost_cents": total_cost_cents,
        "bounties": ranked_bounties,
    }
