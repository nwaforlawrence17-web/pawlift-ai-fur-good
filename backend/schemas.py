"""Pydantic v2 schemas for health checks and Stage 3 CPU ML inference endpoints."""

from __future__ import annotations

import uuid
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Response payload for GET /health reporting DB status and RAM budget."""

    model_config = ConfigDict(extra="forbid")

    status: str
    app_name: str
    environment: str
    simulated_sandbox_mode: bool
    database_connected: bool
    db_latency_ms: float | None = None
    db_error: str | None = None
    memory_rss_mb: float
    memory_ceiling_mb: float
    memory_within_budget: bool


class PredictUpliftRequest(BaseModel):
    """Strict request schema supporting Kaggle PetFinder.my and snake_case keys."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    species: int = Field(
        ...,
        ge=1,
        le=2,
        validation_alias=AliasChoices("Type", "species"),
        description="1=Dog, 2=Cat",
    )
    age_months: int = Field(
        ...,
        ge=0,
        le=360,
        validation_alias=AliasChoices("Age", "age_months"),
        description="Age in months (0-360)",
    )
    breed1: int = Field(
        default=307,
        ge=0,
        le=1000,
        validation_alias=AliasChoices("Breed1", "breed1", "breed1_code"),
    )
    breed2: int = Field(
        default=0,
        ge=0,
        le=1000,
        validation_alias=AliasChoices("Breed2", "breed2", "breed2_code"),
    )
    gender: int = Field(
        default=1,
        ge=1,
        le=3,
        validation_alias=AliasChoices("Gender", "gender"),
    )
    color1: int = Field(
        default=1,
        ge=0,
        le=20,
        validation_alias=AliasChoices("Color1", "color1", "color1_code"),
    )
    color2: int = Field(
        default=0,
        ge=0,
        le=20,
        validation_alias=AliasChoices("Color2", "color2", "color2_code"),
    )
    color3: int = Field(
        default=0,
        ge=0,
        le=20,
        validation_alias=AliasChoices("Color3", "color3", "color3_code"),
    )
    maturity_size: int = Field(
        default=2,
        ge=1,
        le=4,
        validation_alias=AliasChoices("MaturitySize", "maturity_size"),
    )
    fur_length: int = Field(
        default=1,
        ge=1,
        le=3,
        validation_alias=AliasChoices("FurLength", "fur_length"),
    )
    vaccinated: int = Field(
        default=2,
        ge=1,
        le=3,
        validation_alias=AliasChoices("Vaccinated", "vaccinated"),
    )
    dewormed: int = Field(
        default=2,
        ge=1,
        le=3,
        validation_alias=AliasChoices("Dewormed", "dewormed"),
    )
    sterilized: int = Field(
        default=2,
        ge=1,
        le=3,
        validation_alias=AliasChoices("Sterilized", "sterilized"),
    )
    health: int = Field(
        default=1,
        ge=1,
        le=3,
        validation_alias=AliasChoices("Health", "health"),
    )
    quantity: int = Field(
        default=1,
        ge=1,
        le=50,
        validation_alias=AliasChoices("Quantity", "quantity"),
    )
    fee_myr: int = Field(
        default=0,
        ge=0,
        le=10000,
        validation_alias=AliasChoices("Fee", "fee_myr"),
    )
    video_amt: int = Field(
        default=0,
        ge=0,
        le=20,
        validation_alias=AliasChoices("VideoAmt", "video_amt"),
    )
    photo_amt: int = Field(
        default=1,
        ge=0,
        le=50,
        validation_alias=AliasChoices("PhotoAmt", "photo_amt"),
    )
    description: str | None = Field(
        default="",
        max_length=5000,
        validation_alias=AliasChoices("Description", "description"),
    )
    photo_quality_proxy: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    def to_model_dict(self) -> dict[str, Any]:
        """Convert validated fields to canonical Kaggle feature dictionary."""
        return {
            "Type": self.species,
            "Age": self.age_months,
            "Breed1": self.breed1,
            "Breed2": self.breed2,
            "Gender": self.gender,
            "Color1": self.color1,
            "Color2": self.color2,
            "Color3": self.color3,
            "MaturitySize": self.maturity_size,
            "FurLength": self.fur_length,
            "Vaccinated": self.vaccinated,
            "Dewormed": self.dewormed,
            "Sterilized": self.sterilized,
            "Health": self.health,
            "Quantity": self.quantity,
            "Fee": self.fee_myr,
            "VideoAmt": self.video_amt,
            "PhotoAmt": self.photo_amt,
            "Description": self.description or "",
            "photo_quality_proxy": self.photo_quality_proxy,
        }


class BountyRecommendation(BaseModel):
    """Single counterfactual micro-bounty ranked by lift_per_dollar."""

    model_config = ConfigDict(extra="forbid")

    bounty_type: str
    title: str
    cost_cents: int
    cost_usd: float
    predicted_prob_before: float
    predicted_prob_after: float
    delta_prob: float
    lift_per_dollar: float
    explanation_text: str


class PredictUpliftResponse(BaseModel):
    """Response payload for POST /api/predict-uplift."""

    model_config = ConfigDict(extra="forbid")

    baseline_adoption_prob: float
    projected_combined_prob: float
    total_bundle_cost_cents: int
    bounties: list[BountyRecommendation]
    inference_ms: float


class PhotoFlagDetail(BaseModel):
    """Predicted Pawpularity composition flag with probability and raw logit."""

    model_config = ConfigDict(extra="forbid")

    name: str
    active: bool
    probability: float
    logit: float


class ShelterTwinMatch(BaseModel):
    """Closest active shelter pet matched via 128-d cosine similarity."""

    model_config = ConfigDict(extra="forbid")

    row_index: int
    pet_id: str | None = None
    external_pet_id: str | None = None
    name: str
    species: int
    cosine_similarity: float


class ScorePetPhotoResponse(BaseModel):
    """Response payload for POST /api/score-pet-photo."""

    model_config = ConfigDict(extra="forbid")

    mime_type: str
    phash: str
    image_width: int
    image_height: int
    low_resolution_warning: bool
    pawpularity_score: float
    pawpularity_display: float
    composition_flags: list[PhotoFlagDetail]
    flag_logits: list[float]
    embedding_head8: list[float]
    detected_species: str = "Dog"
    detected_species_confidence: float = 0.0
    species_probs: dict[str, float] = Field(default_factory=dict)
    species_logits: list[float] = Field(default_factory=list)
    non_pet_warning: bool = False
    species_warning: str | None = None
    effective_species_filter: int | None = None
    coaching_tips: list[str]
    shelter_twins: list[ShelterTwinMatch]
    inference_ms: float


class PowChallengeResponse(BaseModel):
    """Response payload for GET /api/security/pow-challenge."""

    model_config = ConfigDict(extra="forbid")

    challenge: str
    difficulty_bits: int
    expires_at: int
    signature: str


class PledgeCreateRequest(BaseModel):
    """ACID simulated pledge request with PoW, honeypot, and idempotency key."""

    model_config = ConfigDict(extra="forbid")

    idempotency_key: str = Field(..., min_length=8, max_length=128)
    pledge_source: Literal["bounty_donation", "carecard_premium", "widget_donation"] = "bounty_donation"
    pet_id: uuid.UUID
    bounty_id: uuid.UUID | None = None
    gross_amount_cents: int = Field(..., ge=100, le=50000)
    donor_alias: str = Field(default="Anonymous Supporter", max_length=80)
    apply_sponsor_match: bool = False
    sponsor_pool_id: uuid.UUID | None = None
    moment_id: uuid.UUID | None = None
    pow_challenge: str
    pow_nonce: str
    pow_signature: str
    hp_website: str | None = Field(default=None, max_length=200)


class ShareMatchRequest(BaseModel):
    """Verified /studio social share match request triggering $1.00 sponsor match."""

    model_config = ConfigDict(extra="forbid")

    idempotency_key: str = Field(..., min_length=8, max_length=128)
    share_token: str = Field(..., min_length=6, max_length=64)
    sponsor_pool_id: uuid.UUID | None = None
    pow_challenge: str
    pow_nonce: str
    pow_signature: str
    hp_website: str | None = Field(default=None, max_length=200)


class PledgeReceiptResponse(BaseModel):
    """Simulated digital receipt with itemized gateway fee and net shelter payout."""

    model_config = ConfigDict(extra="forbid")

    pledge_id: str
    receipt_code: str
    pledge_source: str
    is_simulated: bool
    disclosure: str
    gross_amount_cents: int
    simulated_gateway_fee_cents: int
    platform_ops_fee_cents: int
    sponsor_match_amount_cents: int
    net_shelter_payout_cents: int
    shelter_name: str
    bounty_status: str | None = None
    bounty_funded_amount_cents: int | None = None
    bounty_target_amount_cents: int | None = None


class RescuerSubmitResponse(BaseModel):
    """Response payload for POST /api/rescuer/submit including quarantine status."""

    model_config = ConfigDict(extra="forbid")

    pet_id: str
    name: str
    quarantined: bool
    quarantine_status: str
    quarantine_reason: str | None = None
    phash: str
    pawpularity_score: float
    baseline_adoption_prob: float
    projected_adoption_prob: float
    bounties: list[BountyRecommendation]
    non_pet_warning: bool = False
    species_warning: str | None = None


class SponsorPoolStatus(BaseModel):
    """Live sponsor pool budget and daily cap status."""

    model_config = ConfigDict(extra="forbid")

    id: str
    sponsor_name: str
    campaign_title: str
    total_budget_cents: int
    remaining_budget_cents: int
    daily_cap_cents: int
    daily_spent_cents: int
    is_active: bool
    is_simulated: bool


class SecurityStatsResponse(BaseModel):
    """Public anti-abuse telemetry payload for GET /api/security/stats."""

    model_config = ConfigDict(extra="forbid")

    total_blocked_events: int
    events_by_type: dict[str, int]
    quarantined_pets_count: int
    active_pets_count: int
    sponsor_pools: list[SponsorPoolStatus]


class StudioBountySummary(BaseModel):
    """Top open LiftBounty for a matched Shelter Twin."""

    model_config = ConfigDict(extra="forbid")

    id: str
    bounty_type: str
    title: str
    target_amount_cents: int
    funded_amount_cents: int
    delta_prob: float
    lift_per_dollar: float
    explanation_text: str


class StudioTwinProfile(BaseModel):
    """Enriched Shelter Twin profile returned by /api/studio/analyze."""

    model_config = ConfigDict(extra="forbid")

    pet_id: str
    external_pet_id: str | None = None
    name: str
    species: int
    breed1: str
    age_months: int
    shelter_name: str
    city: str
    state: str
    photo_url: str
    days_waiting: int
    category_tag: str
    baseline_adoption_prob: float
    projected_adoption_prob: float
    cosine_similarity: float
    top_bounty: StudioBountySummary | None = None


class StudioAnalyzeResponse(BaseModel):
    """Complete /studio payload for Canvas Collector Card, Share Match, and Bounty Checkout."""

    model_config = ConfigDict(extra="forbid")

    moment_id: str
    share_token: str
    pet_name: str
    mime_type: str
    pawpularity_score: float
    pawpularity_display: float
    low_resolution_warning: bool
    composition_flags: list[PhotoFlagDetail]
    detected_species: str = "Dog"
    detected_species_confidence: float = 0.0
    species_probs: dict[str, float] = Field(default_factory=dict)
    non_pet_warning: bool = False
    species_warning: str | None = None
    effective_species_filter: int | None = None
    coaching_tips: list[str]
    inference_ms: float
    shelter_twin: StudioTwinProfile
    sponsor_match_cents: int
    sponsor_name: str
    is_simulated: bool = True


class FeedBountyItem(BaseModel):
    """Open or funded LiftBounty attached to a pet in the Uplift Feed."""

    model_config = ConfigDict(extra="forbid")

    id: str
    bounty_type: str
    title: str
    explanation_text: str
    target_amount_cents: int
    funded_amount_cents: int
    predicted_prob_before: float
    predicted_prob_after: float
    delta_prob: float
    lift_per_dollar: float
    status: str


class FeedPetItem(BaseModel):
    """Active rescue pet ranked by counterfactual lift-per-dollar."""

    model_config = ConfigDict(extra="forbid")

    id: str
    external_pet_id: str | None = None
    name: str
    species: int
    breed1: str
    age_months: int
    color1: str
    shelter_id: str
    shelter_name: str
    city: str
    state: str
    photo_url: str
    description: str
    days_waiting: int
    category_tag: str
    pawpularity_score: float
    baseline_adoption_prob: float
    projected_adoption_prob: float
    best_lift_per_dollar: float
    bounties: list[FeedBountyItem]


class FeedResponse(BaseModel):
    """Response payload for GET /api/pets/feed."""

    model_config = ConfigDict(extra="forbid")

    items: list[FeedPetItem]
    total_active_pets: int
    total_open_bounties: int


class WidgetPetResponse(BaseModel):
    """Compact embeddable widget payload for GET /api/widget/pet/{pet_ref}."""

    model_config = ConfigDict(extra="forbid")

    pet_id: str
    external_pet_id: str | None = None
    name: str
    species: int
    breed1: str
    age_months: int
    shelter_name: str
    city: str
    state: str
    photo_url: str
    pawpularity_score: float
    baseline_adoption_prob: float
    projected_adoption_prob: float
    top_bounty: FeedBountyItem | None = None
    is_simulated: bool = True
    disclosure: str = "Simulated Sandbox (No Real Charge)"


class CareCardEstimateRequest(BaseModel):
    """Input schema for ML-informed annual care & vet budget estimation."""

    model_config = ConfigDict(extra="forbid")

    species: int = Field(default=1, ge=1, le=2)
    age_months: int = Field(default=18, ge=0, le=360)
    maturity_size: int = Field(default=2, ge=1, le=4)
    breed: str = Field(default="Malaysian Mixed Breed", max_length=100)
    vaccinated: int = Field(default=1, ge=1, le=3)
    sterilized: int = Field(default=1, ge=1, le=3)


class CareCardBudgetLineItem(BaseModel):
    """Single annualized care category line item."""

    model_config = ConfigDict(extra="forbid")

    category: str
    annual_usd: float
    notes: str


class CareCardEstimateResponse(BaseModel):
    """Annual care & vet budget estimate returned by /api/carecard/estimate."""

    model_config = ConfigDict(extra="forbid")

    species_label: str
    life_stage: str
    total_annual_usd: float
    monthly_avg_usd: float
    line_items: list[CareCardBudgetLineItem]
    senior_risk_note: str
    carecard_fee_usd: float = 3.0
    shelter_twin_payout_usd: float = 2.09
    disclosure: str = "Simulated Sandbox (No Real Charge)"


class RecentLedgerItem(BaseModel):
    """Committed simulated pledge row shown on /impact."""

    model_config = ConfigDict(extra="forbid")

    receipt_code: str
    pledge_source: str
    pet_name: str
    shelter_name: str
    gross_amount_cents: int
    simulated_gateway_fee_cents: int
    platform_ops_fee_cents: int
    sponsor_match_amount_cents: int
    net_shelter_payout_cents: int
    created_at: str
    is_simulated: bool


class ImpactTelemetryResponse(BaseModel):
    """Live financial ledger, security, and operating cost per 1,000 MAU telemetry."""

    model_config = ConfigDict(extra="forbid")

    is_simulated: bool = True
    disclosure: str = "Simulated Sandbox (No Real Charge)"
    total_pledges_count: int
    total_gross_cents: int
    total_gateway_fees_cents: int
    total_platform_ops_cents: int
    total_sponsor_matches_cents: int
    total_net_shelter_payout_cents: int
    ledger_debit_sum_cents: int
    ledger_credit_sum_cents: int
    ledger_balanced: bool
    active_pets_count: int
    quarantined_pets_count: int
    open_bounties_count: int
    funded_bounties_count: int
    abuse_events_total: int
    abuse_events_by_type: dict[str, int]
    sponsor_pools: list[SponsorPoolStatus]
    recent_pledges: list[RecentLedgerItem]
    memory_rss_mb: float
    memory_ceiling_mb: float
    cpu_vision_p50_ms: float
    monthly_hosting_cost_usd: float
    monthly_ai_api_cost_usd: float
    cost_per_1000_mau_usd: float


