"""SQLAlchemy 2.0 ORM schema for PawLift (Neon PostgreSQL + ACID ledger)."""

import uuid
from datetime import date, datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    SmallInteger,
    String,
    Text,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base

# Use native JSONB on PostgreSQL and standard JSON on SQLite test engines.
JSONBCompat = JSONB().with_variant(JSON(), "sqlite")


class Shelter(Base):
    """Verified or pending animal rescue shelter receiving net payouts."""

    __tablename__ = "shelters"
    __table_args__ = (
        CheckConstraint(
            "verified_status IN ('pending', 'verified', 'quarantined')",
            name="ck_shelters_verified_status",
        ),
        CheckConstraint(
            "total_net_payout_cents >= 0",
            name="ck_shelters_total_net_payout_nonneg",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    slug: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    rescuer_external_id: Mapped[str | None] = mapped_column(
        String(64), unique=True, nullable=True
    )
    state: Mapped[str] = mapped_column(String(80), nullable=False)
    city: Mapped[str] = mapped_column(String(80), nullable=False)
    contact_email: Mapped[str] = mapped_column(String(255), nullable=False)
    verified_status: Mapped[str] = mapped_column(
        String(24), nullable=False, default="pending"
    )
    total_net_payout_cents: Mapped[int] = mapped_column(
        BigInteger, nullable=False, default=0
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    pets: Mapped[list["Pet"]] = relationship(back_populates="shelter")


class Pet(Base):
    """Adoptable shelter pet aligned with PetFinder.my + Pawpularity schemas."""

    __tablename__ = "pets"
    __table_args__ = (
        CheckConstraint("species IN (1, 2)", name="ck_pets_species"),
        CheckConstraint(
            "age_months >= 0 AND age_months <= 360", name="ck_pets_age_months"
        ),
        CheckConstraint("gender IN (1, 2, 3)", name="ck_pets_gender"),
        CheckConstraint(
            "maturity_size BETWEEN 1 AND 4", name="ck_pets_maturity_size"
        ),
        CheckConstraint("fur_length BETWEEN 1 AND 3", name="ck_pets_fur_length"),
        CheckConstraint("vaccinated IN (1, 2, 3)", name="ck_pets_vaccinated"),
        CheckConstraint("dewormed IN (1, 2, 3)", name="ck_pets_dewormed"),
        CheckConstraint("sterilized IN (1, 2, 3)", name="ck_pets_sterilized"),
        CheckConstraint("health IN (1, 2, 3)", name="ck_pets_health"),
        CheckConstraint("fee_myr >= 0", name="ck_pets_fee_nonneg"),
        CheckConstraint("photo_amt >= 0", name="ck_pets_photo_amt_nonneg"),
        CheckConstraint(
            "baseline_adoption_prob >= 0 AND baseline_adoption_prob <= 1",
            name="ck_pets_baseline_prob_range",
        ),
        CheckConstraint(
            "projected_adoption_prob >= 0 AND projected_adoption_prob <= 1",
            name="ck_pets_projected_prob_range",
        ),
        CheckConstraint(
            "pawpularity_score >= 0 AND pawpularity_score <= 100",
            name="ck_pets_pawpularity_range",
        ),
        CheckConstraint(
            "category_tag IN ('invisible_gem', 'medical_urgent', 'longest_waiting')",
            name="ck_pets_category_tag",
        ),
        CheckConstraint(
            "quarantine_status IN ('active', 'quarantined_duplicate', 'flagged_abuse', 'archived')",
            name="ck_pets_quarantine_status",
        ),
        CheckConstraint("days_waiting >= 0", name="ck_pets_days_waiting_nonneg"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    shelter_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("shelters.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    external_pet_id: Mapped[str | None] = mapped_column(
        String(64), unique=True, nullable=True
    )
    rescuer_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    species: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    age_months: Mapped[int] = mapped_column(Integer, nullable=False)
    breed1: Mapped[str] = mapped_column(String(100), nullable=False)
    breed2: Mapped[str | None] = mapped_column(String(100), nullable=True)
    gender: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    color1: Mapped[str] = mapped_column(String(40), nullable=False)
    maturity_size: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    fur_length: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    vaccinated: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    dewormed: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    sterilized: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    health: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    fee_myr: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    photo_amt: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    photo_url: Mapped[str] = mapped_column(String(512), nullable=False)
    photo_phash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    description_tfidf_sig: Mapped[str | None] = mapped_column(
        String(128), nullable=True
    )
    embedding_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    baseline_adoption_prob: Mapped[float] = mapped_column(Float, nullable=False)
    projected_adoption_prob: Mapped[float] = mapped_column(Float, nullable=False)
    pawpularity_score: Mapped[float] = mapped_column(Float, nullable=False)
    photo_diagnostics: Mapped[dict] = mapped_column(
        JSONBCompat, nullable=False, default=dict
    )
    category_tag: Mapped[str] = mapped_column(
        String(32), nullable=False, default="invisible_gem"
    )
    quarantine_status: Mapped[str] = mapped_column(
        String(24), nullable=False, default="active"
    )
    quarantine_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    days_waiting: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    shelter: Mapped["Shelter"] = relationship(back_populates="pets")
    lift_bounties: Mapped[list["LiftBounty"]] = relationship(
        back_populates="pet", cascade="all, delete-orphan"
    )


class LiftBounty(Base):
    """Counterfactual micro-bounty ranked by adoption probability lift per dollar."""

    __tablename__ = "lift_bounties"
    __table_args__ = (
        CheckConstraint(
            "bounty_type IN ('vaccination', 'deworming', 'sterilization', 'photo_retake', 'medical_care', 'carecard_match')",
            name="ck_bounties_type",
        ),
        CheckConstraint(
            "target_amount_cents > 0", name="ck_bounties_target_positive"
        ),
        CheckConstraint(
            "funded_amount_cents >= 0 AND funded_amount_cents <= target_amount_cents",
            name="ck_bounties_funded_bounds",
        ),
        CheckConstraint(
            "predicted_prob_before >= 0 AND predicted_prob_before <= 1",
            name="ck_bounties_prob_before_range",
        ),
        CheckConstraint(
            "predicted_prob_after >= 0 AND predicted_prob_after <= 1",
            name="ck_bounties_prob_after_range",
        ),
        CheckConstraint(
            "status IN ('open', 'funded', 'completed', 'cancelled')",
            name="ck_bounties_status",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    pet_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("pets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    bounty_type: Mapped[str] = mapped_column(String(40), nullable=False)
    title: Mapped[str] = mapped_column(String(120), nullable=False)
    explanation_text: Mapped[str] = mapped_column(Text, nullable=False)
    target_amount_cents: Mapped[int] = mapped_column(Integer, nullable=False)
    funded_amount_cents: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    predicted_prob_before: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_prob_after: Mapped[float] = mapped_column(Float, nullable=False)
    delta_prob: Mapped[float] = mapped_column(Float, nullable=False)
    lift_per_dollar: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="open")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    pet: Mapped["Pet"] = relationship(back_populates="lift_bounties")


class SponsorPool(Base):
    """Simulated brand sponsor pool funding verified share matches with daily caps."""

    __tablename__ = "sponsor_pools"
    __table_args__ = (
        CheckConstraint("total_budget_cents > 0", name="ck_sponsor_total_positive"),
        CheckConstraint(
            "remaining_budget_cents >= 0 AND remaining_budget_cents <= total_budget_cents",
            name="ck_sponsor_remaining_bounds",
        ),
        CheckConstraint(
            "match_per_share_cents >= 0", name="ck_sponsor_match_nonneg"
        ),
        CheckConstraint("daily_cap_cents > 0", name="ck_sponsor_daily_cap_positive"),
        CheckConstraint(
            "daily_spent_cents >= 0 AND daily_spent_cents <= daily_cap_cents",
            name="ck_sponsor_daily_spent_bounds",
        ),
        CheckConstraint("is_simulated = TRUE", name="ck_sponsor_is_simulated"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    sponsor_name: Mapped[str] = mapped_column(String(120), nullable=False)
    campaign_title: Mapped[str] = mapped_column(String(160), nullable=False)
    badge_text: Mapped[str] = mapped_column(String(80), nullable=False)
    total_budget_cents: Mapped[int] = mapped_column(BigInteger, nullable=False)
    remaining_budget_cents: Mapped[int] = mapped_column(BigInteger, nullable=False)
    match_per_share_cents: Mapped[int] = mapped_column(
        Integer, nullable=False, default=100
    )
    daily_cap_cents: Mapped[int] = mapped_column(Integer, nullable=False)
    daily_spent_cents: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_reset_date: Mapped[date] = mapped_column(
        Date, nullable=False, server_default=func.current_date()
    )
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    is_simulated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Pledge(Base):
    """ACID pledge transaction enforcing simulated fees and zero-drift accounting."""

    __tablename__ = "pledges"
    __table_args__ = (
        CheckConstraint(
            "pledge_source IN ('bounty_donation', 'studio_share_match', 'carecard_premium', 'widget_donation')",
            name="ck_pledges_source",
        ),
        CheckConstraint("gross_amount_cents >= 0", name="ck_pledges_gross_nonneg"),
        CheckConstraint(
            "simulated_gateway_fee_cents >= 0", name="ck_pledges_gateway_fee_nonneg"
        ),
        CheckConstraint(
            "platform_ops_fee_cents >= 0", name="ck_pledges_ops_fee_nonneg"
        ),
        CheckConstraint(
            "sponsor_match_amount_cents >= 0", name="ck_pledges_sponsor_match_nonneg"
        ),
        CheckConstraint(
            "net_shelter_payout_cents >= 0", name="ck_pledges_net_payout_nonneg"
        ),
        CheckConstraint(
            "status IN ('committed', 'reversed', 'settled_simulated')",
            name="ck_pledges_status",
        ),
        CheckConstraint("is_simulated = TRUE", name="ck_pledges_is_simulated"),
        CheckConstraint(
            "(gross_amount_cents + sponsor_match_amount_cents) = "
            "(simulated_gateway_fee_cents + platform_ops_fee_cents + net_shelter_payout_cents)",
            name="ck_pledges_accounting_identity",
        ),
        CheckConstraint(
            "(gross_amount_cents > 0 OR sponsor_match_amount_cents > 0)",
            name="ck_pledges_nonzero_value",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    idempotency_key: Mapped[str] = mapped_column(
        String(128), unique=True, nullable=False
    )
    pledge_source: Mapped[str] = mapped_column(String(32), nullable=False)
    shelter_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("shelters.id", ondelete="RESTRICT"),
        nullable=False,
    )
    pet_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("pets.id", ondelete="RESTRICT"),
        nullable=False,
    )
    bounty_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("lift_bounties.id", ondelete="RESTRICT"),
        nullable=True,
    )
    sponsor_pool_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("sponsor_pools.id", ondelete="RESTRICT"),
        nullable=True,
    )
    donor_alias: Mapped[str] = mapped_column(
        String(80), nullable=False, default="Anonymous Supporter"
    )
    gross_amount_cents: Mapped[int] = mapped_column(Integer, nullable=False)
    simulated_gateway_fee_cents: Mapped[int] = mapped_column(Integer, nullable=False)
    platform_ops_fee_cents: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    sponsor_match_amount_cents: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    net_shelter_payout_cents: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(
        String(24), nullable=False, default="committed"
    )
    is_simulated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    client_ip_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    device_fingerprint_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    pow_nonce: Mapped[str | None] = mapped_column(String(64), nullable=True)
    receipt_code: Mapped[str] = mapped_column(String(32), unique=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    ledger_entries: Mapped[list["LedgerEntry"]] = relationship(
        back_populates="pledge"
    )


class LedgerEntry(Base):
    """Append-only double-entry journal row linked to each pledge transaction."""

    __tablename__ = "ledger_entries"
    __table_args__ = (
        CheckConstraint(
            "account_code IN ('donor_clearing', 'sponsor_pool_reserve', 'gateway_fee_expense', 'platform_ops_reserve', 'shelter_payout_payable')",
            name="ck_ledger_account_code",
        ),
        CheckConstraint(
            "direction IN ('DEBIT', 'CREDIT')", name="ck_ledger_direction"
        ),
        CheckConstraint("amount_cents > 0", name="ck_ledger_amount_positive"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    transaction_group_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), nullable=False, index=True
    )
    pledge_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("pledges.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    account_code: Mapped[str] = mapped_column(String(48), nullable=False)
    account_entity_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), nullable=True
    )
    direction: Mapped[str] = mapped_column(String(6), nullable=False)
    amount_cents: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    pledge: Mapped["Pledge"] = relationship(back_populates="ledger_entries")


class PetMoment(Base):
    """User-uploaded /studio pet photo scoring & Shelter Twin match session."""

    __tablename__ = "pet_moments"
    __table_args__ = (
        CheckConstraint(
            "pawpularity_score >= 0 AND pawpularity_score <= 100",
            name="ck_moments_pawpularity_range",
        ),
        CheckConstraint(
            "cosine_similarity IS NULL OR (cosine_similarity >= -1 AND cosine_similarity <= 1)",
            name="ck_moments_cosine_range",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    matched_pet_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("pets.id", ondelete="SET NULL"),
        nullable=True,
    )
    pawpularity_score: Mapped[float] = mapped_column(Float, nullable=False)
    photo_diagnostics: Mapped[dict] = mapped_column(
        JSONBCompat, nullable=False, default=dict
    )
    cosine_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    share_token: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    share_match_claimed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    carecard_unlocked: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    client_ip_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    device_fingerprint_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class AbuseAuditLog(Base):
    """Audit log of blocked bot, replay, upload, and duplicate-appeal events."""

    __tablename__ = "abuse_audit_logs"
    __table_args__ = (
        CheckConstraint(
            "event_type IN ('rate_limit_blocked', 'pow_failed', 'honeypot_triggered', 'replay_blocked', 'duplicate_phash_quarantined', 'duplicate_tfidf_quarantined', 'invalid_mime_rejected', 'oversized_upload_rejected', 'daily_cap_enforced')",
            name="ck_abuse_event_type",
        ),
        CheckConstraint(
            "severity IN ('low', 'medium', 'high', 'critical')",
            name="ck_abuse_severity",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    event_type: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    endpoint: Mapped[str] = mapped_column(String(120), nullable=False)
    client_ip_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    device_fingerprint_hash: Mapped[str | None] = mapped_column(
        String(64), nullable=True
    )
    severity: Mapped[str] = mapped_column(
        String(16), nullable=False, default="medium"
    )
    details: Mapped[dict] = mapped_column(JSONBCompat, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
