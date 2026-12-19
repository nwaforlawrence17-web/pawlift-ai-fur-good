"""ACID double-entry financial ledger engine for simulated PawLift pledges."""

from __future__ import annotations

import asyncio
import secrets
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.cache import read_cache
from backend.models import (
    LedgerEntry,
    LiftBounty,
    Pet,
    PetMoment,
    Pledge,
    Shelter,
    SponsorPool,
)
from backend.security import log_abuse_event


def compute_modeled_gateway_fee(gross_amount_cents: int) -> int:
    """Model realistic Stripe fee: 2.9% (half-up integer cents) + $0.30 (30 cents)."""
    if gross_amount_cents <= 0:
        return 0
    return ((gross_amount_cents * 29 + 500) // 1000) + 30


_sqlite_tx_lock = asyncio.Lock()


@asynccontextmanager
async def _sqlite_serial_guard(session: AsyncSession):
    """Serialize write transactions on SQLite (PostgreSQL uses native FOR UPDATE locks)."""
    bind = session.get_bind()
    if bind is not None and bind.dialect.name == "sqlite":
        async with _sqlite_tx_lock:
            yield
    else:
        yield


def _generate_receipt_code() -> str:
    return f"PL-{secrets.token_hex(4).upper()}"


def _build_balanced_journal(
    pledge: Pledge,
    shelter_id: uuid.UUID,
    sponsor_pool_id: uuid.UUID | None,
) -> list[LedgerEntry]:
    """Create balanced DEBIT/CREDIT double-entry rows for a committed pledge."""
    tx_group = uuid.uuid4()
    entries: list[LedgerEntry] = []

    if pledge.gross_amount_cents > 0:
        entries.append(
            LedgerEntry(
                transaction_group_id=tx_group,
                pledge=pledge,
                account_code="donor_clearing",
                direction="DEBIT",
                amount_cents=pledge.gross_amount_cents,
            )
        )
    if pledge.sponsor_match_amount_cents > 0:
        entries.append(
            LedgerEntry(
                transaction_group_id=tx_group,
                pledge=pledge,
                account_code="sponsor_pool_reserve",
                account_entity_id=sponsor_pool_id,
                direction="DEBIT",
                amount_cents=pledge.sponsor_match_amount_cents,
            )
        )
    if pledge.simulated_gateway_fee_cents > 0:
        entries.append(
            LedgerEntry(
                transaction_group_id=tx_group,
                pledge=pledge,
                account_code="gateway_fee_expense",
                direction="CREDIT",
                amount_cents=pledge.simulated_gateway_fee_cents,
            )
        )
    if pledge.platform_ops_fee_cents > 0:
        entries.append(
            LedgerEntry(
                transaction_group_id=tx_group,
                pledge=pledge,
                account_code="platform_ops_reserve",
                direction="CREDIT",
                amount_cents=pledge.platform_ops_fee_cents,
            )
        )
    if pledge.net_shelter_payout_cents > 0:
        entries.append(
            LedgerEntry(
                transaction_group_id=tx_group,
                pledge=pledge,
                account_code="shelter_payout_payable",
                account_entity_id=shelter_id,
                direction="CREDIT",
                amount_cents=pledge.net_shelter_payout_cents,
            )
        )

    debit_sum = sum(e.amount_cents for e in entries if e.direction == "DEBIT")
    credit_sum = sum(e.amount_cents for e in entries if e.direction == "CREDIT")
    if debit_sum != credit_sum or debit_sum <= 0:
        raise ValueError(f"Unbalanced double-entry ledger: debit={debit_sum} credit={credit_sum}")

    return entries


async def _reject_if_idempotency_replayed(
    session: AsyncSession,
    idempotency_key: str,
    endpoint: str,
    client_ip_hash: str,
    device_fp_hash: str,
) -> None:
    """Block replay of an already-committed idempotency_key and log audit event."""
    existing = await session.scalar(
        select(Pledge).where(Pledge.idempotency_key == idempotency_key)
    )
    if existing is not None:
        await log_abuse_event(
            session,
            event_type="replay_blocked",
            endpoint=endpoint,
            client_ip_hash=client_ip_hash,
            device_fingerprint_hash=device_fp_hash,
            severity="high",
            details={
                "reason": "duplicate_idempotency_key",
                "existing_receipt_code": existing.receipt_code,
            },
        )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Duplicate idempotency_key blocked. Existing simulated receipt: "
                f"{existing.receipt_code}"
            ),
        )


async def _lock_and_consume_sponsor_pool(
    session: AsyncSession,
    sponsor_pool_id: uuid.UUID | None,
    requested_cents: int | None,
    endpoint: str,
    client_ip_hash: str,
    device_fp_hash: str,
    strict_required: bool,
) -> tuple[uuid.UUID | None, int]:
    """Lock SponsorPool(s) FOR UPDATE, reset daily counter if needed, and enforce daily cap."""
    stmt = select(SponsorPool).where(SponsorPool.is_active.is_(True))
    if sponsor_pool_id is not None:
        stmt = stmt.where(SponsorPool.id == sponsor_pool_id)
    else:
        stmt = stmt.order_by(SponsorPool.remaining_budget_cents.desc())

    pools = (await session.scalars(stmt.with_for_update())).all()
    if not pools:
        if strict_required:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="No active sponsor pool available for matching.",
            )
        return None, 0

    today = datetime.now(timezone.utc).date()
    exhausted_pool_name = pools[0].sponsor_name
    last_exceeds_daily = False
    last_exceeds_total = False

    for pool in pools:
        if pool.last_reset_date < today:
            pool.daily_spent_cents = 0
            pool.last_reset_date = today

        amount_cents = requested_cents if requested_cents is not None else pool.match_per_share_cents
        if amount_cents <= 0:
            continue

        exceeds_daily = (pool.daily_spent_cents + amount_cents) > pool.daily_cap_cents
        exceeds_total = pool.remaining_budget_cents < amount_cents
        if not exceeds_daily and not exceeds_total:
            pool.daily_spent_cents += amount_cents
            pool.remaining_budget_cents -= amount_cents
            return pool.id, amount_cents

        exhausted_pool_name = pool.sponsor_name
        last_exceeds_daily = exceeds_daily
        last_exceeds_total = exceeds_total

    await log_abuse_event(
        session,
        event_type="daily_cap_enforced",
        endpoint=endpoint,
        client_ip_hash=client_ip_hash,
        device_fingerprint_hash=device_fp_hash,
        severity="medium",
        details={
            "sponsor_pool": exhausted_pool_name,
            "exceeds_daily": last_exceeds_daily,
            "exceeds_total": last_exceeds_total,
        },
        commit=strict_required,
    )
    if strict_required:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Sponsor daily matching cap or total campaign budget reached.",
        )
    return None, 0


async def commit_pledge_transaction(
    session: AsyncSession,
    *,
    idempotency_key: str,
    pledge_source: str,
    pet_id: uuid.UUID,
    bounty_id: uuid.UUID | None,
    gross_amount_cents: int,
    donor_alias: str,
    apply_sponsor_match: bool,
    sponsor_pool_id: uuid.UUID | None,
    moment_id: uuid.UUID | None = None,
    client_ip_hash: str,
    device_fp_hash: str,
    pow_nonce: str | None,
    endpoint: str,
) -> dict[str, Any]:
    """Execute an ACID double-entry pledge (bounty, widget, or CareCard premium)."""
    async with _sqlite_serial_guard(session):
        return await _commit_pledge_inner(
            session=session,
            idempotency_key=idempotency_key,
            pledge_source=pledge_source,
            pet_id=pet_id,
            bounty_id=bounty_id,
            gross_amount_cents=gross_amount_cents,
            donor_alias=donor_alias,
            apply_sponsor_match=apply_sponsor_match,
            sponsor_pool_id=sponsor_pool_id,
            moment_id=moment_id,
            client_ip_hash=client_ip_hash,
            device_fp_hash=device_fp_hash,
            pow_nonce=pow_nonce,
            endpoint=endpoint,
        )


async def _commit_pledge_inner(
    session: AsyncSession,
    *,
    idempotency_key: str,
    pledge_source: str,
    pet_id: uuid.UUID,
    bounty_id: uuid.UUID | None,
    gross_amount_cents: int,
    donor_alias: str,
    apply_sponsor_match: bool,
    sponsor_pool_id: uuid.UUID | None,
    moment_id: uuid.UUID | None,
    client_ip_hash: str,
    device_fp_hash: str,
    pow_nonce: str | None,
    endpoint: str,
) -> dict[str, Any]:
    await _reject_if_idempotency_replayed(
        session, idempotency_key, endpoint, client_ip_hash, device_fp_hash
    )

    pet = await session.scalar(
        select(Pet).where(Pet.id == pet_id, Pet.quarantine_status == "active")
    )
    if pet is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Active pet listing not found.",
        )

    shelter = await session.scalar(
        select(Shelter).where(Shelter.id == pet.shelter_id).with_for_update()
    )
    if shelter is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Associated shelter not found.",
        )

    bounty: LiftBounty | None = None
    if bounty_id is not None:
        bounty = await session.scalar(
            select(LiftBounty)
            .where(LiftBounty.id == bounty_id, LiftBounty.pet_id == pet.id)
            .with_for_update()
        )
        if bounty is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Micro-bounty not found for this pet.",
            )
        if bounty.status != "open":
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Micro-bounty is already '{bounty.status}' and cannot accept new pledges.",
            )

    if pledge_source == "carecard_premium":
        if gross_amount_cents != 300:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="CareCard premium checkout requires exactly $3.00 (300 cents).",
            )
        gateway_fee = compute_modeled_gateway_fee(300)  # 39 cents
        net_after_fee = 300 - gateway_fee  # 261 cents
        net_shelter_payout = int(round(net_after_fee * 0.80))  # 209 cents (80% of net)
        platform_ops_fee = net_after_fee - net_shelter_payout  # 52 cents
        used_pool_id = None
        sponsor_match = 0
    else:
        if bounty is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="bounty_id is required for bounty or widget donations.",
            )
        if gross_amount_cents < 100:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Minimum simulated pledge is $1.00 (100 cents).",
            )
        gateway_fee = compute_modeled_gateway_fee(gross_amount_cents)
        platform_ops_fee = 0
        used_pool_id = None
        sponsor_match = 0
        if apply_sponsor_match:
            used_pool_id, sponsor_match = await _lock_and_consume_sponsor_pool(
                session=session,
                sponsor_pool_id=sponsor_pool_id,
                requested_cents=100,
                endpoint=endpoint,
                client_ip_hash=client_ip_hash,
                device_fp_hash=device_fp_hash,
                strict_required=False,
            )
        net_shelter_payout = (gross_amount_cents - gateway_fee) + sponsor_match

    receipt_code = _generate_receipt_code()
    pledge = Pledge(
        idempotency_key=idempotency_key,
        pledge_source=pledge_source,
        shelter_id=shelter.id,
        pet_id=pet.id,
        bounty_id=bounty.id if bounty else None,
        sponsor_pool_id=used_pool_id,
        donor_alias=donor_alias.strip() or "Anonymous Supporter",
        gross_amount_cents=gross_amount_cents,
        simulated_gateway_fee_cents=gateway_fee,
        platform_ops_fee_cents=platform_ops_fee,
        sponsor_match_amount_cents=sponsor_match,
        net_shelter_payout_cents=net_shelter_payout,
        status="committed",
        is_simulated=True,
        client_ip_hash=client_ip_hash,
        device_fingerprint_hash=device_fp_hash,
        pow_nonce=pow_nonce,
        receipt_code=receipt_code,
    )
    session.add(pledge)
    try:
        await session.flush()

        journal = _build_balanced_journal(
            pledge=pledge,
            shelter_id=shelter.id,
            sponsor_pool_id=used_pool_id,
        )
        session.add_all(journal)

        shelter.total_net_payout_cents += net_shelter_payout
        if pledge_source == "carecard_premium" and moment_id is not None:
            moment = await session.scalar(
                select(PetMoment).where(PetMoment.id == moment_id).with_for_update()
            )
            if moment is not None:
                moment.carecard_unlocked = True

        if bounty is not None:
            credit_toward_target = gross_amount_cents + sponsor_match
            bounty.funded_amount_cents = min(
                bounty.target_amount_cents,
                bounty.funded_amount_cents + credit_toward_target,
            )
            if bounty.funded_amount_cents >= bounty.target_amount_cents:
                bounty.status = "funded"

        await session.commit()
        read_cache.clear()
    except IntegrityError as exc:
        await session.rollback()
        await log_abuse_event(
            session,
            event_type="replay_blocked",
            endpoint=endpoint,
            client_ip_hash=client_ip_hash,
            device_fingerprint_hash=device_fp_hash,
            severity="high",
            details={"reason": "concurrent_idempotency_race_blocked"},
        )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Duplicate concurrent idempotency_key blocked.",
        ) from exc
    return {
        "pledge_id": str(pledge.id),
        "receipt_code": receipt_code,
        "pledge_source": pledge_source,
        "is_simulated": True,
        "disclosure": "Simulated Sandbox (No Real Charge)",
        "gross_amount_cents": gross_amount_cents,
        "simulated_gateway_fee_cents": gateway_fee,
        "platform_ops_fee_cents": platform_ops_fee,
        "sponsor_match_amount_cents": sponsor_match,
        "net_shelter_payout_cents": net_shelter_payout,
        "shelter_name": shelter.name,
        "bounty_status": bounty.status if bounty else None,
        "bounty_funded_amount_cents": bounty.funded_amount_cents if bounty else None,
        "bounty_target_amount_cents": bounty.target_amount_cents if bounty else None,
    }


async def commit_share_match_transaction(
    session: AsyncSession,
    *,
    idempotency_key: str,
    share_token: str,
    sponsor_pool_id: uuid.UUID | None,
    client_ip_hash: str,
    device_fp_hash: str,
    pow_nonce: str | None,
    endpoint: str,
) -> dict[str, Any]:
    """Execute an ACID $1.00 simulated sponsor share match on a verified PetMoment."""
    async with _sqlite_serial_guard(session):
        return await _commit_share_match_inner(
            session=session,
            idempotency_key=idempotency_key,
            share_token=share_token,
            sponsor_pool_id=sponsor_pool_id,
            client_ip_hash=client_ip_hash,
            device_fp_hash=device_fp_hash,
            pow_nonce=pow_nonce,
            endpoint=endpoint,
        )


async def _commit_share_match_inner(
    session: AsyncSession,
    *,
    idempotency_key: str,
    share_token: str,
    sponsor_pool_id: uuid.UUID | None,
    client_ip_hash: str,
    device_fp_hash: str,
    pow_nonce: str | None,
    endpoint: str,
) -> dict[str, Any]:
    await _reject_if_idempotency_replayed(
        session, idempotency_key, endpoint, client_ip_hash, device_fp_hash
    )

    moment = await session.scalar(
        select(PetMoment).where(PetMoment.share_token == share_token).with_for_update()
    )
    if moment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="PetMoment share_token not found.",
        )
    if moment.share_match_claimed:
        await log_abuse_event(
            session,
            event_type="replay_blocked",
            endpoint=endpoint,
            client_ip_hash=client_ip_hash,
            device_fingerprint_hash=device_fp_hash,
            severity="high",
            details={"reason": "share_token_already_claimed", "share_token": share_token},
        )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Sponsor share match already claimed for this share_token.",
        )
    if moment.matched_pet_id is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="PetMoment has no matched Shelter Twin pet.",
        )

    pet = await session.scalar(select(Pet).where(Pet.id == moment.matched_pet_id))
    if pet is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Matched Shelter Twin pet not found.",
        )

    shelter = await session.scalar(
        select(Shelter).where(Shelter.id == pet.shelter_id).with_for_update()
    )
    if shelter is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Associated shelter not found.",
        )

    used_pool_id, match_cents = await _lock_and_consume_sponsor_pool(
        session=session,
        sponsor_pool_id=sponsor_pool_id,
        requested_cents=None,
        endpoint=endpoint,
        client_ip_hash=client_ip_hash,
        device_fp_hash=device_fp_hash,
        strict_required=True,
    )

    open_bounty = await session.scalar(
        select(LiftBounty)
        .where(LiftBounty.pet_id == pet.id, LiftBounty.status == "open")
        .order_by(LiftBounty.lift_per_dollar.desc())
        .limit(1)
        .with_for_update()
    )

    receipt_code = _generate_receipt_code()
    pledge = Pledge(
        idempotency_key=idempotency_key,
        pledge_source="studio_share_match",
        shelter_id=shelter.id,
        pet_id=pet.id,
        bounty_id=open_bounty.id if open_bounty else None,
        sponsor_pool_id=used_pool_id,
        donor_alias="Verified Social Share Sponsor Match",
        gross_amount_cents=0,
        simulated_gateway_fee_cents=0,
        platform_ops_fee_cents=0,
        sponsor_match_amount_cents=match_cents,
        net_shelter_payout_cents=match_cents,
        status="committed",
        is_simulated=True,
        client_ip_hash=client_ip_hash,
        device_fingerprint_hash=device_fp_hash,
        pow_nonce=pow_nonce,
        receipt_code=receipt_code,
    )
    session.add(pledge)
    try:
        await session.flush()

        journal = _build_balanced_journal(
            pledge=pledge,
            shelter_id=shelter.id,
            sponsor_pool_id=used_pool_id,
        )
        session.add_all(journal)

        moment.share_match_claimed = True
        shelter.total_net_payout_cents += match_cents
        if open_bounty is not None:
            open_bounty.funded_amount_cents = min(
                open_bounty.target_amount_cents,
                open_bounty.funded_amount_cents + match_cents,
            )
            if open_bounty.funded_amount_cents >= open_bounty.target_amount_cents:
                open_bounty.status = "funded"

        await session.commit()
        read_cache.clear()
    except IntegrityError as exc:
        await session.rollback()
        await log_abuse_event(
            session,
            event_type="replay_blocked",
            endpoint=endpoint,
            client_ip_hash=client_ip_hash,
            device_fingerprint_hash=device_fp_hash,
            severity="high",
            details={"reason": "concurrent_share_match_race_blocked"},
        )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Duplicate concurrent idempotency_key or share_token blocked.",
        ) from exc
    return {
        "pledge_id": str(pledge.id),
        "receipt_code": receipt_code,
        "pledge_source": "studio_share_match",
        "is_simulated": True,
        "disclosure": "Simulated Sandbox (No Real Charge)",
        "gross_amount_cents": 0,
        "simulated_gateway_fee_cents": 0,
        "platform_ops_fee_cents": 0,
        "sponsor_match_amount_cents": match_cents,
        "net_shelter_payout_cents": match_cents,
        "shelter_name": shelter.name,
        "bounty_status": open_bounty.status if open_bounty else None,
        "bounty_funded_amount_cents": open_bounty.funded_amount_cents if open_bounty else None,
        "bounty_target_amount_cents": open_bounty.target_amount_cents if open_bounty else None,
    }
