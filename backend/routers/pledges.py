"""ACID simulated pledge and sponsor share-match endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database import get_db
from backend.ledger import commit_pledge_transaction, commit_share_match_transaction
from backend.schemas import (
    PledgeCreateRequest,
    PledgeReceiptResponse,
    ShareMatchRequest,
)
from backend.security import enforce_anti_bot_guards, extract_client_hashes

router = APIRouter(prefix="/api", tags=["pledges"])


@router.post("/pledges", response_model=PledgeReceiptResponse)
async def create_pledge(
    payload: PledgeCreateRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> PledgeReceiptResponse:
    """Commit an ACID double-entry simulated pledge with anti-bot protection."""
    ip_hash, fp_hash = extract_client_hashes(request)
    await enforce_anti_bot_guards(
        session=db,
        endpoint="/api/pledges",
        client_ip_hash=ip_hash,
        device_fingerprint_hash=fp_hash,
        scope="pledges",
        max_requests=10,
        window_seconds=60,
        honeypot_value=payload.hp_website,
        pow_challenge=payload.pow_challenge,
        pow_nonce=payload.pow_nonce,
        pow_signature=payload.pow_signature,
    )

    receipt = await commit_pledge_transaction(
        session=db,
        idempotency_key=payload.idempotency_key,
        pledge_source=payload.pledge_source,
        pet_id=payload.pet_id,
        bounty_id=payload.bounty_id,
        gross_amount_cents=payload.gross_amount_cents,
        donor_alias=payload.donor_alias,
        apply_sponsor_match=payload.apply_sponsor_match,
        sponsor_pool_id=payload.sponsor_pool_id,
        moment_id=payload.moment_id,
        client_ip_hash=ip_hash,
        device_fp_hash=fp_hash,
        pow_nonce=payload.pow_nonce,
        endpoint="/api/pledges",
    )
    return PledgeReceiptResponse(**receipt)


@router.post("/share-match", response_model=PledgeReceiptResponse)
async def trigger_share_match(
    payload: ShareMatchRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> PledgeReceiptResponse:
    """Trigger a rate-limited, PoW-verified $1.00 simulated sponsor share match."""
    ip_hash, fp_hash = extract_client_hashes(request)
    await enforce_anti_bot_guards(
        session=db,
        endpoint="/api/share-match",
        client_ip_hash=ip_hash,
        device_fingerprint_hash=fp_hash,
        scope="share_match",
        max_requests=5,
        window_seconds=60,
        honeypot_value=payload.hp_website,
        pow_challenge=payload.pow_challenge,
        pow_nonce=payload.pow_nonce,
        pow_signature=payload.pow_signature,
    )

    receipt = await commit_share_match_transaction(
        session=db,
        idempotency_key=payload.idempotency_key,
        share_token=payload.share_token,
        sponsor_pool_id=payload.sponsor_pool_id,
        client_ip_hash=ip_hash,
        device_fp_hash=fp_hash,
        pow_nonce=payload.pow_nonce,
        endpoint="/api/share-match",
    )
    return PledgeReceiptResponse(**receipt)
