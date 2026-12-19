"""Anti-abuse protections: rate limiting, JS hashcash PoW, honeypot, and duplicate quarantine."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from collections import defaultdict, deque
from typing import Any

from fastapi import HTTPException, Request, status
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.cache import read_cache
from backend.config import get_settings
from backend.models import AbuseAuditLog, Pet

DEFAULT_POW_DIFFICULTY_BITS = 12
POW_TTL_SECONDS = 300
PHASH_MAX_HAMMING_DISTANCE = 6
TFIDF_DUPLICATE_THRESHOLD = 0.88


def hash_identifier(raw_value: str) -> str:
    """Create a salted SHA-256 hash so raw IPs/fingerprints are never stored."""
    salt = get_settings().secret_salt
    return hashlib.sha256(f"{salt}:{raw_value}".encode("utf-8")).hexdigest()[:32]


def extract_client_hashes(request: Request, fingerprint_header: str | None = None) -> tuple[str, str]:
    """Derive privacy-preserving client IP and device fingerprint hashes from request."""
    forwarded = request.headers.get("x-forwarded-for", "")
    raw_ip = forwarded.split(",")[0].strip() if forwarded else (
        request.client.host if request.client else "unknown"
    )
    raw_fp = (
        fingerprint_header
        or request.headers.get("x-device-fingerprint")
        or request.headers.get("user-agent")
        or "unknown-device"
    )
    return hash_identifier(raw_ip), hash_identifier(raw_fp)


class SlidingWindowRateLimiter:
    """Bounded in-memory sliding-window rate limiter keyed by scope + hashed identity."""

    def __init__(self, max_keys: int = 10_000) -> None:
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._max_keys = max_keys

    def reset(self) -> None:
        """Clear all rate-limit buckets (used by isolated test fixtures)."""
        self._buckets.clear()

    def check_and_record(
        self,
        scope: str,
        identities: list[str],
        max_requests: int,
        window_seconds: int,
    ) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds) for all provided identity hashes."""
        now = time.monotonic()
        cutoff = now - window_seconds

        if len(self._buckets) > self._max_keys:
            stale_keys = [
                k for k, dq in self._buckets.items() if not dq or dq[-1] < cutoff
            ]
            for k in stale_keys:
                del self._buckets[k]

        for ident in identities:
            key = f"{scope}:{ident}"
            dq = self._buckets[key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= max_requests:
                retry_after = max(1, int(dq[0] + window_seconds - now) + 1)
                return False, retry_after

        for ident in identities:
            self._buckets[f"{scope}:{ident}"].append(now)
        return True, 0


rate_limiter = SlidingWindowRateLimiter()


class PowChallengeManager:
    """Stateless HMAC-signed hashcash PoW issuer with bounded replay cache."""

    def __init__(self, max_used: int = 10_000) -> None:
        self._used: dict[str, float] = {}
        self._max_used = max_used

    def reset(self) -> None:
        self._used.clear()

    def issue_challenge(self, difficulty_bits: int = DEFAULT_POW_DIFFICULTY_BITS) -> dict[str, Any]:
        """Issue a signed PoW challenge payload for browser JS hashcash solving."""
        issued_at = int(time.time())
        expires_at = issued_at + POW_TTL_SECONDS
        nonce_seed = secrets.token_hex(12)
        challenge = f"{issued_at}.{difficulty_bits}.{nonce_seed}"
        sig = self._sign(challenge)
        return {
            "challenge": challenge,
            "difficulty_bits": difficulty_bits,
            "expires_at": expires_at,
            "signature": sig,
        }

    def solve_for_testing(self, challenge_payload: dict[str, Any]) -> str:
        """Solve a challenge deterministically (used in automated verification/tests)."""
        challenge = challenge_payload["challenge"]
        bits = int(challenge_payload["difficulty_bits"])
        nonce = 0
        while True:
            cand = str(nonce)
            if self._meets_difficulty(challenge, cand, bits):
                return cand
            nonce += 1

    def verify_and_consume(
        self,
        challenge: str | None,
        nonce: str | None,
        signature: str | None,
    ) -> tuple[bool, str]:
        """Verify HMAC signature, expiry, difficulty bits, and single-use replay."""
        if not challenge or not nonce or not signature:
            return False, "Missing proof-of-work challenge, nonce, or signature."

        expected_sig = self._sign(challenge)
        if not hmac.compare_digest(expected_sig, signature):
            return False, "Invalid proof-of-work signature."

        parts = challenge.split(".")
        if len(parts) != 3:
            return False, "Malformed proof-of-work challenge."

        try:
            issued_at = int(parts[0])
            difficulty_bits = int(parts[1])
        except ValueError:
            return False, "Corrupt proof-of-work challenge metadata."

        now = time.time()
        if now > issued_at + POW_TTL_SECONDS or issued_at > now + 30:
            return False, "Expired proof-of-work challenge."

        # Evict expired used tokens
        if len(self._used) > self._max_used:
            expired = [k for k, exp in self._used.items() if exp < now]
            for k in expired:
                del self._used[k]

        if challenge in self._used:
            return False, "Proof-of-work challenge already consumed (replay blocked)."

        if not self._meets_difficulty(challenge, nonce, difficulty_bits):
            return False, "Proof-of-work nonce does not satisfy difficulty target."

        self._used[challenge] = issued_at + POW_TTL_SECONDS
        return True, "ok"

    @staticmethod
    def _sign(challenge: str) -> str:
        secret = get_settings().secret_salt.encode("utf-8")
        return hmac.new(secret, challenge.encode("utf-8"), hashlib.sha256).hexdigest()

    @staticmethod
    def _meets_difficulty(challenge: str, nonce: str, difficulty_bits: int) -> bool:
        digest = hashlib.sha256(f"{challenge}:{nonce}".encode("utf-8")).digest()
        full_bytes, rem_bits = divmod(difficulty_bits, 8)
        if any(digest[i] != 0 for i in range(full_bytes)):
            return False
        if rem_bits > 0:
            mask = 0xFF << (8 - rem_bits) & 0xFF
            if (digest[full_bytes] & mask) != 0:
                return False
        return True


pow_manager = PowChallengeManager()


async def log_abuse_event(
    session: AsyncSession,
    event_type: str,
    endpoint: str,
    client_ip_hash: str,
    device_fingerprint_hash: str | None = None,
    severity: str = "medium",
    details: dict[str, Any] | None = None,
    commit: bool = True,
) -> None:
    """Persist an anti-abuse event in abuse_audit_logs."""
    session.add(
        AbuseAuditLog(
            event_type=event_type,
            endpoint=endpoint,
            client_ip_hash=client_ip_hash,
            device_fingerprint_hash=device_fingerprint_hash,
            severity=severity,
            details=details or {},
        )
    )
    if commit:
        await session.commit()
        read_cache.clear()
    else:
        await session.flush()


async def enforce_anti_bot_guards(
    session: AsyncSession,
    endpoint: str,
    client_ip_hash: str,
    device_fingerprint_hash: str,
    scope: str,
    max_requests: int,
    window_seconds: int,
    honeypot_value: str | None,
    pow_challenge: str | None,
    pow_nonce: str | None,
    pow_signature: str | None,
) -> None:
    """Run honeypot, sliding-window rate limit, and PoW checks with audit logging."""
    if honeypot_value and honeypot_value.strip():
        await log_abuse_event(
            session,
            event_type="honeypot_triggered",
            endpoint=endpoint,
            client_ip_hash=client_ip_hash,
            device_fingerprint_hash=device_fingerprint_hash,
            severity="high",
            details={"field_populated": True},
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Automated submission rejected by anti-bot verification.",
        )

    allowed, retry_after = rate_limiter.check_and_record(
        scope=scope,
        identities=[client_ip_hash, device_fingerprint_hash],
        max_requests=max_requests,
        window_seconds=window_seconds,
    )
    if not allowed:
        await log_abuse_event(
            session,
            event_type="rate_limit_blocked",
            endpoint=endpoint,
            client_ip_hash=client_ip_hash,
            device_fingerprint_hash=device_fingerprint_hash,
            severity="medium",
            details={"scope": scope, "retry_after_seconds": retry_after},
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded. Retry after {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )

    pow_ok, pow_reason = pow_manager.verify_and_consume(
        challenge=pow_challenge,
        nonce=pow_nonce,
        signature=pow_signature,
    )
    if not pow_ok:
        event_type = "replay_blocked" if "replay" in pow_reason.lower() else "pow_failed"
        await log_abuse_event(
            session,
            event_type=event_type,
            endpoint=endpoint,
            client_ip_hash=client_ip_hash,
            device_fingerprint_hash=device_fingerprint_hash,
            severity="high",
            details={"reason": pow_reason},
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=pow_reason,
        )


def _hex_hamming_distance(hex_a: str, hex_b: str) -> int | None:
    """Compute bit-level Hamming distance between two 64-bit hex pHashes."""
    if len(hex_a) != len(hex_b):
        return None
    try:
        val = int(hex_a, 16) ^ int(hex_b, 16)
    except ValueError:
        return None
    return val.bit_count()


async def detect_duplicate_appeal(
    session: AsyncSession,
    phash_hex: str,
    description: str,
) -> tuple[bool, str | None, str | None]:
    """Check active catalog pets for perceptual-hash or TF-IDF text duplicates.

    Returns (is_duplicate, abuse_event_type, human_reason).
    """
    rows = (
        await session.execute(
            select(Pet.id, Pet.external_pet_id, Pet.name, Pet.photo_phash, Pet.description)
            .where(Pet.quarantine_status == "active")
        )
    ).all()

    # 1) Perceptual hash (pHash) near-duplicate photo check
    for pet_id, ext_id, pet_name, existing_phash, _ in rows:
        dist = _hex_hamming_distance(phash_hex, existing_phash or "")
        if dist is not None and dist <= PHASH_MAX_HAMMING_DISTANCE:
            return (
                True,
                "duplicate_phash_quarantined",
                f"Photo matches active listing '{pet_name}' ({ext_id or pet_id}) within pHash distance {dist}.",
            )

    # 2) TF-IDF cosine similarity duplicate appeal text check
    cleaned = description.strip()
    if len(cleaned) >= 25 and rows:
        corpus = [r[4] or "" for r in rows] + [cleaned]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        matrix = vectorizer.fit_transform(corpus)
        sims = cosine_similarity(matrix[-1:], matrix[:-1])[0]
        best_idx = int(sims.argmax())
        best_sim = float(sims[best_idx])
        if best_sim >= TFIDF_DUPLICATE_THRESHOLD:
            matched_row = rows[best_idx]
            return (
                True,
                "duplicate_tfidf_quarantined",
                f"Appeal description matches active listing '{matched_row[2]}' ({matched_row[1] or matched_row[0]}) with TF-IDF similarity {best_sim:.3f}.",
            )

    return False, None, None
