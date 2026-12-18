---
trigger: model_decision
description: Rules for ACID double-entry ledger integrity, anti-abuse defenses, duplicate quarantine, and strict input validation.
---

# Security, Anti-Abuse & Financial Ledger Rules

1. **ACID Double-Entry Ledger:** All pledge, sponsor-match, and CareCard transactions must run inside an atomic PostgreSQL transaction (`SELECT ... FOR UPDATE` on `sponsor_pools` and `lift_bounties`), using integer cents only.
2. **Accounting Invariant:** Every row in `pledges` must satisfy `gross_amount_cents + sponsor_match_amount_cents == simulated_gateway_fee_cents + platform_ops_fee_cents + net_shelter_payout_cents`, accompanied by balanced `DEBIT`/`CREDIT` postings in `ledger_entries`.
3. **Realistic Fee Modeling:** Model Stripe fees at `round(gross * 0.029) + 30` cents whenever `gross_amount_cents > 0`, and `0` cents for pure sponsor share matches.
4. **Anti-Bot & Anti-Drain Controls:** Enforce sliding-window IP/device-fingerprint rate limits (`HTTP 429`), sponsor daily budget caps, unique `idempotency_key` replay blocking, invisible client-side JS hashcash Proof-of-Work, and honeypot form fields. Log every block in `abuse_audit_logs`.
5. **Duplicate Appeal Quarantine:** On rescuer submission, compute perceptual hash (`pHash`) and text TF-IDF cosine similarity against active `pets`; auto-quarantine suspected duplicates (`quarantine_status = 'quarantined_duplicate'`) and log to `abuse_audit_logs`.
6. **Zero HTTP 500s on Bad Input:** Validate uploads by reading magic bytes / Pillow decoding (`JPEG`/`PNG`/`WEBP`, max `5 MB`, non-corrupt) and validate all fields with Pydantic v2 so malformed requests always return structured `HTTP 422` JSON.
