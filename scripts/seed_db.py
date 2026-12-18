"""Idempotent synthetic seeder: 5 shelters, 50 rescue profiles + bounties, 3 sponsor pools."""

import asyncio
import hashlib
import random
import sys
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.database import AsyncSessionLocal, Base, engine
from backend.models import LiftBounty, Pet, Shelter, SponsorPool

SHELTER_SPECS = [
    {
        "name": "Klang Valley Paws Haven (Synthetic)",
        "slug": "klang-valley-paws-haven",
        "rescuer_external_id": "SYNTH-RESCUER-01",
        "state": "Selangor",
        "city": "Petaling Jaya",
        "contact_email": "intake@klangvalleypaws.example.org",
        "verified_status": "verified",
    },
    {
        "name": "Penang Street Tails Rescue (Synthetic)",
        "slug": "penang-street-tails",
        "rescuer_external_id": "SYNTH-RESCUER-02",
        "state": "Penang",
        "city": "George Town",
        "contact_email": "care@penangtails.example.org",
        "verified_status": "verified",
    },
    {
        "name": "Johor Second Chance Shelter (Synthetic)",
        "slug": "johor-second-chance",
        "rescuer_external_id": "SYNTH-RESCUER-03",
        "state": "Johor",
        "city": "Johor Bahru",
        "contact_email": "team@johorsecondchance.example.org",
        "verified_status": "verified",
    },
    {
        "name": "KL Urban Whiskers Sanctuary (Synthetic)",
        "slug": "kl-urban-whiskers",
        "rescuer_external_id": "SYNTH-RESCUER-04",
        "state": "Kuala Lumpur",
        "city": "Cheras",
        "contact_email": "whiskers@klurban.example.org",
        "verified_status": "verified",
    },
    {
        "name": "Perak Gentle Souls Rescue (Synthetic)",
        "slug": "perak-gentle-souls",
        "rescuer_external_id": "SYNTH-RESCUER-05",
        "state": "Perak",
        "city": "Ipoh",
        "contact_email": "hello@perakgentlesouls.example.org",
        "verified_status": "pending",
    },
]

SPONSOR_POOL_SPECS = [
    {
        "sponsor_name": "PetWellness Malaysia (Simulated)",
        "campaign_title": "Clear-Eye & First-Shot Booster Match",
        "badge_text": "Simulated Sandbox Match ($1/share)",
        "total_budget_cents": 250_000,
        "remaining_budget_cents": 250_000,
        "match_per_share_cents": 100,
        "daily_cap_cents": 10_000,
        "daily_spent_cents": 0,
        "is_active": True,
        "is_simulated": True,
    },
    {
        "sponsor_name": "PawsForward Foundation (Simulated)",
        "campaign_title": "Invisible Gems Visibility Fund",
        "badge_text": "Simulated Sandbox Match ($1/share)",
        "total_budget_cents": 500_000,
        "remaining_budget_cents": 500_000,
        "match_per_share_cents": 100,
        "daily_cap_cents": 25_000,
        "daily_spent_cents": 0,
        "is_active": True,
        "is_simulated": True,
    },
    {
        "sponsor_name": "Klang Valley Pet Lovers (Simulated)",
        "campaign_title": "Long-Wait & Senior Rescue Pool",
        "badge_text": "Simulated Sandbox Match ($1/share)",
        "total_budget_cents": 150_000,
        "remaining_budget_cents": 150_000,
        "match_per_share_cents": 100,
        "daily_cap_cents": 7_500,
        "daily_spent_cents": 0,
        "is_active": True,
        "is_simulated": True,
    },
]

DOG_NAMES = [
    "Kopi", "Teh", "Milo", "Boba", "Luna", "Rocky", "Mango", "Bruno",
    "Daisy", "Biscuit", "Shadow", "Peanut", "Toby", "Kaya", "Nori",
    "Ziggy", "Simba", "Pepper", "Pebble", "Coco", "Ginger", "Scout",
    "Bailey", "Lucky", "Oreo",
]
CAT_NAMES = [
    "Mochi", "Oyen", "Ciku", "Laksa", "Pandan", "Susu", "Bintang", "Neko",
    "Cleo", "Pumpkin", "Miso", "Muffin", "Olive", "Tofu", "Saffron",
    "Hazel", "Chai", "Pip", "Smudge", "Willow", "Matcha", "Yuzu",
    "Dandelion", "Maple", "Juniper",
]
DOG_BREEDS = [
    "Malaysian Mixed Breed", "Terrier Mix", "Poodle Mix", "Golden Retriever Mix",
    "Labrador Mix", "Spitz Mix", "Jack Russell Mix",
]
CAT_BREEDS = [
    "Domestic Short Hair", "Tabby", "Calico", "Domestic Medium Hair",
    "Siamese Mix", "Tuxedo", "Tortoiseshell",
]
COLORS = ["Brown", "Black", "Golden", "Cream", "Orange", "White", "Gray"]

BOUNTY_CATALOG = {
    "vaccination": ("Core Vaccine Pack", 600, 0.14),
    "deworming": ("Deworming & Flea Course", 500, 0.11),
    "sterilization": ("Spay / Neuter Voucher", 1500, 0.18),
    "photo_retake": ("Clear-Eye Studio Photo Retake", 300, 0.12),
    "medical_care": ("Minor Injury Vet Checkup", 1200, 0.16),
}


def _build_bounties_for_pet(pet: Pet, rng: random.Random) -> list[LiftBounty]:
    """Derive realistic micro-bounties from actionable care and photo gaps."""
    candidates: list[tuple[str, str]] = []
    if pet.vaccinated != 1:
        candidates.append((
            "vaccination",
            "Completing core vaccinations boosts adopter confidence for indoor/family placement.",
        ))
    if pet.dewormed != 1:
        candidates.append((
            "deworming",
            "Verified deworming treatment removes health hesitation on first-time adopter checks.",
        ))
    if pet.sterilized != 1 and pet.age_months >= 6:
        candidates.append((
            "sterilization",
            "Pre-adoption sterilization substantially increases 30-day placement odds.",
        ))
    if pet.health != 1:
        candidates.append((
            "medical_care",
            "Documented vet clearance turns an overlooked injury listing into adoptable status.",
        ))
    if pet.photo_diagnostics.get("Blur") == 1 or pet.photo_diagnostics.get("Eyes") == 0:
        candidates.append((
            "photo_retake",
            "Retaking a sharp, eye-level daylight photo raises Pawpularity and click-through rate.",
        ))

    if not candidates:
        candidates.append((
            "photo_retake",
            "Adding an extra natural-light portrait increases gallery engagement.",
        ))

    bounties: list[LiftBounty] = []
    running_prob = pet.baseline_adoption_prob
    for b_type, explanation in candidates[:3]:
        title, cost_cents, raw_uplift = BOUNTY_CATALOG[b_type]
        jittered_uplift = round(raw_uplift * rng.uniform(0.85, 1.15), 4)
        prob_after = round(min(0.95, running_prob + jittered_uplift), 4)
        actual_delta = round(prob_after - running_prob, 4)
        lift_per_dollar = round(actual_delta / (cost_cents / 100.0), 4)
        bounties.append(
            LiftBounty(
                pet=pet,
                bounty_type=b_type,
                title=title,
                explanation_text=explanation,
                target_amount_cents=cost_cents,
                funded_amount_cents=0,
                predicted_prob_before=running_prob,
                predicted_prob_after=prob_after,
                delta_prob=actual_delta,
                lift_per_dollar=lift_per_dollar,
                status="open",
            )
        )
        running_prob = prob_after

    pet.projected_adoption_prob = round(running_prob, 4)
    return bounties


async def seed_database(session: AsyncSession) -> dict[str, int]:
    """Seed 5 shelters, 50 synthetic pets with lift bounties, and 3 sponsor pools."""
    existing_pets = await session.scalar(select(func.count(Pet.id)))
    existing_pools = await session.scalar(select(func.count(SponsorPool.id)))
    if (existing_pets or 0) >= 50 and (existing_pools or 0) >= 3:
        return {"shelters_created": 0, "pets_created": 0, "bounties_created": 0, "pools_created": 0}

    rng = random.Random(42)

    existing_shelters_res = await session.scalars(select(Shelter))
    shelter_by_slug = {s.slug: s for s in existing_shelters_res}
    shelters: list[Shelter] = []
    shelters_created = 0
    for spec in SHELTER_SPECS:
        existing = shelter_by_slug.get(spec["slug"])
        if existing is None:
            existing = Shelter(**spec)
            session.add(existing)
            shelters_created += 1
        shelters.append(existing)
    await session.flush()

    existing_pool_titles = set(
        await session.scalars(select(SponsorPool.campaign_title))
    )
    pools_created = 0
    for pool_spec in SPONSOR_POOL_SPECS:
        if pool_spec["campaign_title"] not in existing_pool_titles:
            session.add(SponsorPool(**pool_spec))
            pools_created += 1

    existing_pet_ids = set(
        await session.scalars(select(Pet.external_pet_id))
    )
    pets_created = 0
    bounties_created = 0
    for idx in range(50):
        external_id = f"SYNTH-PET-{idx + 1:03d}"
        if external_id in existing_pet_ids:
            continue

        species = 1 if idx < 25 else 2
        name = DOG_NAMES[idx] if species == 1 else CAT_NAMES[idx - 25]
        breed1 = rng.choice(DOG_BREEDS if species == 1 else CAT_BREEDS)
        shelter = shelters[idx % len(shelters)]
        age_months = rng.choice([2, 3, 5, 8, 12, 18, 24, 36, 48, 72, 96])
        vaccinated = rng.choices([1, 2, 3], weights=[0.4, 0.45, 0.15])[0]
        dewormed = rng.choices([1, 2, 3], weights=[0.45, 0.45, 0.10])[0]
        sterilized = rng.choices([1, 2, 3], weights=[0.35, 0.55, 0.10])[0]
        health = rng.choices([1, 2, 3], weights=[0.75, 0.20, 0.05])[0]
        days_waiting = rng.randint(7, 260)

        eyes = rng.choices([1, 0], weights=[0.65, 0.35])[0]
        face = rng.choices([1, 0], weights=[0.75, 0.25])[0]
        blur = rng.choices([0, 1], weights=[0.70, 0.30])[0]
        near = rng.choices([1, 0], weights=[0.55, 0.45])[0]
        diagnostics = {
            "Subject Focus": 1 if face else 0,
            "Eyes": eyes,
            "Face": face,
            "Near": near,
            "Action": rng.choice([0, 1]),
            "Accessory": rng.choice([0, 1]),
            "Group": 0,
            "Collage": 0,
            "Human": rng.choice([0, 1]),
            "Occlusion": 1 if blur else 0,
            "Info": 0,
            "Blur": blur,
        }
        pawpularity = round(
            max(12.0, min(94.0, 32.0 + 14.0 * eyes + 10.0 * face - 15.0 * blur + rng.uniform(-8, 18))),
            2,
        )
        baseline_prob = round(
            max(0.10, min(0.68, 0.42 - 0.001 * days_waiting - (0.09 if health != 1 else 0.0) - (0.07 if blur else 0.0) + rng.uniform(-0.08, 0.08))),
            4,
        )

        if health != 1:
            category = "medical_urgent"
        elif days_waiting >= 120:
            category = "longest_waiting"
        else:
            category = "invisible_gem"

        description = (
            f"{name} is a gentle {age_months}-month-old {breed1.lower()} rescued near "
            f"{shelter.city}, {shelter.state}. Friendly with caretakers and waiting {days_waiting} days "
            f"for a permanent home."
        )
        phash_hex = hashlib.sha256(f"phash-{external_id}".encode()).hexdigest()[:16]
        tfidf_sig = hashlib.sha256(description.lower().encode()).hexdigest()[:32]

        pet = Pet(
            shelter_id=shelter.id,
            external_pet_id=external_id,
            rescuer_id=shelter.rescuer_external_id or f"SYNTH-RESCUER-{idx % 5 + 1:02d}",
            name=name,
            species=species,
            age_months=age_months,
            breed1=breed1,
            breed2="Mixed" if "Mix" in breed1 else None,
            gender=rng.choice([1, 2]),
            color1=rng.choice(COLORS),
            maturity_size=rng.choice([1, 2, 3]),
            fur_length=rng.choice([1, 2, 3]),
            vaccinated=vaccinated,
            dewormed=dewormed,
            sterilized=sterilized,
            health=health,
            fee_myr=rng.choice([0, 0, 50, 100]),
            photo_amt=rng.randint(1, 5),
            description=description,
            photo_url=f"/static/seed/{'dog' if species == 1 else 'cat'}-{(idx % 10) + 1:02d}.jpg",
            photo_phash=phash_hex,
            description_tfidf_sig=tfidf_sig,
            embedding_index=idx,
            baseline_adoption_prob=baseline_prob,
            projected_adoption_prob=baseline_prob,
            pawpularity_score=pawpularity,
            photo_diagnostics=diagnostics,
            category_tag=category,
            quarantine_status="active",
            days_waiting=days_waiting,
            is_synthetic=True,
        )
        session.add(pet)
        bounties = _build_bounties_for_pet(pet, rng)
        session.add_all(bounties)
        pets_created += 1
        bounties_created += len(bounties)

    await session.commit()
    return {
        "shelters_created": shelters_created,
        "pets_created": pets_created,
        "bounties_created": bounties_created,
        "pools_created": pools_created,
    }


async def main() -> None:
    """Create tables if needed and run the idempotent synthetic seeder."""
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with AsyncSessionLocal() as session:
            summary = await seed_database(session)
        print(f"Seed complete: {summary}")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
