"""Server-rendered Jinja2 page routes and embeddable widget JS route for PawLift."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database import get_db
from backend.models import Pet, Shelter

FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"
TEMPLATES_DIR = FRONTEND_DIR / "templates"
WIDGET_JS_PATH = FRONTEND_DIR / "static" / "js" / "pawlift-widget.js"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter(tags=["pages"])


@router.get("/", response_class=HTMLResponse)
async def uplift_feed_page(request: Request) -> HTMLResponse:
    """Render the Shelter Uplift Feed marketplace ranked by lift-per-dollar."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"active_nav": "feed", "page_title": "Shelter Uplift Feed"},
    )


@router.get("/studio", response_class=HTMLResponse)
async def studio_page(request: Request) -> HTMLResponse:
    """Render the PawScore & Shelter Twin viral studio page."""
    return templates.TemplateResponse(
        request=request,
        name="studio.html",
        context={"active_nav": "studio", "page_title": "PawScore & Shelter Twin Studio"},
    )


@router.get("/submit", response_class=HTMLResponse)
async def rescuer_submit_page(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> HTMLResponse:
    """Render the Rescuer Intake Portal with real-time duplicate quarantine."""
    shelters = (await db.scalars(select(Shelter).order_by(Shelter.name.asc()))).all()
    return templates.TemplateResponse(
        request=request,
        name="submit.html",
        context={
            "active_nav": "submit",
            "page_title": "Rescuer Intake Portal",
            "shelters": [{"id": str(s.id), "name": s.name, "city": s.city} for s in shelters],
        },
    )


@router.get("/widget-demo", response_class=HTMLResponse)
async def widget_demo_page(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> HTMLResponse:
    """Render mock PetFinder.my listing page demonstrating the 1-line embeddable widget."""
    sample_pets = (
        await db.scalars(
            select(Pet)
            .where(Pet.quarantine_status == "active")
            .order_by(Pet.external_pet_id.asc())
            .limit(8)
        )
    ).all()
    return templates.TemplateResponse(
        request=request,
        name="widget_demo.html",
        context={
            "active_nav": "widget",
            "page_title": "1-Line PetFinder.my Widget Demo",
            "sample_pets": [
                {
                    "ref": p.external_pet_id or str(p.id),
                    "name": p.name,
                    "breed1": p.breed1,
                    "age_months": p.age_months,
                    "photo_url": p.photo_url,
                    "description": p.description,
                }
                for p in sample_pets
            ],
        },
    )


@router.get("/embed/pawlift-widget.js")
async def serve_embeddable_widget_js() -> FileResponse:
    """Serve the lightweight 1-line drop-in PetFinder.my widget script."""
    return FileResponse(path=str(WIDGET_JS_PATH), media_type="application/javascript")


@router.get("/carecard", response_class=HTMLResponse)
async def carecard_page(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> HTMLResponse:
    """Render the $3.00 simulated CareCard & QR Lost-Pet Emergency Kit page."""
    twin_rows = (
        await db.execute(
            select(Pet, Shelter.name)
            .join(Shelter, Pet.shelter_id == Shelter.id)
            .where(Pet.quarantine_status == "active")
            .order_by(Pet.days_waiting.desc())
            .limit(10)
        )
    ).all()
    twins = [
        {
            "id": str(pet.id),
            "name": pet.name,
            "breed1": pet.breed1,
            "shelter_name": shelter_name,
        }
        for pet, shelter_name in twin_rows
    ]
    return templates.TemplateResponse(
        request=request,
        name="carecard.html",
        context={
            "active_nav": "carecard",
            "page_title": "CareCard & QR Emergency Kit",
            "shelter_twins": twins,
        },
    )


@router.get("/impact", response_class=HTMLResponse)
async def impact_page(request: Request) -> HTMLResponse:
    """Render the live public ledger, anti-abuse, and cost-per-1,000-MAU dashboard."""
    return templates.TemplateResponse(
        request=request,
        name="impact.html",
        context={
            "active_nav": "impact",
            "page_title": "Live Economics & Impact Ledger",
        },
    )
