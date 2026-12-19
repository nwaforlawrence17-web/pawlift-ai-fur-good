"""PawLift FastAPI application entry point."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

import psutil
from fastapi import FastAPI, Request, Response, status
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from backend.config import get_settings
from backend.database import check_db_connection, engine
from backend.ml_engine import ml_engine
from backend.routers.feed import router as feed_router
from backend.routers.impact import router as impact_router
from backend.routers.inference import router as inference_router
from backend.routers.pages import router as pages_router
from backend.routers.pledges import router as pledges_router
from backend.routers.rescuer import router as rescuer_router
from backend.routers.security import router as security_router
from backend.routers.studio import router as studio_router
from backend.schemas import HealthResponse

STATIC_DIR = Path(__file__).resolve().parent.parent / "frontend" / "static"

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm up CPU ML models on startup and dispose DB engine pool on shutdown."""
    ml_engine.load()
    yield
    await engine.dispose()


app = FastAPI(
    title="PawLift API",
    description="Ultra-low-cost CPU-only AI fundraising engine for PetFinder.my – AI Fur Good.",
    version="0.4.0",
    lifespan=lifespan,
)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def _static_js_revalidation(request: Request, call_next):
    path = request.url.path
    is_widget_cors = path.startswith("/api/widget/") or path.startswith("/embed/")
    if is_widget_cors and request.method == "OPTIONS":
        return Response(
            status_code=status.HTTP_204_NO_CONTENT,
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "GET, OPTIONS",
                "Access-Control-Allow-Headers": "*",
            },
        )
    response = await call_next(request)
    if path.startswith("/static/js/"):
        response.headers.setdefault("Cache-Control", "no-cache")
    if is_widget_cors:
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
    return response
app.include_router(pages_router)
app.include_router(feed_router)
app.include_router(impact_router)
app.include_router(inference_router)
app.include_router(studio_router)
app.include_router(pledges_router)
app.include_router(rescuer_router)
app.include_router(security_router)


@app.exception_handler(UnidentifiedImageError)
@app.exception_handler(Image.DecompressionBombError)
async def pillow_validation_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Convert any stray image decoding exception into a clean HTTP 422 JSON error."""
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": f"Invalid image upload: {type(exc).__name__}"},
    )


def get_process_rss_mb() -> float:
    """Measure current process resident set size (RSS) in megabytes."""
    rss_bytes = psutil.Process(os.getpid()).memory_info().rss
    return round(rss_bytes / (1024 * 1024), 2)


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check() -> JSONResponse:
    """Report database connectivity and live process RAM usage against ceiling."""
    db_ok, db_latency_ms, db_error = await check_db_connection()
    rss_mb = get_process_rss_mb()
    within_budget = rss_mb < settings.max_ram_mb
    overall_status = "ok" if (db_ok and within_budget) else "degraded"

    payload = HealthResponse(
        status=overall_status,
        app_name=settings.app_name,
        environment=settings.app_env,
        simulated_sandbox_mode=settings.simulated_sandbox_mode,
        database_connected=db_ok,
        db_latency_ms=db_latency_ms,
        db_error=db_error,
        memory_rss_mb=rss_mb,
        memory_ceiling_mb=settings.max_ram_mb,
        memory_within_budget=within_budget,
    )
    http_status = (
        status.HTTP_200_OK if db_ok else status.HTTP_503_SERVICE_UNAVAILABLE
    )
    return JSONResponse(status_code=http_status, content=payload.model_dump())
