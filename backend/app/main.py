from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.router import api_router
from app.core.config import settings
from app.core.logging import setup_logging
from app.db.session import check_db_connection, init_db
from app.services.watchdog_service import (
    start_watchdog_scheduler,
    stop_watchdog_scheduler,
)

setup_logging()
logger = logging.getLogger(__name__)


def ensure_storage_dirs() -> None:
    """Create local storage subdirectories for datasets, models, and drift reports."""
    subdirs = [
        Path(settings.storage_dir) / "datasets" / "raw",
        Path(settings.storage_dir) / "datasets" / "processed",
        Path(settings.storage_dir) / "models",
        Path(settings.storage_dir) / "reports",
    ]
    for directory in subdirs:
        directory.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize storage, PostgreSQL schema, and Cloud Watchdog scheduler."""
    ensure_storage_dirs()
    db_ok, db_detail = check_db_connection()
    if db_ok:
        init_db()
        start_watchdog_scheduler()
        logger.info("PostgreSQL verified, schema initialized, and Cloud Watchdog ready.")
    else:
        logger.warning(
            "PostgreSQL unreachable at startup (%s). "
            "Watchdog paused and API running in degraded mode until DATABASE_URL is reachable.",
            db_detail,
        )
    try:
        yield
    finally:
        stop_watchdog_scheduler()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Adaptive Machine Learning Deployment Framework with Continuous Monitoring "
        "and Self-Correction Using Cloud Watchdog."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    """Prevent sensitive tracebacks or credentials from leaking in API responses."""
    logger.exception("Unhandled API exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred."},
    )


app.include_router(api_router, prefix=settings.api_v1_prefix)


@app.get("/", tags=["Root"])
def root() -> dict[str, str]:
    """Return basic service metadata and Swagger documentation URL."""
    return {
        "service": settings.app_name,
        "docs": "/docs",
        "health": f"{settings.api_v1_prefix}/health",
    }
