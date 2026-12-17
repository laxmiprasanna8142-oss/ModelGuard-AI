from fastapi import APIRouter

from app.core.config import settings
from app.db.session import check_db_connection

router = APIRouter(tags=["Health"])


@router.get("/health", summary="Check backend and database health")
def health_check() -> dict[str, object]:
    """Return service status, configuration summary, and PostgreSQL connectivity."""
    db_ok, db_detail = check_db_connection()
    return {
        "status": "ok" if db_ok else "degraded",
        "app_name": settings.app_name,
        "version": settings.app_version,
        "environment": settings.app_env,
        "database": {
            "connected": db_ok,
            "detail": db_detail,
        },
        "watchdog_enabled": settings.watchdog_enabled,
    }
