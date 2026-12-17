from fastapi import APIRouter

from app.api.alerts import router as alerts_router
from app.api.auth import router as auth_router
from app.api.datasets import router as datasets_router
from app.api.deployments import router as deployments_router
from app.api.health import router as health_router
from app.api.models import router as models_router
from app.api.monitoring import router as monitoring_router
from app.api.predictions import router as predictions_router
from app.api.reports import router as reports_router
from app.api.retraining import router as retraining_router
from app.api.training import router as training_router
from app.api.watchdog import router as watchdog_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(auth_router)
api_router.include_router(datasets_router)
api_router.include_router(training_router)
api_router.include_router(models_router)
api_router.include_router(deployments_router)
api_router.include_router(predictions_router)
api_router.include_router(monitoring_router)
api_router.include_router(retraining_router)
api_router.include_router(watchdog_router)
api_router.include_router(alerts_router)
api_router.include_router(reports_router)
