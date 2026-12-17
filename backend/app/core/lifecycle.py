from enum import Enum


class ModelLifecycleStatus(str, Enum):
    """Supported ModelGuard AI lifecycle states for trained model versions."""

    TRAINED = "Trained"
    READY_FOR_DEPLOYMENT = "Ready for deployment"
    DEPLOYED = "Deployed"
    MONITORING = "Monitoring"
    DRIFT_DETECTED = "Drift detected"
    RETRAINING = "Retraining"
    ARCHIVED = "Archived"
    REJECTED = "Rejected"


ACTIVE_SERVING_STATUSES = {
    ModelLifecycleStatus.DEPLOYED.value,
    ModelLifecycleStatus.MONITORING.value,
    ModelLifecycleStatus.DRIFT_DETECTED.value,
    ModelLifecycleStatus.RETRAINING.value,
}

DEPLOYABLE_STATUSES = {
    ModelLifecycleStatus.TRAINED.value,
    ModelLifecycleStatus.READY_FOR_DEPLOYMENT.value,
    ModelLifecycleStatus.ARCHIVED.value,
    ModelLifecycleStatus.DEPLOYED.value,
    ModelLifecycleStatus.MONITORING.value,
    ModelLifecycleStatus.DRIFT_DETECTED.value,
}
