from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    roc_auc_score,
)


def evaluate_predictions(
    y_true: Any,
    y_pred: Any,
    task_type: str,
    y_proba: Any = None,
) -> tuple[dict[str, Any], str, float]:
    """Compute standardized evaluation metrics and return (metrics_dict, primary_name, primary_value)."""
    if task_type == "classification":
        y_true_arr = np.asarray(y_true)
        y_pred_arr = np.asarray(y_pred)
        unique_classes = np.unique(y_true_arr)
        average_mode = "binary" if len(unique_classes) <= 2 else "weighted"

        acc = float(accuracy_score(y_true_arr, y_pred_arr))
        prec = float(precision_score(y_true_arr, y_pred_arr, average=average_mode, zero_division=0))
        rec = float(recall_score_safe(y_true_arr, y_pred_arr, average_mode))
        f1 = float(f1_score(y_true_arr, y_pred_arr, average=average_mode, zero_division=0))
        cm = confusion_matrix(y_true_arr, y_pred_arr).tolist()

        metrics: dict[str, Any] = {
            "accuracy": round(acc, 6),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1_score": round(f1, 6),
            "confusion_matrix": cm,
        }

        if y_proba is not None and len(unique_classes) == 2:
            try:
                proba_arr = np.asarray(y_proba)
                pos_scores = proba_arr[:, 1] if proba_arr.ndim == 2 else proba_arr
                metrics["roc_auc"] = round(float(roc_auc_score(y_true_arr, pos_scores)), 6)
            except Exception:
                pass

        return metrics, "f1_score", round(f1, 6)

    y_true_num = np.asarray(y_true, dtype=float)
    y_pred_num = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true_num, y_pred_num))
    mse = float(mean_squared_error(y_true_num, y_pred_num))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true_num, y_pred_num))

    metrics = {
        "mae": round(mae, 6),
        "mse": round(mse, 6),
        "rmse": round(rmse, 6),
        "r2_score": round(r2, 6),
    }
    return metrics, "r2_score", round(r2, 6)


def recall_score_safe(y_true: np.ndarray, y_pred: np.ndarray, average_mode: str) -> float:
    """Compute recall with zero_division protection."""
    from sklearn.metrics import recall_score

    return float(recall_score(y_true, y_pred, average=average_mode, zero_division=0))


def compare_champion_challenger(
    champion_metric: float,
    challenger_metric: float,
    metric_name: str,
    min_improvement_delta: float = 0.0,
) -> dict[str, Any]:
    """Evaluate whether a challenger model passes the promotion gate."""
    higher_is_better = metric_name not in ("rmse", "mae", "mse")
    if higher_is_better:
        delta = challenger_metric - champion_metric
        passed = delta >= min_improvement_delta
    else:
        delta = champion_metric - challenger_metric
        passed = delta >= min_improvement_delta

    return {
        "metric_name": metric_name,
        "champion_value": round(float(champion_metric), 6),
        "challenger_value": round(float(challenger_metric), 6),
        "improvement_delta": round(float(delta), 6),
        "min_required_delta": round(float(min_improvement_delta), 6),
        "passed_gate": bool(passed),
    }
