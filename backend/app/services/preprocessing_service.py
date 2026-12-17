from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)


INVALID_SENTINELS = {"", "na", "n/a", "null", "none", "nan", "?", "-", "inf", "-inf"}


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip numeric features using IQR bounds learned strictly on training data."""

    def __init__(self, factor: float = 1.5) -> None:
        self.factor = factor
        self.lower_bounds_: np.ndarray | None = None
        self.upper_bounds_: np.ndarray | None = None

    def fit(self, X: Any, y: Any = None) -> "IQRClipper":
        arr = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_bounds_ = q1 - self.factor * iqr
        self.upper_bounds_ = q3 + self.factor * iqr
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float).copy()
        if self.lower_bounds_ is not None and self.upper_bounds_ is not None:
            arr = np.clip(arr, self.lower_bounds_, self.upper_bounds_)
        return arr


def _clean_json_value(val: Any) -> Any:
    if pd.isna(val):
        return None
    if hasattr(val, "item"):
        val = val.item()
    if isinstance(val, float) and (np.isinf(val) or np.isnan(val)):
        return None
    return val


def inspect_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Produce preview, schema, missing/duplicate/invalid diagnostics, outliers, and stats."""
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    preview_df = df.head(15)
    preview_rows = [
        {str(k): _clean_json_value(v) for k, v in row.items()}
        for row in preview_df.to_dict(orient="records")
    ]

    duplicate_count = int(df.duplicated().sum())
    missing_by_col = {str(col): int(df[col].isna().sum()) for col in df.columns}
    total_missing = int(sum(missing_by_col.values()))

    invalid_details: dict[str, dict[str, Any]] = {}
    total_invalid = 0
    constant_columns: list[str] = []

    for col in df.columns:
        series = df[col]
        if series.nunique(dropna=True) <= 1:
            constant_columns.append(str(col))

        if pd.api.types.is_numeric_dtype(series):
            inf_count = int(np.isinf(series.dropna().to_numpy(dtype=float)).sum())
            if inf_count > 0:
                invalid_details[str(col)] = {"infinite_values": inf_count}
                total_invalid += inf_count
        else:
            str_vals = series.dropna().astype(str).str.strip()
            sentinel_mask = str_vals.str.lower().isin(INVALID_SENTINELS)
            sentinel_count = int(sentinel_mask.sum())

            coerced = pd.to_numeric(str_vals, errors="coerce")
            numeric_ratio = float(coerced.notna().mean()) if len(str_vals) > 0 else 0.0
            mixed_non_numeric = (
                int(coerced.isna().sum()) if 0.5 <= numeric_ratio < 1.0 else 0
            )
            col_invalid = sentinel_count + mixed_non_numeric
            if col_invalid > 0:
                invalid_details[str(col)] = {
                    "sentinel_or_blank": sentinel_count,
                    "mixed_non_numeric": mixed_non_numeric,
                }
                total_invalid += col_invalid

    outlier_summary: dict[str, dict[str, Any]] = {}
    descriptive_stats: dict[str, dict[str, Any]] = {}

    for col in numeric_cols:
        clean = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(clean) == 0:
            descriptive_stats[str(col)] = {"type": "numeric", "count": 0}
            continue

        q1 = float(clean.quantile(0.25))
        median = float(clean.quantile(0.50))
        q3 = float(clean.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        iqr_outliers = int(((clean < lower) | (clean > upper)).sum())

        std_val = float(clean.std(ddof=0))
        z_outliers = (
            int((np.abs((clean - float(clean.mean())) / std_val) > 3.0).sum())
            if std_val > 0
            else 0
        )

        outlier_summary[str(col)] = {
            "iqr_outliers": iqr_outliers,
            "zscore_outliers": z_outliers,
            "lower_bound": round(lower, 4),
            "upper_bound": round(upper, 4),
        }
        descriptive_stats[str(col)] = {
            "type": "numeric",
            "count": int(len(clean)),
            "mean": round(float(clean.mean()), 4),
            "std": round(std_val, 4),
            "min": round(float(clean.min()), 4),
            "25%": round(q1, 4),
            "50%": round(median, 4),
            "75%": round(q3, 4),
            "max": round(float(clean.max()), 4),
        }

    for col in categorical_cols:
        clean = df[col].dropna().astype(str)
        counts = clean.value_counts()
        descriptive_stats[str(col)] = {
            "type": "categorical",
            "count": int(len(clean)),
            "unique": int(clean.nunique()),
            "top": str(counts.index[0]) if len(counts) > 0 else None,
            "freq": int(counts.iloc[0]) if len(counts) > 0 else 0,
            "top_values": counts.head(5).to_dict(),
        }

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "numeric_columns": [str(c) for c in numeric_cols],
        "categorical_columns": [str(c) for c in categorical_cols],
        "preview_rows": preview_rows,
        "duplicate_count": duplicate_count,
        "duplicate_pct": round(duplicate_count / max(len(df), 1) * 100.0, 2),
        "missing_by_column": missing_by_col,
        "total_missing": total_missing,
        "invalid_value_count": total_invalid,
        "invalid_details": invalid_details,
        "constant_columns": constant_columns,
        "outlier_summary": outlier_summary,
        "descriptive_stats": descriptive_stats,
        "target_recommendation": suggest_target_column(df),
    }


def suggest_target_column(df: pd.DataFrame) -> dict[str, Any]:
    """Recommend a candidate target column and likely problem type strictly as a user-confirmable hint."""
    target_hints = (
        "target",
        "label",
        "class",
        "outcome",
        "approved",
        "churn",
        "default",
        "fraud",
        "diagnosis",
        "y",
        "price",
        "amount",
        "salary",
        "revenue",
        "sales",
        "value",
        "score",
    )
    skip_hints = ("id", "uuid", "index", "timestamp", "datetime", "date", "created_at")

    best_col: str | None = None
    best_score = -1.0
    best_reason = ""
    n_rows = max(len(df), 1)

    for idx, col in enumerate(df.columns):
        name = str(col)
        low = name.lower()
        clean = df[col].dropna()
        if len(clean) < 10 or clean.nunique() < 2:
            continue
        if any(low == s or low.endswith(f"_{s}") for s in skip_hints):
            continue
        if not pd.api.types.is_numeric_dtype(clean) and clean.nunique() / n_rows > 0.7:
            continue

        score = 0.0
        reasons: list[str] = []
        if any(h == low or h in low for h in target_hints):
            score += 5.0
            reasons.append("matches supervised target naming convention")
        if idx == len(df.columns) - 1:
            score += 2.0
            reasons.append("is the trailing column")
        if 2 <= clean.nunique() <= 10:
            score += 1.5
            reasons.append(f"has {int(clean.nunique())} discrete classes")
        elif pd.api.types.is_numeric_dtype(clean):
            score += 1.0
            reasons.append("is continuous numeric")

        if score > best_score:
            best_score = score
            best_col = name
            best_reason = ", ".join(reasons) if reasons else "viable non-constant column"

    if not best_col:
        return {
            "suggested_column": None,
            "suggested_task_type": None,
            "requires_user_confirmation": True,
            "reason": "No clear target column heuristic matched; please select target manually.",
        }

    try:
        task = infer_task_type(df[best_col].dropna())
    except Exception:
        task = "classification"

    return {
        "suggested_column": best_col,
        "suggested_task_type": task,
        "requires_user_confirmation": True,
        "reason": f"Suggested '{best_col}' ({task}) because it {best_reason}. Confirm before training.",
    }


def infer_task_type(target_series: pd.Series) -> str:
    """Infer classification vs regression from the target column distribution."""
    clean = target_series.dropna()
    if len(clean) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Selected target column contains only missing values.",
        )
    if not pd.api.types.is_numeric_dtype(clean) or pd.api.types.is_bool_dtype(clean):
        return "classification"
    unique_count = clean.nunique()
    if unique_count <= 20 and (clean.apply(lambda v: float(v).is_integer()).all()):
        return "classification"
    return "regression"


def validate_and_infer_target(
    df: pd.DataFrame,
    target_column: str,
    requested_task_type: str | None = None,
) -> dict[str, Any]:
    """Validate selected target column and determine classification vs regression."""
    if target_column not in df.columns:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Target column '{target_column}' was not found in dataset.",
        )

    target_series = df[target_column]
    missing_target_count = int(target_series.isna().sum())
    non_null = target_series.dropna()

    if len(non_null) < 10:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Target column must have at least 10 non-null values.",
        )
    if non_null.nunique() < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Target column must contain at least 2 distinct values.",
        )

    inferred = infer_task_type(non_null)
    resolved_task = requested_task_type or inferred
    warnings: list[str] = []

    if resolved_task == "regression" and not pd.api.types.is_numeric_dtype(non_null):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot run regression on non-numeric target '{target_column}'.",
        )
    if resolved_task == "classification" and pd.api.types.is_numeric_dtype(non_null):
        if non_null.nunique() > 30:
            warnings.append(
                f"Target '{target_column}' has {non_null.nunique()} unique numeric values; verify classification is intended."
            )
    if missing_target_count > 0:
        warnings.append(
            f"{missing_target_count} row(s) have missing target values and will be excluded during preprocessing."
        )

    return {
        "target_column": target_column,
        "task_type": resolved_task,
        "inferred_task_type": inferred,
        "unique_target_values": int(non_null.nunique()),
        "missing_target_rows": missing_target_count,
        "warnings": warnings,
    }


def profile_columns(df: pd.DataFrame, target_column: str | None) -> list[dict[str, Any]]:
    """Build column-level dtype, role, missing count, and statistical profiles."""
    inspection = inspect_dataframe(df)
    stats_map = inspection["descriptive_stats"]
    profiles: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        is_numeric = bool(pd.api.types.is_numeric_dtype(series))
        role = (
            "target"
            if target_column and col == target_column
            else ("numeric" if is_numeric else "categorical")
        )
        profiles.append(
            {
                "column_name": str(col),
                "dtype": str(series.dtype),
                "role": role,
                "missing_count": int(series.isna().sum()),
                "unique_count": int(series.nunique(dropna=True)),
                "stats": stats_map.get(str(col), {}),
            }
        )
    return profiles


def build_preprocessor(
    X: pd.DataFrame,
    missing_numeric_strategy: str = "median",
    missing_categorical_strategy: str = "most_frequent",
    scaling_strategy: str = "standard",
    encoding_strategy: str = "onehot",
    outlier_strategy: str = "none",
) -> tuple[ColumnTransformer, list[str], list[str]]:
    """Build a Scikit-learn ColumnTransformer configured from preprocessing options."""
    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_cols:
        num_steps: list[tuple[str, Any]] = []
        if missing_numeric_strategy == "constant_zero":
            num_steps.append(("imputer", SimpleImputer(strategy="constant", fill_value=0.0)))
        elif missing_numeric_strategy in ("median", "mean"):
            num_steps.append(("imputer", SimpleImputer(strategy=missing_numeric_strategy)))
        else:
            num_steps.append(("imputer", SimpleImputer(strategy="median")))

        if outlier_strategy == "clip_iqr":
            num_steps.append(("outlier_clipper", IQRClipper(factor=1.5)))

        if scaling_strategy == "standard":
            num_steps.append(("scaler", StandardScaler()))
        elif scaling_strategy == "minmax":
            num_steps.append(("scaler", MinMaxScaler()))
        elif scaling_strategy == "robust":
            num_steps.append(("scaler", RobustScaler()))

        transformers.append(("num", Pipeline(steps=num_steps), numeric_cols))

    if categorical_cols:
        cat_steps: list[tuple[str, Any]] = []
        if missing_categorical_strategy == "constant_missing":
            cat_steps.append(
                ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__"))
            )
        else:
            cat_steps.append(("imputer", SimpleImputer(strategy="most_frequent")))

        if encoding_strategy == "ordinal":
            cat_steps.append(
                (
                    "encoder",
                    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                )
            )
        else:
            cat_steps.append(
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            )

        transformers.append(("cat", Pipeline(steps=cat_steps), categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor, numeric_cols, categorical_cols


def detect_time_column(df: pd.DataFrame, target_column: str | None = None) -> str | None:
    """Detect a clear chronological/datetime column when dataset appears time-dependent."""
    time_name_hints = ("timestamp", "datetime", "date", "event_time", "created_at", "time")
    for col in df.columns:
        if col == target_column:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return str(col)
        low = str(col).lower()
        if any(hint == low or low.endswith(f"_{hint}") for hint in time_name_hints):
            if not pd.api.types.is_numeric_dtype(df[col]):
                parsed = pd.to_datetime(df[col], errors="coerce")
                if len(parsed) > 0 and float(parsed.notna().mean()) >= 0.80 and parsed.nunique() >= 5:
                    return str(col)
    return None


def split_features_and_target(
    df: pd.DataFrame,
    target_column: str,
    task_type: str,
    test_size: float = 0.2,
    random_state: int = 42,
    time_column: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split a DataFrame into training and validation sets (chronological when time_column applies)."""
    if time_column and time_column in df.columns:
        order_idx = pd.to_datetime(df[time_column], errors="coerce").sort_values(kind="stable").index
        ordered = df.loc[order_idx].reset_index(drop=True)
        split_idx = max(1, min(len(ordered) - 1, int(round(len(ordered) * (1.0 - test_size)))))
        train_df = ordered.iloc[:split_idx]
        val_df = ordered.iloc[split_idx:]
        return (
            train_df.drop(columns=[target_column]),
            val_df.drop(columns=[target_column]),
            train_df[target_column],
            val_df[target_column],
        )

    X = df.drop(columns=[target_column])
    y = df[target_column]

    stratify_arg = None
    if task_type == "classification" and y.nunique() > 1:
        if int(y.value_counts().min()) >= 2:
            stratify_arg = y

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_arg,
    )


def run_preprocessing_pipeline(
    df: pd.DataFrame,
    target_column: str,
    task_type: str,
    config: dict[str, Any],
    output_dir: Path,
    dataset_id: int,
) -> dict[str, Any]:
    """Execute transparent, leakage-free preprocessing and train/val/test splitting."""
    train_ratio = float(config.get("train_ratio", 0.70))
    val_ratio = float(config.get("val_ratio", 0.15))
    test_ratio = float(config.get("test_ratio", 0.15))
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-3:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="train_ratio + val_ratio + test_ratio must sum to 1.0.",
        )

    available_features = [c for c in df.columns if c != target_column]
    selected_features = config.get("selected_features") or available_features
    if target_column in selected_features:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Target column cannot be included in selected_features.",
        )
    invalid_feats = [f for f in selected_features if f not in df.columns]
    if invalid_feats:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown features in selected_features: {invalid_feats}",
        )
    if not selected_features:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one feature column must be selected.",
        )

    rows_before = int(len(df))
    split_strategy = str(config.get("split_strategy", "auto")).lower()
    requested_time_col = config.get("time_column")
    resolved_time_col: str | None = None
    if split_strategy == "time_based":
        resolved_time_col = requested_time_col or detect_time_column(df, target_column=target_column)
        if not resolved_time_col or resolved_time_col not in df.columns:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="time_based split requested, but no valid time_column was provided or detected.",
            )
    elif split_strategy == "auto":
        if requested_time_col and requested_time_col in df.columns:
            resolved_time_col = requested_time_col
        else:
            resolved_time_col = detect_time_column(df, target_column=target_column)

    sort_df = df.copy()
    if resolved_time_col:
        sort_keys = pd.to_datetime(sort_df[resolved_time_col], errors="coerce")
        sort_df = sort_df.assign(_mg_sort_key=sort_keys).sort_values("_mg_sort_key", kind="stable")

    working = sort_df[list(selected_features) + [target_column]].copy()
    actions_taken: list[str] = []
    warnings: list[str] = []
    if resolved_time_col:
        actions_taken.append(
            f"Sorted records chronologically by '{resolved_time_col}' for leakage-free time-based split."
        )

    dropped_features = [c for c in available_features if c not in selected_features]
    if dropped_features:
        actions_taken.append(f"Excluded {len(dropped_features)} feature(s): {dropped_features}")

    # Coerce infinite values to NaN so imputers handle them cleanly
    inf_coerced = 0
    for col in selected_features:
        if pd.api.types.is_numeric_dtype(working[col]):
            inf_mask = np.isinf(working[col].to_numpy(dtype=float, na_value=0.0))
            cnt = int(inf_mask.sum())
            if cnt > 0:
                working[col] = working[col].replace([np.inf, -np.inf], np.nan)
                inf_coerced += cnt
    if inf_coerced > 0:
        actions_taken.append(f"Converted {inf_coerced} infinite value(s) to missing (NaN).")

    # Missing target rows must be removed for supervised learning
    before_target_drop = len(working)
    working = working.dropna(subset=[target_column])
    missing_target_removed = int(before_target_drop - len(working))
    if missing_target_removed > 0:
        actions_taken.append(f"Removed {missing_target_removed} row(s) with missing target.")

    duplicates_removed = 0
    if config.get("remove_duplicates", True):
        before_dup = len(working)
        working = working.drop_duplicates()
        duplicates_removed = int(before_dup - len(working))
        if duplicates_removed > 0:
            actions_taken.append(f"Removed {duplicates_removed} duplicate row(s).")

    missing_feature_rows_removed = 0
    if (
        config.get("missing_numeric_strategy") == "drop_rows"
        or config.get("missing_categorical_strategy") == "drop_rows"
    ):
        before_drop = len(working)
        working = working.dropna(subset=selected_features)
        missing_feature_rows_removed = int(before_drop - len(working))
        if missing_feature_rows_removed > 0:
            actions_taken.append(
                f"Dropped {missing_feature_rows_removed} row(s) containing missing feature values."
            )

    working = working.reset_index(drop=True)
    if len(working) < 15:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Fewer than 15 rows remain after cleaning; adjust missing/duplicate options.",
        )

    X = working[list(selected_features)]
    y = working[target_column]
    random_state = int(config.get("random_state", 42))
    want_stratify = bool(config.get("stratify", True)) and task_type == "classification"

    stratified_used = False
    if resolved_time_col:
        split_mode_used = "time_based"
        n_total = len(working)
        train_end = max(5, min(n_total - 2, int(round(n_total * train_ratio))))
        val_end = max(train_end + 1, min(n_total - 1, int(round(n_total * (train_ratio + val_ratio)))))
        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]
        X_val = X.iloc[train_end:val_end]
        y_val = y.iloc[train_end:val_end]
        X_test = X.iloc[val_end:]
        y_test = y.iloc[val_end:]
    else:
        split_mode_used = "stratified" if want_stratify else "random"
        strat_arg = None
        if want_stratify:
            if y.nunique() >= 2 and int(y.value_counts().min()) >= 3:
                strat_arg = y
                stratified_used = True
            else:
                split_mode_used = "random"
                warnings.append(
                    "Stratification disabled because at least one class has fewer than 3 samples."
                )

        # Stage 1: train vs temp (val + test)
        temp_ratio = val_ratio + test_ratio
        X_train, X_temp, y_train, y_temp = train_test_split(
            X,
            y,
            test_size=temp_ratio,
            random_state=random_state,
            stratify=strat_arg,
        )

        # Stage 2: val vs test
        relative_test = test_ratio / temp_ratio
        strat_temp = None
        if stratified_used and int(y_temp.value_counts().min()) >= 2:
            strat_temp = y_temp
        elif stratified_used:
            warnings.append("Validation/test split fell back to non-stratified due to small class size.")

        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=relative_test,
            random_state=random_state,
            stratify=strat_temp,
        )

    # Fit preprocessor strictly on X_train to prevent data leakage
    preprocessor, numeric_cols, categorical_cols = build_preprocessor(
        X_train,
        missing_numeric_strategy=config.get("missing_numeric_strategy", "median"),
        missing_categorical_strategy=config.get("missing_categorical_strategy", "most_frequent"),
        scaling_strategy=config.get("scaling_strategy", "standard"),
        encoding_strategy=config.get("encoding_strategy", "onehot"),
        outlier_strategy=config.get("outlier_strategy", "none"),
    )
    preprocessor.fit(X_train)

    ds_dir = output_dir / f"dataset_{dataset_id}"
    ds_dir.mkdir(parents=True, exist_ok=True)

    train_df = X_train.copy()
    train_df[target_column] = y_train.values
    val_df = X_val.copy()
    val_df[target_column] = y_val.values
    test_df = X_test.copy()
    test_df[target_column] = y_test.values

    train_path = ds_dir / "train.csv"
    val_path = ds_dir / "val.csv"
    test_path = ds_dir / "test.csv"
    ref_path = ds_dir / "reference.csv"
    prep_path = ds_dir / "preprocessor.joblib"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    train_df.to_csv(ref_path, index=False)
    joblib.dump(
        {
            "preprocessor": preprocessor,
            "selected_features": list(selected_features),
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "target_column": target_column,
            "task_type": task_type,
        },
        prep_path,
    )

    summary = {
        "rows_before": rows_before,
        "rows_after": int(len(working)),
        "duplicates_removed": duplicates_removed,
        "missing_target_rows_removed": missing_target_removed,
        "missing_feature_rows_removed": missing_feature_rows_removed,
        "inf_values_coerced": inf_coerced,
        "selected_features": list(selected_features),
        "dropped_features": dropped_features,
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "scaling_strategy": config.get("scaling_strategy", "standard"),
        "encoding_strategy": config.get("encoding_strategy", "onehot"),
        "outlier_strategy": config.get("outlier_strategy", "none"),
        "stratified": stratified_used,
        "split_strategy_used": split_mode_used,
        "time_column_used": resolved_time_col,
        "leakage_prevention": "Imputers, outlier bounds, scalers, and encoders fitted strictly on training split.",
        "split_sizes": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "actions_taken": actions_taken,
        "warnings": warnings,
    }

    return {
        "train_path": str(train_path),
        "val_path": str(val_path),
        "test_path": str(test_path),
        "reference_path": str(ref_path),
        "preprocessor_path": str(prep_path),
        "summary": summary,
    }
