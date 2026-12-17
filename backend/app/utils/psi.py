import numpy as np
import pandas as pd


EPSILON = 1e-4


def _psi_from_proportions(expected_pct: np.ndarray, actual_pct: np.ndarray) -> float:
    expected = np.clip(expected_pct, EPSILON, None)
    actual = np.clip(actual_pct, EPSILON, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def compute_numeric_psi(
    reference: pd.Series,
    current: pd.Series,
    bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) for a numeric feature using adaptive quantile bins."""
    ref_clean = pd.to_numeric(reference, errors="coerce").dropna()
    cur_clean = pd.to_numeric(current, errors="coerce").dropna()
    if len(ref_clean) < 2 or len(cur_clean) == 0:
        return 0.0

    effective_bins = max(4, min(bins, len(cur_clean) // 8))
    quantiles = np.linspace(0.0, 1.0, effective_bins + 1)
    edges = np.unique(np.quantile(ref_clean, quantiles))
    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_clean, bins=edges)
    cur_counts, _ = np.histogram(cur_clean, bins=edges)

    ref_pct = ref_counts / max(ref_counts.sum(), 1)
    cur_pct = cur_counts / max(cur_counts.sum(), 1)
    return round(_psi_from_proportions(ref_pct, cur_pct), 6)


def compute_categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    """Compute PSI for a categorical feature over aligned category distributions."""
    ref_clean = reference.fillna("__MISSING__").astype(str)
    cur_clean = current.fillna("__MISSING__").astype(str)
    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return 0.0

    categories = sorted(set(ref_clean.unique()).union(set(cur_clean.unique())))
    ref_freq = ref_clean.value_counts(normalize=True)
    cur_freq = cur_clean.value_counts(normalize=True)

    ref_pct = np.array([float(ref_freq.get(cat, 0.0)) for cat in categories])
    cur_pct = np.array([float(cur_freq.get(cat, 0.0)) for cat in categories])
    return round(_psi_from_proportions(ref_pct, cur_pct), 6)


def compute_dataframe_psi(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_columns: list[str],
) -> dict[str, float]:
    """Compute PSI per feature column between reference and production DataFrames."""
    scores: dict[str, float] = {}
    for col in feature_columns:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        if pd.api.types.is_numeric_dtype(reference_df[col]):
            scores[col] = compute_numeric_psi(reference_df[col], current_df[col])
        else:
            scores[col] = compute_categorical_psi(reference_df[col], current_df[col])
    return scores
