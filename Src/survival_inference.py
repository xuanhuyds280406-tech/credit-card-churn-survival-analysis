"""Survival inference module for predicting baseline and horizon survival probabilities.

Produces only survival curve evaluations (s_t and s_t_plus_{h}) so downstream
financial modules can compute conditional churn probabilities.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

try:
    from Src.schemas import (
        default_horizons,
        entry_time_col,
        id_col,
        survival_horizon_col,
        survival_now_col,
        tenure_col,
        validate_horizons,
        validate_survival_output,
    )
except ImportError:
    from schemas import (
        default_horizons,
        entry_time_col,
        id_col,
        survival_horizon_col,
        survival_now_col,
        tenure_col,
        validate_horizons,
        validate_survival_output,
    )


def resolve_entry_times(
    df: pd.DataFrame,
    metadata: Mapping[str, Any] | None = None,
    *,
    fallback_entry_time: float | None = None,
) -> np.ndarray:
    """Resolve current observation time t_i from Months_on_book or metadata fallback."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Input DataFrame must be non-empty to resolve entry times.")

    if fallback_entry_time is not None:
        default_t = float(fallback_entry_time)
    elif metadata is not None and metadata.get("entry_time") is not None:
        default_t = float(metadata["entry_time"])
    else:
        default_t = 0.0

    if tenure_col in df.columns:
        tenure_series = pd.to_numeric(df[tenure_col], errors="coerce")
        if tenure_series.isna().any():
            raise ValueError(f"Column '{tenure_col}' contains non-numeric or missing values.")
        entry_times = tenure_series.to_numpy(dtype=float)
    else:
        entry_times = np.full(len(df), default_t, dtype=float)

    if not np.all(np.isfinite(entry_times)):
        raise ValueError("Resolved entry times must be finite.")

    return entry_times


def _eval_step_survival_fn(fn: Any, query_times: np.ndarray) -> np.ndarray:
    """Evaluate a survival function object at arbitrary query times."""
    if callable(fn):
        vals = np.asarray(fn(query_times), dtype=float)
        return np.clip(vals, 0.0, 1.0)

    x_grid = np.asarray(getattr(fn, "x", []), dtype=float)
    y_grid = np.asarray(getattr(fn, "y", []), dtype=float)
    if x_grid.size == 0 or y_grid.size == 0:
        raise TypeError("Survival function object must be callable or expose non-empty x/y arrays.")

    # Step-function lookup: clamp queries before the first knot to 1.0 and clamp at the tail.
    idx = np.searchsorted(x_grid, query_times, side="right") - 1
    out = np.empty_like(query_times, dtype=float)
    below = idx < 0
    out[below] = 1.0
    valid = ~below
    out[valid] = y_grid[np.minimum(idx[valid], y_grid.size - 1)]
    return np.clip(out, 0.0, 1.0)


def predict_survival_probabilities(
    model: Any,
    X: pd.DataFrame | np.ndarray,
    entry_times: np.ndarray | pd.Series | Sequence[float],
    horizons: Sequence[int] = default_horizons,
) -> pd.DataFrame:
    """Predict S(t_i) and S(t_i + h) for each horizon using a fitted survival model."""
    validate_horizons(horizons, strict=True)

    if not hasattr(model, "predict_survival_function"):
        raise TypeError("Survival model must implement predict_survival_function().")

    t_arr = np.asarray(entry_times, dtype=float)
    if t_arr.ndim != 1:
        raise ValueError("entry_times must be a 1-dimensional array.")

    index = X.index if isinstance(X, pd.DataFrame) else pd.RangeIndex(start=0, stop=len(t_arr))
    if len(index) != len(t_arr):
        raise ValueError("Length of X and entry_times must match.")

    surv_fns = model.predict_survival_function(X)
    if len(surv_fns) != len(t_arr):
        raise ValueError("Number of predicted survival functions does not match input rows.")

    n_rows = len(t_arr)
    s_now = np.empty(n_rows, dtype=float)
    future_arrays: dict[int, np.ndarray] = {int(h): np.empty(n_rows, dtype=float) for h in horizons}

    for i, fn in enumerate(surv_fns):
        t_i = t_arr[i]
        s_now[i] = _eval_step_survival_fn(fn, np.asarray([t_i], dtype=float))[0]
        for h in horizons:
            h_int = int(h)
            future_arrays[h_int][i] = _eval_step_survival_fn(fn, np.asarray([t_i + h_int], dtype=float))[0]

    out = pd.DataFrame({survival_now_col: s_now}, index=index)
    for h in horizons:
        h_int = int(h)
        out[survival_horizon_col(h_int)] = future_arrays[h_int]

    return out


def predict_survival_inference(
    df: pd.DataFrame,
    model: Any,
    *,
    X_model: pd.DataFrame | np.ndarray | None = None,
    metadata: Mapping[str, Any] | None = None,
    horizons: Sequence[int] = default_horizons,
    fallback_entry_time: float | None = None,
    include_entry_time: bool = False,
    include_clientnum: bool = True,
    validate_output: bool = True,
) -> pd.DataFrame:
    """Assemble survival probability outputs (s_t and s_t_plus_{h}) without churn math."""
    validate_horizons(horizons, strict=True)
    entry_times = resolve_entry_times(df, metadata=metadata, fallback_entry_time=fallback_entry_time)

    features = df if X_model is None else X_model
    surv_df = predict_survival_probabilities(model, features, entry_times, horizons=horizons)

    result = pd.DataFrame(index=df.index)
    if include_clientnum and id_col in df.columns:
        result[id_col] = df[id_col].to_numpy()
    if include_entry_time:
        result[entry_time_col] = entry_times

    result[survival_now_col] = surv_df[survival_now_col].to_numpy(dtype=float)
    for h in horizons:
        h_int = int(h)
        s_h_col = survival_horizon_col(h_int)
        result[s_h_col] = surv_df[s_h_col].to_numpy(dtype=float)

    if validate_output:
        validate_survival_output(
            result,
            horizons=horizons,
            expected_rows=len(df),
            expected_index=df.index,
            include_entry_time=include_entry_time,
            require_churn_prob=False,
            check_bounds=True,
            strict=True,
        )

    return result