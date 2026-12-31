"""Data contract and validation module for layers 2-3 (preprocessing/model) and inference output.

Defines canonical BankChurners column names, excluded columns, horizon naming helpers,
neutral validation issues/reports, and fail-fast schema checks without UI coupling.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

# =============================================================================
# 1. Canonical Column Constants and Output Naming (Layers 2-3 & Output)
# =============================================================================

id_col = "CLIENTNUM"
tenure_col = "Months_on_book"
entry_time_col = "entry_time"
survival_now_col = "s_t"

max_months_on_book_cap = 44
clientnum_pattern = r"^\d{9}$"

excluded_bankchurners_cols: tuple[str, ...] = (
    "Avg_Open_To_Buy",
    "Avg_Utilization_Ratio",
)

core_model_numeric_cols: tuple[str, ...] = (
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1",
    "Total_Relationship_Count",
    "Dependent_count",
    "Contacts_Count_12_mon",
)

integer_only_cols: frozenset[str] = frozenset(
    {
        id_col,
        tenure_col,
        "Customer_Age",
        "Dependent_count",
        "Months_Inactive_12_mon",
        "Contacts_Count_12_mon",
        "Total_Relationship_Count",
        "Total_Trans_Ct",
    }
)

non_negative_cols: frozenset[str] = frozenset(
    {
        tenure_col,
        "Dependent_count",
        "Months_Inactive_12_mon",
        "Contacts_Count_12_mon",
        "Total_Relationship_Count",
        "Total_Revolving_Bal",
        "Total_Trans_Amt",
        "Total_Trans_Ct",
        "Total_Amt_Chng_Q4_Q1",
        "Total_Ct_Chng_Q4_Q1",
    }
)

positive_cols: frozenset[str] = frozenset(
    {
        "Credit_Limit",
    }
)

default_horizons: tuple[int, ...] = (3, 6, 9, 12)


def survival_horizon_col(horizon: int) -> str:
    """Return the survival probability column name at horizon t + h."""
    return f"s_t_plus_{int(horizon)}"


def churn_prob_horizon_col(horizon: int) -> str:
    """Return the conditional churn probability column name for horizon h months."""
    return f"churn_prob_{int(horizon)}m"


def expected_survival_output_cols(
    horizons: Sequence[int] = default_horizons,
    *,
    include_entry_time: bool = False,
    include_survival_now: bool = True,
    include_churn_prob: bool = True,
) -> list[str]:
    """Build the ordered list of expected inference output columns."""
    cols: list[str] = []
    if include_entry_time:
        cols.append(entry_time_col)
    if include_survival_now:
        cols.append(survival_now_col)
    for h in horizons:
        cols.append(survival_horizon_col(h))
        if include_churn_prob:
            cols.append(churn_prob_horizon_col(h))
    return cols


# =============================================================================
# 2. Neutral Validation Issue and Report Structures
# =============================================================================

@dataclass(frozen=True)
class validation_issue:
    field: str
    code: str
    severity: str = "error"  # "error" | "warning"
    detail: str = ""


@dataclass
class validation_report:
    errors: list[validation_issue] = field(default_factory=list)
    warnings: list[validation_issue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0

    @property
    def errors_by_field(self) -> dict[str, list[validation_issue]]:
        grouped: dict[str, list[validation_issue]] = {}
        for issue in self.errors:
            grouped.setdefault(issue.field, []).append(issue)
        return grouped

    @property
    def warnings_by_field(self) -> dict[str, list[validation_issue]]:
        grouped: dict[str, list[validation_issue]] = {}
        for issue in self.warnings:
            grouped.setdefault(issue.field, []).append(issue)
        return grouped

    def add_error(self, field_name: str, code: str, detail: str = "") -> None:
        self.errors.append(
            validation_issue(field=field_name, code=code, severity="error", detail=detail)
        )

    def add_warning(self, field_name: str, code: str, detail: str = "") -> None:
        self.warnings.append(
            validation_issue(field=field_name, code=code, severity="warning", detail=detail)
        )

    def merge(self, other: validation_report) -> None:
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)

    def summary_codes(self) -> list[str]:
        return [
            f"{issue.field}:{issue.code}" if not issue.detail else f"{issue.field}:{issue.code} ({issue.detail})"
            for issue in self.errors
        ]


def raise_if_invalid(report: validation_report, *, context: str = "schema_validation") -> None:
    """Raise ValueError when the validation report contains blocking errors."""
    if not report.is_valid:
        details = "; ".join(report.summary_codes())
        raise ValueError(f"{context} failed: {details}")


# =============================================================================
# 3. Core Data, Numeric, and Credit Domain Validators (Layers 2-3)
# =============================================================================

def _is_integer_series(series: pd.Series) -> bool:
    """Check whether a pandas Series contains only integer values (excluding booleans)."""
    if pd.api.types.is_bool_dtype(series):
        return False
    if pd.api.types.is_integer_dtype(series):
        return True
    non_null = series.dropna()
    if non_null.empty:
        return True
    numeric = pd.to_numeric(non_null, errors="coerce")
    if numeric.isna().any():
        return False
    arr = numeric.to_numpy(dtype=float)
    return bool(np.all(np.isfinite(arr)) and np.all(np.equal(np.floor(arr), arr)))


def validate_dataframe_not_empty(df: pd.DataFrame, *, name: str = "df") -> validation_report:
    """Validate that input is a non-empty pandas DataFrame."""
    report = validation_report()
    if not isinstance(df, pd.DataFrame):
        report.add_error(name, "invalid_type", "expected pandas.DataFrame")
        return report
    if df.empty:
        report.add_error(name, "empty_dataframe", "row_count=0")
    return report


def validate_required_columns(
    df: pd.DataFrame,
    required_cols: Iterable[str],
    *,
    allow_extra: bool = True,
    forbid_excluded_cols: bool = True,
) -> validation_report:
    """Validate required, extra, and forbidden excluded columns."""
    report = validation_report()
    req_list = list(required_cols)
    df_cols = set(df.columns)

    for col in req_list:
        if col not in df_cols:
            report.add_error(col, "missing_column")

    if not allow_extra:
        allowed = set(req_list)
        for col in sorted(c for c in df.columns if c not in allowed):
            report.add_error(col, "extra_column")

    if forbid_excluded_cols:
        for col in excluded_bankchurners_cols:
            if col in df_cols:
                report.add_error(col, "forbidden_excluded_column")

    return report


def validate_id_column(
    df: pd.DataFrame,
    *,
    col_name: str = id_col,
    required: bool = True,
    allow_duplicates: bool = False,
    allow_nulls: bool = False,
    enforce_9_digits: bool = True,
) -> validation_report:
    """Validate identifier presence, nullability, uniqueness, and 9-digit format."""
    report = validation_report()
    if col_name not in df.columns:
        if required:
            report.add_error(col_name, "missing_id")
        return report

    series = df[col_name]
    null_mask = series.isna()
    if not allow_nulls and bool(null_mask.any()):
        report.add_error(col_name, "null_id")

    non_null = series[~null_mask]
    if enforce_9_digits and not non_null.empty:
        str_vals = non_null.astype(str).str.strip()
        if bool((~str_vals.str.match(clientnum_pattern)).any()):
            report.add_error(col_name, "invalid_clientnum_format")

    if not allow_duplicates and not non_null.empty:
        if bool(non_null.duplicated(keep=False).any()):
            report.add_error(col_name, "duplicate_id")

    return report


def validate_numeric_columns(
    df: pd.DataFrame,
    cols: Iterable[str],
    *,
    allow_nulls: bool = False,
    allow_inf: bool = False,
    int_cols: Iterable[str] = integer_only_cols,
    pos_cols: Iterable[str] = positive_cols,
    non_neg_cols: Iterable[str] = non_negative_cols,
    bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
) -> validation_report:
    """Validate numeric coercibility, finiteness, integer constraints, and bounds."""
    report = validation_report()
    int_set = set(int_cols)
    pos_set = set(pos_cols)
    non_neg_set = set(non_neg_cols)
    bound_map = dict(bounds) if bounds is not None else {}

    for col in cols:
        if col not in df.columns:
            continue

        raw_series = df[col]
        numeric = pd.to_numeric(raw_series, errors="coerce")

        coerced_fail = raw_series.notna() & numeric.isna()
        if bool(coerced_fail.any()):
            report.add_error(col, "non_numeric")
            continue

        if not allow_nulls and bool(numeric.isna().any()):
            report.add_error(col, "null_value")

        arr = numeric.to_numpy(dtype=float)
        finite_mask = np.isfinite(arr)
        if not allow_inf and not bool(np.all(finite_mask)):
            report.add_error(col, "non_finite")

        valid_vals = arr[finite_mask]
        if valid_vals.size == 0:
            continue

        if col in int_set and not _is_integer_series(raw_series):
            report.add_error(col, "integer_required")

        if col in pos_set and bool(np.any(valid_vals <= 0.0)):
            report.add_error(col, "must_be_positive")

        if col in non_neg_set and bool(np.any(valid_vals < 0.0)):
            report.add_error(col, "must_be_non_negative")

        if col in bound_map:
            low, high = bound_map[col]
            if low is not None and bool(np.any(valid_vals < low)):
                report.add_error(col, "below_min", f"min={low}")
            if high is not None and bool(np.any(valid_vals > high)):
                report.add_error(col, "above_max", f"max={high}")

    return report


def validate_credit_domain_rules(
    df: pd.DataFrame,
    *,
    max_tenure_cap: int = max_months_on_book_cap,
    max_tenure_train: int | None = None,
    horizons: Sequence[int] = default_horizons,
) -> validation_report:
    """Validate credit-specific cross-field rules and tenure caps."""
    report = validation_report()

    if tenure_col in df.columns:
        tenure = pd.to_numeric(df[tenure_col], errors="coerce").dropna()
        if not tenure.empty:
            if bool((tenure > max_tenure_cap).any()):
                report.add_error(tenure_col, "tenure_exceeds_cap", f"cap={max_tenure_cap}")
            if max_tenure_train is not None:
                max_h = max(horizons) if horizons else 0
                if bool((tenure + max_h > max_tenure_train).any()):
                    report.add_warning(
                        tenure_col,
                        "tenure_exceeds_train_horizon",
                        f"max_tenure_train={max_tenure_train}",
                    )

    if "Total_Revolving_Bal" in df.columns and "Credit_Limit" in df.columns:
        rev = pd.to_numeric(df["Total_Revolving_Bal"], errors="coerce")
        lim = pd.to_numeric(df["Credit_Limit"], errors="coerce")
        both_valid = rev.notna() & lim.notna()
        if bool((rev[both_valid] > lim[both_valid]).any()):
            report.add_error("Total_Revolving_Bal", "revolving_exceeds_credit_limit")

    if "Total_Trans_Ct" in df.columns and "Total_Trans_Amt" in df.columns:
        ct = pd.to_numeric(df["Total_Trans_Ct"], errors="coerce")
        amt = pd.to_numeric(df["Total_Trans_Amt"], errors="coerce")
        both_valid = ct.notna() & amt.notna()
        if bool((both_valid & (ct == 0) & (amt > 0)).any()):
            report.add_error("Total_Trans_Amt", "amount_without_count")
        if bool((both_valid & (ct > 0) & (amt == 0)).any()):
            report.add_error("Total_Trans_Ct", "count_without_amount")

    return report


def validate_preprocessing_input(
    df: pd.DataFrame,
    expected_features: Sequence[str],
    *,
    allow_extra: bool = True,
    require_id: bool = False,
    require_tenure: bool = False,
    max_tenure_cap: int = max_months_on_book_cap,
    max_tenure_train: int | None = None,
    horizons: Sequence[int] = default_horizons,
    strict: bool = True,
) -> validation_report:
    """Validate layer 2-3 input DataFrame prior to preprocessing and model inference."""
    report = validate_dataframe_not_empty(df)
    if not report.is_valid:
        if strict:
            raise_if_invalid(report, context="preprocessing_input_validation")
        return report

    required_cols = list(expected_features)
    if require_id and id_col not in required_cols:
        required_cols.append(id_col)
    if require_tenure and tenure_col not in required_cols:
        required_cols.append(tenure_col)

    report.merge(
        validate_required_columns(
            df,
            required_cols,
            allow_extra=allow_extra,
            forbid_excluded_cols=True,
        )
    )
    if require_id or id_col in df.columns:
        report.merge(validate_id_column(df, required=require_id))

    numeric_targets = [c for c in required_cols if c != id_col and c in df.columns]
    bounds: dict[str, tuple[float | None, float | None]] = {}
    if tenure_col in df.columns:
        bounds[tenure_col] = (0.0, float(max_tenure_cap))

    report.merge(validate_numeric_columns(df, numeric_targets, bounds=bounds))
    report.merge(
        validate_credit_domain_rules(
            df,
            max_tenure_cap=max_tenure_cap,
            max_tenure_train=max_tenure_train,
            horizons=horizons,
        )
    )

    if strict:
        raise_if_invalid(report, context="preprocessing_input_validation")
    return report


# =============================================================================
# 4. Horizon and Inference Output Validators
# =============================================================================

def validate_horizons(horizons: Sequence[int], *, strict: bool = True) -> validation_report:
    """Validate that horizons is a non-empty sequence of unique positive integers."""
    report = validation_report()
    if not isinstance(horizons, Sequence) or isinstance(horizons, (str, bytes)) or len(horizons) == 0:
        report.add_error("horizons", "empty_horizons")
        if strict:
            raise_if_invalid(report, context="horizons_validation")
        return report

    seen: set[int] = set()
    for h in horizons:
        if isinstance(h, bool) or not isinstance(h, (int, np.integer)) or int(h) <= 0:
            report.add_error("horizons", "invalid_horizon", f"value={h}")
            continue
        h_int = int(h)
        if h_int in seen:
            report.add_error("horizons", "duplicate_horizon", f"value={h_int}")
        seen.add(h_int)

    if strict:
        raise_if_invalid(report, context="horizons_validation")
    return report


def validate_survival_output(
    df_out: pd.DataFrame,
    horizons: Sequence[int] = default_horizons,
    *,
    expected_rows: int | None = None,
    expected_index: pd.Index | None = None,
    include_entry_time: bool = False,
    require_churn_prob: bool = True,
    check_bounds: bool = True,
    strict: bool = True,
) -> validation_report:
    """Validate survival inference output contract before downstream financial calculation."""
    report = validation_report()
    report.merge(validate_dataframe_not_empty(df_out, name="df_out"))
    report.merge(validate_horizons(horizons, strict=False))
    if not report.is_valid:
        if strict:
            raise_if_invalid(report, context="survival_output_validation")
        return report

    if expected_rows is not None and len(df_out) != expected_rows:
        report.add_error("df_out", "row_count_mismatch", f"got={len(df_out)},expected={expected_rows}")

    if expected_index is not None and not df_out.index.equals(expected_index):
        report.add_error("df_out", "index_mismatch")

    req_cols = expected_survival_output_cols(
        horizons,
        include_entry_time=include_entry_time,
        include_survival_now=True,
        include_churn_prob=require_churn_prob,
    )
    report.merge(
        validate_required_columns(
            df_out,
            req_cols,
            allow_extra=True,
            forbid_excluded_cols=False,
        )
    )

    prob_cols = {churn_prob_horizon_col(h) for h in horizons} if require_churn_prob else set()
    surv_cols = {survival_now_col} | {survival_horizon_col(h) for h in horizons}

    for col in req_cols:
        if col not in df_out.columns:
            continue
        series = pd.to_numeric(df_out[col], errors="coerce")
        if bool(series.isna().any()):
            report.add_error(col, "null_output")
            continue
        arr = series.to_numpy(dtype=float)
        if not bool(np.all(np.isfinite(arr))):
            report.add_error(col, "non_finite_output")
            continue
        if check_bounds and (col in surv_cols or col in prob_cols):
            if bool(np.any(arr < 0.0)) or bool(np.any(arr > 1.0)):
                report.add_error(col, "out_of_bounds", "expected=[0,1]")

    if strict:
        raise_if_invalid(report, context="survival_output_validation")
    return report