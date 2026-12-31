"""Unit tests for artifact loading guards, schema contracts, and survival inference."""

from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest

import Src.io_artifacts as io_artifacts
import Src.schemas as schemas
from Src.survival_inference import (
    predict_survival_inference,
    predict_survival_probabilities,
    resolve_entry_times,
)


class _DummyStepFn:
    """Minimal step survival function matching scikit-survival interface."""

    def __init__(self, x: list[float], y: list[float]) -> None:
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)


class _DummySurvivalModel:
    """Mock survival model returning deterministic step functions."""

    def __init__(self, curves: list[_DummyStepFn], features: list[str] | None = None) -> None:
        self._curves = curves
        self.unique_times_ = np.asarray([0.0, 3.0, 6.0, 9.0, 12.0, 24.0, 36.0, 56.0])
        if features is not None:
            self.feature_names_in_ = np.asarray(features, dtype=object)

    def predict_survival_function(self, X: pd.DataFrame | np.ndarray) -> list[_DummyStepFn]:
        n_rows = len(X)
        return [self._curves[i % len(self._curves)] for i in range(n_rows)]


class _DummyPreprocessor:
    """Minimal preprocessor exposing transform()."""

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return X.to_numpy(dtype=float)


def _valid_base_df(n: int = 2) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "CLIENTNUM": [708882083 + i for i in range(n)],
            "Months_on_book": [12, 24][:n] if n <= 2 else [12] * n,
            "Credit_Limit": [10000.0] * n,
            "Total_Revolving_Bal": [2000.0] * n,
            "Total_Amt_Chng_Q4_Q1": [0.8] * n,
            "Total_Trans_Amt": [4500.0] * n,
            "Total_Trans_Ct": [60] * n,
            "Total_Ct_Chng_Q4_Q1": [0.9] * n,
            "Total_Relationship_Count": [4] * n,
            "Dependent_count": [2] * n,
            "Contacts_Count_12_mon": [3] * n,
        }
    )


def test_metadata_and_consistency_guards(tmp_path: Path) -> None:
    io_artifacts.clear_artifact_caches()
    features = list(schemas.core_model_numeric_cols)
    meta_payload = {
        "training_run_id": "20261230_143545",
        "entry_time": 12,
        "max_tenure_train": 56,
        "horizons": [3, 6, 9, 12],
        "expected_features": features,
        "library_versions": {"scikit-learn": "1.7.2"},
    }
    meta_path = tmp_path / "survival_metadata.json"
    meta_path.write_text(json.dumps(meta_payload), encoding="utf-8")

    loaded = io_artifacts.load_survival_metadata(meta_path)
    assert loaded["training_run_id"] == "20261230_143545"

    bundle = {
        "preprocessor": _DummyPreprocessor(),
        "input_features": features,
        "sklearn_version": "1.6.0",
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        io_artifacts.validate_artifacts_consistency(bundle, loaded)
    assert any(w.category is RuntimeWarning for w in caught)

    bad_bundle = {
        "preprocessor": _DummyPreprocessor(),
        "input_features": features[:-1],
        "sklearn_version": "1.7.2",
    }
    with pytest.raises(ValueError, match="Feature mismatch"):
        io_artifacts.validate_artifacts_consistency(bundle=bad_bundle, metadata=loaded)


def test_schemas_rejects_excluded_and_invalid_credit_rules() -> None:
    df = _valid_base_df(1)
    df["Avg_Open_To_Buy"] = [8000.0]
    report = schemas.validate_preprocessing_input(
        df,
        expected_features=schemas.core_model_numeric_cols,
        require_id=True,
        strict=False,
    )
    assert not report.is_valid
    assert "Avg_Open_To_Buy" in report.errors_by_field

    bad_id = _valid_base_df(1)
    bad_id["CLIENTNUM"] = [12345]
    id_report = schemas.validate_id_column(bad_id)
    assert not id_report.is_valid
    assert id_report.errors_by_field["CLIENTNUM"][0].code == "invalid_clientnum_format"

    bad_tenure = _valid_base_df(1)
    bad_tenure["Months_on_book"] = [45]
    credit_report = schemas.validate_credit_domain_rules(bad_tenure, max_tenure_train=56)
    assert not credit_report.is_valid
    assert credit_report.errors_by_field["Months_on_book"][0].code == "tenure_exceeds_cap"

    bad_bal = _valid_base_df(1)
    bad_bal["Total_Revolving_Bal"] = [15000.0]
    bal_report = schemas.validate_credit_domain_rules(bad_bal)
    assert not bal_report.is_valid
    assert bal_report.errors_by_field["Total_Revolving_Bal"][0].code == "revolving_exceeds_credit_limit"


def test_schemas_output_bounds_and_horizons() -> None:
    with pytest.raises(ValueError):
        schemas.validate_horizons([3, 3, 6], strict=True)

    df_out = pd.DataFrame(
        {
            "s_t": [0.9, 0.8],
            "s_t_plus_3": [1.2, 0.7],
        }
    )
    report = schemas.validate_survival_output(
        df_out,
        horizons=[3],
        expected_rows=2,
        require_churn_prob=False,
        check_bounds=True,
        strict=False,
    )
    assert not report.is_valid
    assert report.errors_by_field["s_t_plus_3"][0].code == "out_of_bounds"


def test_survival_inference_survival_curves_only() -> None:
    df = _valid_base_df(2)
    curve = _DummyStepFn(
        x=[0.0, 12.0, 15.0, 18.0, 24.0, 27.0, 30.0, 56.0],
        y=[1.0, 0.8, 0.6, 0.4, 0.5, 0.25, 0.1, 0.05],
    )
    model = _DummySurvivalModel([curve, curve], features=list(schemas.core_model_numeric_cols))

    entry_times = resolve_entry_times(df, metadata={"entry_time": 12})
    surv_df = predict_survival_probabilities(
        model,
        df[list(schemas.core_model_numeric_cols)],
        entry_times,
        horizons=[3],
    )
    assert list(surv_df.columns) == ["s_t", "s_t_plus_3"]
    assert np.allclose(surv_df["s_t"].to_numpy(), [0.8, 0.5])
    assert np.allclose(surv_df["s_t_plus_3"].to_numpy(), [0.6, 0.25])

    full_out = predict_survival_inference(
        df,
        model,
        X_model=df[list(schemas.core_model_numeric_cols)],
        metadata={"entry_time": 12, "max_tenure_train": 56},
        horizons=[3],
        include_entry_time=True,
        validate_output=True,
    )
    assert list(full_out.columns) == ["CLIENTNUM", "entry_time", "s_t", "s_t_plus_3"]
    assert "churn_prob_3m" not in full_out.columns
    assert np.allclose(full_out["s_t"].to_numpy(), [0.8, 0.5])
    assert np.allclose(full_out["s_t_plus_3"].to_numpy(), [0.6, 0.25])
    assert full_out["CLIENTNUM"].tolist() == [708882083, 708882084]


def test_user_bankchurners_input_to_survival_prediction_flow() -> None:
    """Simulate full BankChurners user payload with strict feature-alignment and output contract checks."""
    user_payload = pd.DataFrame(
        {
            "CLIENTNUM": [708882083, 708882084],
            "Customer_Age": [42, 35],
            "Gender": ["M", "F"],
            "Dependent_count": [2, 1],
            "Education_Level": ["Graduate", "High School"],
            "Marital_Status": ["Married", "Single"],
            "Income_Category": ["$60K - $80K", "$40K - $60K"],
            "Card_Category": ["Blue", "Silver"],
            "Months_on_book": [12, 24],
            "Total_Relationship_Count": [4, 3],
            "Months_Inactive_12_mon": [1, 2],
            "Contacts_Count_12_mon": [2, 1],
            "Credit_Limit": [10000.0, 8000.0],
            "Total_Revolving_Bal": [2000.0, 1600.0],
            "Total_Amt_Chng_Q4_Q1": [0.85, 0.92],
            "Total_Trans_Amt": [4500.0, 3200.0],
            "Total_Trans_Ct": [60, 45],
            "Total_Ct_Chng_Q4_Q1": [0.90, 0.88],
        }
    )

    expected_features = list(schemas.core_model_numeric_cols)
    horizons = [3, 6]
    metadata = {
        "training_run_id": "20261230_143545",
        "entry_time": 12,
        "max_tenure_train": 56,
        "horizons": horizons,
        "expected_features": expected_features,
        "library_versions": {"scikit-learn": "1.7.2"},
    }

    preprocessor = _DummyPreprocessor()
    curve = _DummyStepFn(
        x=[0.0, 12.0, 15.0, 18.0, 24.0, 27.0, 30.0, 56.0],
        y=[1.0, 0.8, 0.6, 0.4, 0.5, 0.25, 0.1, 0.05],
    )
    model = _DummySurvivalModel([curve, curve], features=expected_features)
    bundle = {
        "preprocessor": preprocessor,
        "input_features": expected_features,
        "sklearn_version": "1.7.2",
    }

    # 1. Cross-check artifact consistency and exact feature alignment (metadata <-> bundle <-> model).
    io_artifacts.validate_artifacts_consistency(bundle, metadata, model=model)
    assert list(model.feature_names_in_) == metadata["expected_features"] == bundle["input_features"]

    # 2. Verify input contract and credit domain rules on full BankChurners payload.
    input_report = schemas.validate_preprocessing_input(
        user_payload,
        expected_features=expected_features,
        allow_extra=True,
        require_id=True,
        require_tenure=True,
        max_tenure_train=metadata["max_tenure_train"],
        horizons=horizons,
        strict=False,
    )
    assert input_report.is_valid
    assert not any(col in schemas.excluded_bankchurners_cols for col in user_payload.columns)

    # 3. Transform model features with exact column order and run survival inference.
    X_raw_model = user_payload[expected_features]
    assert list(X_raw_model.columns) == expected_features
    X_model = preprocessor.transform(X_raw_model)

    pred_df = predict_survival_inference(
        user_payload,
        model,
        X_model=X_model,
        metadata=metadata,
        horizons=horizons,
        include_entry_time=True,
        include_clientnum=True,
        validate_output=True,
    )

    # 4. Explicitly validate the output contract (columns, index, row count, finiteness, [0, 1] bounds).
    output_report = schemas.validate_survival_output(
        pred_df,
        horizons=horizons,
        expected_rows=len(user_payload),
        expected_index=user_payload.index,
        include_entry_time=True,
        require_churn_prob=False,
        check_bounds=True,
        strict=False,
    )
    assert output_report.is_valid
    assert list(pred_df.columns) == [
        "CLIENTNUM",
        "entry_time",
        "s_t",
        "s_t_plus_3",
        "s_t_plus_6",
    ]
    assert pred_df["CLIENTNUM"].tolist() == [708882083, 708882084]
    assert np.allclose(pred_df["s_t"].to_numpy(), [0.8, 0.5])
    assert np.allclose(pred_df["s_t_plus_3"].to_numpy(), [0.6, 0.25])
    assert np.allclose(pred_df["s_t_plus_6"].to_numpy(), [0.4, 0.1])

    # 5. Negative guard: mismatched feature order/list must fail before inference.
    wrong_order_bundle = {
        "preprocessor": preprocessor,
        "input_features": list(reversed(expected_features)),
        "sklearn_version": "1.7.2",
    }
    with pytest.raises(ValueError, match="Feature mismatch"):
        io_artifacts.validate_artifacts_consistency(wrong_order_bundle, metadata, model=model)

    # 6. Negative guard: credit rule violation must block input before inference.
    invalid_payload = user_payload.copy()
    invalid_payload.loc[0, "Total_Revolving_Bal"] = 12000.0
    invalid_input_report = schemas.validate_preprocessing_input(
        invalid_payload,
        expected_features=expected_features,
        allow_extra=True,
        require_id=True,
        require_tenure=True,
        max_tenure_train=metadata["max_tenure_train"],
        horizons=horizons,
        strict=False,
    )
    assert not invalid_input_report.is_valid
    with pytest.raises(ValueError, match="revolving_exceeds_credit_limit"):
        schemas.raise_if_invalid(invalid_input_report, context="user_payload_check")

    # 7. Negative guard: corrupted output contract (NaN / out-of-bounds / row mismatch) must be caught.
    corrupted_out = pred_df.copy()
    corrupted_out.loc[0, "s_t_plus_3"] = 1.5
    corrupted_out.loc[1, "s_t_plus_6"] = np.nan
    corrupted_report = schemas.validate_survival_output(
        corrupted_out.iloc[:1],
        horizons=horizons,
        expected_rows=len(user_payload),
        expected_index=user_payload.index,
        include_entry_time=True,
        require_churn_prob=False,
        check_bounds=True,
        strict=False,
    )
    assert not corrupted_report.is_valid
    assert corrupted_report.errors_by_field["df_out"][0].code == "row_count_mismatch"
    assert corrupted_report.errors_by_field["s_t_plus_3"][0].code == "out_of_bounds"