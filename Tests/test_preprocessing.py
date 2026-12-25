'''
File này là gì: Bộ kiểm thử tối giản cho pipeline tiền xử lý Survival đã huấn luyện sẵn.
Công dụng: Nạp bundle từ Src.io_artifacts và kiểm tra 9 biến từ Credit_Limit đến Contacts_Count_12_mon.
Vì sao cần nó: Xác nhận artifact chạy đúng, giữ CLIENTNUM, không yêu cầu event/duration/entry_time.
Nội dung bên trong: Các test pytest kiểm tra output, thiếu CLIENTNUM, thiếu cột, NaN, inf và trùng ID.
'''

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from Src.io_artifacts import load_preprocessing_bundle

FEATURE_COLS = [
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1",
    "Total_Relationship_Count",
    "Dependent_count",
    "Contacts_Count_12_mon",
]


def _sample_df(n: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "CLIENTNUM": np.arange(1, n + 1),
            "Credit_Limit": rng.uniform(1500, 30000, n),
            "Total_Revolving_Bal": rng.uniform(0, 2500, n),
            "Total_Amt_Chng_Q4_Q1": rng.uniform(0.3, 1.4, n),
            "Total_Trans_Amt": rng.uniform(500, 12000, n),
            "Total_Trans_Ct": rng.integers(15, 120, n).astype(float),
            "Total_Ct_Chng_Q4_Q1": rng.uniform(0.3, 1.4, n),
            "Total_Relationship_Count": rng.integers(1, 6, n).astype(float),
            "Dependent_count": rng.integers(0, 5, n).astype(float),
            "Contacts_Count_12_mon": rng.integers(0, 5, n).astype(float),
        }
    )


@pytest.fixture(scope="module")
def bundle():
    return load_preprocessing_bundle()


def _transform(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    if "CLIENTNUM" not in df.columns:
        raise ValueError("Missing CLIENTNUM")
    cols = bundle["input_features"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing features: {missing}")
    if np.isinf(df[cols].to_numpy(dtype=float)).any():
        raise ValueError("Infinite value")
    return bundle["preprocessor"].transform(df[cols])


def test_bundle_and_happy_path(bundle):
    assert bundle["input_features"] == FEATURE_COLS
    df = _sample_df(5)
    out = _transform(df, bundle)
    assert out.shape == (5, len(FEATURE_COLS))
    assert np.isfinite(out.to_numpy()).all()


def test_missing_clientnum(bundle):
    df = _sample_df(3).drop(columns=["CLIENTNUM"])
    with pytest.raises(ValueError, match="CLIENTNUM"):
        _transform(df, bundle)


def test_missing_feature(bundle):
    df = _sample_df(3).drop(columns=["Total_Trans_Amt"])
    with pytest.raises(ValueError, match="Total_Trans_Amt"):
        _transform(df, bundle)


def test_nan_and_inf(bundle):
    df_nan = _sample_df(2)
    df_nan.loc[0, "Credit_Limit"] = np.nan
    assert _transform(df_nan, bundle).isna().any().any()

    df_inf = _sample_df(2)
    df_inf.loc[1, "Total_Revolving_Bal"] = np.inf
    with pytest.raises(ValueError, match="Infinite"):
        _transform(df_inf, bundle)


def test_duplicate_clientnum_and_extra_cols(bundle):
    df = _sample_df(2)
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    dup["extra_col"] = 999
    out = _transform(dup, bundle)
    assert out.shape == (3, len(FEATURE_COLS))
    pd.testing.assert_series_equal(out.iloc[0], out.iloc[2], check_names=False)