import numpy as np
import pandas as pd
import pytest

import preprocessing_inference as pi


class DummyPreprocessor:
    def __init__(self, cols):
        self.feature_names_in_ = np.array(cols, dtype=object)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.feature_names_in_].to_numpy(dtype=float) * 10.0


def test_preprocess_inference_calls_bundle_and_transforms(monkeypatch):
    cols = ["Credit_Limit", "Total_Trans_Amt"]
    bundle = {
        "preprocessor": DummyPreprocessor(cols),
        "input_features": cols,
    }
    monkeypatch.setattr(pi, "load_preprocessing_bundle", lambda *a, **kw: bundle)

    df = pd.DataFrame({
        "CLIENTNUM": [101, 102],
        "Credit_Limit": [1.0, 2.0],
        "Total_Trans_Amt": [3.0, 4.0],
    })

    out = pi.preprocess_inference(df)

    assert list(out.columns) == cols
    assert np.allclose(out.to_numpy(), [[10.0, 30.0], [20.0, 40.0]])
    assert out.index.equals(df.index)


def test_preprocess_inference_missing_columns():
    bundle = {
        "preprocessor": DummyPreprocessor(["Credit_Limit", "Total_Trans_Amt"]),
        "input_features": ["Credit_Limit", "Total_Trans_Amt"],
    }
    df = pd.DataFrame({"Credit_Limit": [1.0]})

    with pytest.raises(ValueError, match="Missing required input features"):
        pi.preprocess_inference(df, bundle=bundle)