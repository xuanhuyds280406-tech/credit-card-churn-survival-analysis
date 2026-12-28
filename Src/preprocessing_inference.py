from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
import pandas as pd

from io_artifacts import DEFAULT_PREPROCESSING_PATH, load_preprocessing_bundle


def preprocess_inference(
    df: pd.DataFrame,
    bundle: Mapping[str, Any] | None = None,
    *,
    path: Path | str = DEFAULT_PREPROCESSING_PATH,
    use_cache: bool = False,
) -> pd.DataFrame:
    '''
    Check whether the number of variables is enough or not and then preprocess
    '''
    
    prep_bundle = bundle if bundle is not None else load_preprocessing_bundle(path, use_cache=use_cache)

    required_cols = list(prep_bundle["input_features"])
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required input features: {missing}")

    preprocessor = prep_bundle["preprocessor"]
    transformed = preprocessor.transform(df[required_cols])

    if isinstance(transformed, pd.DataFrame):
        return transformed.copy()

    cols = list(getattr(preprocessor, "feature_names_in_", required_cols))
    return pd.DataFrame(transformed, columns=cols, index=df.index)