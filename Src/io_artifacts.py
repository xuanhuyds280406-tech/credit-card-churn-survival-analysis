'''
File này là gì: Module quản lý nạp, kiểm tra và đối chiếu artifacts/metadata từ đĩa.
Công dụng: Gom thao tác load preprocessing bundle, survival model và metadata JSON về một chỗ.
Vì sao cần nó: Tránh rải joblib.load/json.load khắp nơi, bắt sớm lệch schema/phiên bản và dễ cache.
Nội dung bên trong: load_preprocessing_bundle(), load_survival_metadata(),
load_survival_model() và validate_artifacts_consistency().

File này đảm bảo các file đều kết nối vào chung 1 phiên bản
'''

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any
import warnings

import joblib
import sklearn

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PREPROCESSING_PATH = ROOT_DIR / "Artifacts" / "general_preprocessing_pipeline.joblib"
DEFAULT_SURVIVAL_MODEL_PATH = ROOT_DIR / "Artifacts" / "survival_model.joblib"
DEFAULT_SURVIVAL_METADATA_PATH = ROOT_DIR / "Artifacts" / "survival_metadata.json"

REQUIRED_BUNDLE_KEYS = {"preprocessor", "input_features"}
REQUIRED_METADATA_KEYS = {"run_id", "entry_time", "max_tenure_train"}


@lru_cache(maxsize=4)
def _load_joblib_cached(path_str: str) -> Any:
    return joblib.load(Path(path_str))


def clear_artifact_caches() -> None:
    """Xóa cache khi ghi đè artifact (đặc biệt hữu ích cho pytest)."""
    _load_joblib_cached.cache_clear()


def load_preprocessing_bundle(
    path: Path | str = DEFAULT_PREPROCESSING_PATH,
    *,
    warn_on_sklearn_mismatch: bool = True,
    use_cache: bool = False,
) -> dict[str, Any]:
    """Load và kiểm tra bundle tiền xử lý đã xuất từ preprocessing_training.py."""
    artifact_path = Path(path).resolve()
    if not artifact_path.exists():
        raise FileNotFoundError(f"Preprocessing artifact not found: {artifact_path}")

    bundle = _load_joblib_cached(str(artifact_path)) if use_cache else joblib.load(artifact_path)
    if not isinstance(bundle, dict):
        raise TypeError(f"Expected dict bundle in {artifact_path}, got {type(bundle).__name__}")

    missing_keys = REQUIRED_BUNDLE_KEYS - set(bundle.keys())
    if missing_keys:
        raise KeyError(f"Preprocessing bundle missing keys: {sorted(missing_keys)}")

    preprocessor = bundle["preprocessor"]
    if not hasattr(preprocessor, "transform"):
        raise TypeError("bundle['preprocessor'] must implement .transform()")

    input_features = list(bundle["input_features"])
    if not input_features:
        raise ValueError("bundle['input_features'] must not be empty")

    saved_sklearn = bundle.get("sklearn_version")
    if warn_on_sklearn_mismatch and saved_sklearn and saved_sklearn != sklearn.__version__:
        warnings.warn(
            f"sklearn version mismatch: artifact={saved_sklearn}, runtime={sklearn.__version__}",
            RuntimeWarning,
            stacklevel=2,
        )

    return {
        "preprocessor": preprocessor,
        "input_features": input_features,
        "sklearn_version": saved_sklearn,
    }


def load_survival_metadata(
    path: Path | str = DEFAULT_SURVIVAL_METADATA_PATH,
    *,
    required_keys: set[str] = REQUIRED_METADATA_KEYS,
) -> dict[str, Any]:
    """Load và kiểm tra các khóa bắt buộc của survival_metadata.json."""
    meta_path = Path(path).resolve()
    if not meta_path.exists():
        raise FileNotFoundError(f"Survival metadata not found: {meta_path}")

    with meta_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {meta_path}, got {type(data).__name__}")

    missing_keys = set(required_keys) - set(data.keys())
    if missing_keys:
        raise KeyError(f"Survival metadata missing keys: {sorted(missing_keys)}")

    return data


def load_survival_model(
    path: Path | str = DEFAULT_SURVIVAL_MODEL_PATH,
    *,
    require_survival_fn: bool = True,
    use_cache: bool = False,
) -> Any:
    """Load mô hình Survival chính (mặc định yêu cầu predict_survival_function)."""
    model_path = Path(path).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Survival model not found: {model_path}")

    model = _load_joblib_cached(str(model_path)) if use_cache else joblib.load(model_path)
    if require_survival_fn:
        if not hasattr(model, "predict_survival_function"):
            raise TypeError("Survival model must expose predict_survival_function()")
    elif not (hasattr(model, "predict_survival_function") or hasattr(model, "predict")):
        raise TypeError("Loaded survival model does not expose a recognized prediction method")
    return model


def validate_artifacts_consistency(
    bundle: dict[str, Any],
    metadata: dict[str, Any],
    model: Any | None = None,
) -> None:
    """Đối chiếu khớp feature và cảnh báo lệch phiên bản giữa bundle, metadata và model."""
    meta_features = metadata.get("input_features")
    if meta_features is None:
        meta_features = metadata.get("features")
    if meta_features is not None and list(meta_features) != list(bundle["input_features"]):
        raise ValueError("Feature mismatch between preprocessing bundle and survival metadata")

    meta_sklearn = metadata.get("sklearn_version")
    bundle_sklearn = bundle.get("sklearn_version")
    if meta_sklearn and bundle_sklearn and meta_sklearn != bundle_sklearn:
        warnings.warn(
            f"sklearn version mismatch between bundle ({bundle_sklearn}) and metadata ({meta_sklearn})",
            RuntimeWarning,
            stacklevel=2,
        )

    if model is not None and hasattr(model, "feature_names_in_"):
        model_features = list(model.feature_names_in_)
        if model_features != list(bundle["input_features"]):
            raise ValueError("Feature mismatch between preprocessing bundle and survival model")