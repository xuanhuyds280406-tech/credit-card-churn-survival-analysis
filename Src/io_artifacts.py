"""
File này là gì: Module quản lý nạp, kiểm tra và đối chiếu artifacts/metadata từ đĩa.
Công dụng: Gom thao tác load inference config, preprocessing bundle, survival model và metadata JSON về một chỗ.
Vì sao cần nó: Tránh rải joblib.load/json.load/đường dẫn khắp nơi, bám 1 config gốc, bắt sớm lệch schema/phiên bản và dễ cache.
Nội dung bên trong: load_inference_config(), load_preprocessing_bundle(), load_survival_metadata(),
load_survival_model() và validate_artifacts_consistency().

File này đảm bảo các file đều kết nối vào chung 1 phiên bản.
"""

from __future__ import annotations

from functools import lru_cache
import importlib
import json
from pathlib import Path
from typing import Any
import warnings

import joblib
import numpy as np
import sklearn

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INFERENCE_CONFIG_PATH = ROOT_DIR / "Configuration" / "inference_config.json"

FALLBACK_ARTIFACTS = {
    "preprocessing_pipeline": "Artifacts/general_preprocessing_pipeline.joblib",
    "survival_model": "Artifacts/survival_model.joblib",
    "survival_metadata": "Artifacts/survival_metadata.json",
}

REQUIRED_BUNDLE_KEYS = {"preprocessor", "input_features"}
REQUIRED_METADATA_KEYS = {"training_run_id", "entry_time", "max_tenure_train"}


def _resolve_repo_path(raw_path: str | Path, base_dir: Path = ROOT_DIR) -> Path:
    path = Path(raw_path)
    return path.resolve() if path.is_absolute() else (base_dir / path).resolve()


def _ensure_survival_model_imported() -> None:
    """Đảm bảo các class survival tự định nghĩa đã được nạp trước khi joblib.load."""
    for module_name in ("survival_model", "Src.survival_model"):
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError:
            continue


@lru_cache(maxsize=4)
def _load_json_cached(path_str: str) -> dict[str, Any]:
    with Path(path_str).open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {path_str}, got {type(data).__name__}")
    return data


@lru_cache(maxsize=4)
def _load_joblib_cached(path_str: str) -> Any:
    _ensure_survival_model_imported()
    return joblib.load(Path(path_str))


def clear_artifact_caches() -> None:
    """Xóa cache khi ghi đè artifact hoặc config (đặc biệt hữu ích cho pytest)."""
    _load_joblib_cached.cache_clear()
    _load_json_cached.cache_clear()


def load_inference_config(
    config_path: Path | str = DEFAULT_INFERENCE_CONFIG_PATH,
    *,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Load cấu hình suy luận gốc từ Configuration/inference_config.json."""
    resolved = _resolve_repo_path(config_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Inference config not found: {resolved}")

    if use_cache:
        return dict(_load_json_cached(str(resolved)))

    with resolved.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {resolved}, got {type(data).__name__}")
    return data


def _get_artifact_path_from_config(
    key: str,
    *,
    config_path: Path | str = DEFAULT_INFERENCE_CONFIG_PATH,
) -> Path:
    resolved_config = _resolve_repo_path(config_path)
    if resolved_config.exists():
        cfg = load_inference_config(resolved_config, use_cache=True)
        artifacts_cfg = cfg.get("artifacts", {})
        if isinstance(artifacts_cfg, dict) and artifacts_cfg.get(key):
            return _resolve_repo_path(artifacts_cfg[key])
    return _resolve_repo_path(FALLBACK_ARTIFACTS[key])


def load_preprocessing_bundle(
    path: Path | str | None = None,
    *,
    config_path: Path | str = DEFAULT_INFERENCE_CONFIG_PATH,
    warn_on_sklearn_mismatch: bool = True,
    use_cache: bool = False,
) -> dict[str, Any]:
    """Load và kiểm tra bundle tiền xử lý theo inference_config.json (hoặc path ghi đè)."""
    artifact_path = (
        _resolve_repo_path(path)
        if path is not None
        else _get_artifact_path_from_config("preprocessing_pipeline", config_path=config_path)
    )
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


def _extract_metadata_sklearn_version(metadata: dict[str, Any]) -> str | None:
    direct = metadata.get("sklearn_version")
    if direct:
        return str(direct)
    lib_versions = metadata.get("library_versions")
    if isinstance(lib_versions, dict):
        version = lib_versions.get("scikit-learn") or lib_versions.get("sklearn")
        if version:
            return str(version)
    return None


def _extract_metadata_features(metadata: dict[str, Any]) -> list[Any] | None:
    for key in ("expected_features", "input_features", "features"):
        features = metadata.get(key)
        if features is not None:
            return list(features)
    return None


def load_survival_metadata(
    path: Path | str | None = None,
    *,
    config_path: Path | str = DEFAULT_INFERENCE_CONFIG_PATH,
    required_keys: set[str] = REQUIRED_METADATA_KEYS,
) -> dict[str, Any]:
    """Load và kiểm tra các khóa bắt buộc của survival_metadata.json."""
    meta_path = (
        _resolve_repo_path(path)
        if path is not None
        else _get_artifact_path_from_config("survival_metadata", config_path=config_path)
    )
    if not meta_path.exists():
        raise FileNotFoundError(f"Survival metadata not found: {meta_path}")

    with meta_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {meta_path}, got {type(data).__name__}")

    required = set(required_keys)
    missing_keys = required - set(data.keys())
    # Tương thích ngược nếu metadata cũ dùng run_id thay cho training_run_id
    if "training_run_id" in missing_keys and data.get("run_id"):
        missing_keys.remove("training_run_id")
    if missing_keys:
        raise KeyError(f"Survival metadata missing keys: {sorted(missing_keys)}")

    return data


def load_survival_model(
    path: Path | str | None = None,
    *,
    config_path: Path | str = DEFAULT_INFERENCE_CONFIG_PATH,
    require_survival_fn: bool = True,
    use_cache: bool = False,
) -> Any:
    """Load mô hình Survival tự định nghĩa (đảm bảo import survival_model trước khi unpickle)."""
    _ensure_survival_model_imported()

    model_path = (
        _resolve_repo_path(path)
        if path is not None
        else _get_artifact_path_from_config("survival_model", config_path=config_path)
    )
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
    """Đối chiếu khớp feature, lưới thời gian và cảnh báo lệch phiên bản giữa bundle, metadata và model."""
    meta_features = _extract_metadata_features(metadata)
    if meta_features is not None and meta_features != list(bundle["input_features"]):
        raise ValueError("Feature mismatch between preprocessing bundle and survival metadata")

    meta_sklearn = _extract_metadata_sklearn_version(metadata)
    bundle_sklearn = bundle.get("sklearn_version")
    if meta_sklearn and bundle_sklearn and meta_sklearn != bundle_sklearn:
        warnings.warn(
            f"sklearn version mismatch between bundle ({bundle_sklearn}) and metadata ({meta_sklearn})",
            RuntimeWarning,
            stacklevel=2,
        )

    if model is not None:
        if hasattr(model, "feature_names_in_"):
            model_features = list(model.feature_names_in_)
            if model_features != list(bundle["input_features"]):
                raise ValueError("Feature mismatch between preprocessing bundle and survival model")

        unique_times = getattr(model, "unique_times_", None)
        max_tenure = metadata.get("max_tenure_train")
        if unique_times is not None and max_tenure is not None:
            times_arr = np.asarray(unique_times, dtype=float)
            if times_arr.size > 0 and float(np.max(times_arr)) < float(max_tenure):
                warnings.warn(
                    f"Model max unique_times_ ({np.max(times_arr)}) < metadata max_tenure_train ({max_tenure})",
                    RuntimeWarning,
                    stacklevel=2,
                )