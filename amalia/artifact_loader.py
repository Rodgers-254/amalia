"""Model artifact loading with ONNX-first, sklearn-fallback strategy."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from amalia.settings import ONNX_MODEL_PATH, PKL_MODEL_PATH

logger = logging.getLogger(__name__)


@dataclass
class LoadedArtifacts:
    onnx_session: Optional[Any] = None
    sklearn_pipeline: Optional[Any] = None
    active_backend: str = "none"
    load_error: Optional[str] = None

    @property
    def ready(self) -> bool:
        return self.active_backend in ("onnx", "sklearn")


def _try_load_onnx(path: Path) -> tuple[Any, Optional[str]]:
    """Return (session, error_message). session is None on failure."""
    if not path.exists():
        return None, f"ONNX model not found: {path}"
    try:
        import onnxruntime as rt  # type: ignore

        opts = rt.SessionOptions()
        opts.log_severity_level = 3  # suppress verbose ONNX logs
        session = rt.InferenceSession(str(path), sess_options=opts)
        logger.info("ONNX model loaded from %s", path)
        return session, None
    except ImportError:
        return None, "onnxruntime is not installed — cannot use ONNX backend."
    except Exception as exc:
        return None, f"ONNX load failed: {exc}"


def _try_load_pkl(path: Path) -> tuple[Any, Optional[str]]:
    """Return (pipeline, error_message). pipeline is None on failure."""
    if not path.exists():
        return None, f"Pickle model not found: {path}"
    try:
        import joblib  # type: ignore

        pipeline = joblib.load(str(path))
        logger.info("sklearn pipeline loaded from %s", path)
        return pipeline, None
    except ImportError:
        return None, "joblib is not installed — cannot load sklearn pipeline."
    except Exception as exc:
        return None, f"Pickle load failed: {exc}"


def load_artifacts(
    onnx_path: Path = ONNX_MODEL_PATH,
    pkl_path: Path = PKL_MODEL_PATH,
) -> LoadedArtifacts:
    """
    Load model artifacts with ONNX-first strategy.

    Order:
      1. Try ONNX via onnxruntime.
      2. If ONNX fails, fall back to sklearn pipeline via joblib.
      3. If both fail, return an artifacts object with ready=False and an error message.
    """
    onnx_session, onnx_err = _try_load_onnx(onnx_path)
    if onnx_session is not None:
        return LoadedArtifacts(onnx_session=onnx_session, active_backend="onnx")

    logger.warning("ONNX backend unavailable (%s). Trying sklearn fallback.", onnx_err)

    sklearn_pipeline, pkl_err = _try_load_pkl(pkl_path)
    if sklearn_pipeline is not None:
        return LoadedArtifacts(sklearn_pipeline=sklearn_pipeline, active_backend="sklearn")

    combined_error = (
        f"Both model backends failed.\n"
        f"  ONNX: {onnx_err}\n"
        f"  sklearn: {pkl_err}\n"
        "Ensure models/anomaly.onnx or models/anomaly_pipeline.pkl is present."
    )
    logger.error(combined_error)
    return LoadedArtifacts(load_error=combined_error, active_backend="none")
