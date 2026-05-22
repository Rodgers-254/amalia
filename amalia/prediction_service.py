"""Run anomaly inference against loaded model artifacts."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from amalia.artifact_loader import LoadedArtifacts
from amalia.feature_builder import build_feature_dataframe, build_feature_vector
from amalia.input_schema import ObservationRecord
from amalia.settings import ANOMALY_SCORE_THRESHOLD


@dataclass
class PredictionResult:
    anomaly_score: int  # 0–100
    is_anomaly: bool
    label: str
    raw_score: float
    inference_backend: str
    inference_latency_ms: float
    warnings: list[str] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def succeeded(self) -> bool:
        return self.error is None


def _sigmoid_to_score(raw: float) -> int:
    """Map an Isolation Forest decision-function value to a 0–100 anomaly score.

    Isolation Forest returns negative values for anomalies. We negate and
    apply a sigmoid so that anomalies map to high scores.
    """
    negated = -raw
    sig = 1.0 / (1.0 + np.exp(-negated * 3.0))
    return int(round(sig * 100))


def _run_onnx(session, vector: np.ndarray) -> tuple[float, int]:
    """Return (raw_score, anomaly_score). Raises on failure."""
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: vector})

    # ONNX Isolation Forest typically outputs [labels, scores] or just [labels].
    # We check for a second output (raw scores) and fall back to label-only scoring.
    if len(outputs) >= 2 and outputs[1] is not None:
        raw = float(outputs[1].ravel()[0])
    else:
        label_val = int(outputs[0].ravel()[0])
        # IsolationForest ONNX label convention: -1 = anomaly, 1 = normal
        raw = -0.3 if label_val == -1 else 0.15

    return raw, _sigmoid_to_score(raw)


def _run_sklearn(pipeline, df) -> tuple[float, int]:
    """Return (raw_score, anomaly_score). Raises on failure."""
    if hasattr(pipeline, "decision_function"):
        raw = float(pipeline.decision_function(df).ravel()[0])
    elif hasattr(pipeline, "score_samples"):
        raw = float(pipeline.score_samples(df).ravel()[0])
    else:
        label_val = int(pipeline.predict(df).ravel()[0])
        raw = -0.3 if label_val == -1 else 0.15

    return raw, _sigmoid_to_score(raw)


def predict(
    record: ObservationRecord,
    artifacts: LoadedArtifacts,
    input_warnings: Optional[list[str]] = None,
) -> PredictionResult:
    """Run inference and return a PredictionResult."""
    start = time.perf_counter()
    warnings = list(input_warnings or [])

    if not artifacts.ready:
        elapsed = (time.perf_counter() - start) * 1000
        return PredictionResult(
            anomaly_score=0,
            is_anomaly=False,
            label="Error",
            raw_score=0.0,
            inference_backend="none",
            inference_latency_ms=elapsed,
            error=artifacts.load_error or "No model artifact loaded.",
        )

    try:
        if artifacts.active_backend == "onnx":
            vector = build_feature_vector(record)
            raw, score = _run_onnx(artifacts.onnx_session, vector)
            backend = "onnx"
        else:
            df = build_feature_dataframe(record)
            raw, score = _run_sklearn(artifacts.sklearn_pipeline, df)
            backend = "sklearn"

        is_anomaly = score >= ANOMALY_SCORE_THRESHOLD
        elapsed = (time.perf_counter() - start) * 1000

        return PredictionResult(
            anomaly_score=score,
            is_anomaly=is_anomaly,
            label="Anomaly" if is_anomaly else "Normal",
            raw_score=raw,
            inference_backend=backend,
            inference_latency_ms=elapsed,
            warnings=warnings,
        )

    except Exception as exc:  # noqa: BLE001
        elapsed = (time.perf_counter() - start) * 1000
        return PredictionResult(
            anomaly_score=0,
            is_anomaly=False,
            label="Error",
            raw_score=0.0,
            inference_backend=artifacts.active_backend,
            inference_latency_ms=elapsed,
            error=f"Inference failed: {exc}",
        )
