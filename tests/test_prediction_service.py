"""Tests for prediction_service — inference paths and error handling."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from amalia.artifact_loader import LoadedArtifacts
from amalia.input_schema import ObservationRecord
from amalia.prediction_service import PredictionResult, _sigmoid_to_score, predict
from amalia.scenario_library import SCENARIOS


class TestSigmoidToScore:
    def test_very_negative_raw_gives_high_score(self):
        score = _sigmoid_to_score(-0.5)
        assert score > 50

    def test_very_positive_raw_gives_low_score(self):
        score = _sigmoid_to_score(0.5)
        assert score < 50

    def test_score_bounds(self):
        for raw in [-2.0, -1.0, 0.0, 0.5, 1.0]:
            s = _sigmoid_to_score(raw)
            assert 0 <= s <= 100


class TestPredictWithNoArtifacts:
    def test_returns_error_when_not_ready(self):
        artifacts = LoadedArtifacts(active_backend="none", load_error="No model.")
        record = ObservationRecord()
        result = predict(record, artifacts)
        assert not result.succeeded
        assert result.label == "Error"
        assert result.error is not None


class TestPredictWithMockOnnx:
    def _make_onnx_artifacts(self, raw_score: float):
        session = MagicMock()
        session.get_inputs.return_value = [MagicMock(name="input")]
        scores_output = np.array([[raw_score]], dtype=np.float32)
        session.run.return_value = [np.array([-1]), scores_output]
        return LoadedArtifacts(onnx_session=session, active_backend="onnx")

    def test_anomaly_scenario_produces_is_anomaly_true(self):
        artifacts = self._make_onnx_artifacts(-0.4)
        record = SCENARIOS["Velocity Spike"]
        result = predict(record, artifacts)
        assert result.succeeded
        assert result.inference_backend == "onnx"
        assert result.is_anomaly  # score should be > 50 for raw=-0.4

    def test_normal_scenario_produces_is_anomaly_false(self):
        artifacts = self._make_onnx_artifacts(0.3)
        record = SCENARIOS["Normal"]
        result = predict(record, artifacts)
        assert result.succeeded
        assert not result.is_anomaly

    def test_inference_latency_populated(self):
        artifacts = self._make_onnx_artifacts(-0.3)
        result = predict(ObservationRecord(), artifacts)
        assert result.inference_latency_ms >= 0

    def test_onnx_exception_returns_error_result(self):
        session = MagicMock()
        session.get_inputs.side_effect = RuntimeError("ONNX crash")
        artifacts = LoadedArtifacts(onnx_session=session, active_backend="onnx")
        result = predict(ObservationRecord(), artifacts)
        assert not result.succeeded
        assert "Inference failed" in result.error


class TestPredictWithMockSklearn:
    def _make_sklearn_artifacts(self, decision_val: float):
        pipeline = MagicMock()
        pipeline.decision_function.return_value = np.array([decision_val])
        return LoadedArtifacts(sklearn_pipeline=pipeline, active_backend="sklearn")

    def test_sklearn_backend_runs(self):
        artifacts = self._make_sklearn_artifacts(-0.35)
        result = predict(ObservationRecord(), artifacts)
        assert result.succeeded
        assert result.inference_backend == "sklearn"

    def test_warnings_passed_through(self):
        artifacts = self._make_sklearn_artifacts(0.2)
        result = predict(ObservationRecord(), artifacts, input_warnings=["test warning"])
        assert "test warning" in result.warnings


class TestAllScenarios:
    """Smoke-test that all predefined scenarios produce valid results."""

    def _make_sklearn_artifacts(self):
        pipeline = MagicMock()
        pipeline.decision_function.return_value = np.array([-0.1])
        return LoadedArtifacts(sklearn_pipeline=pipeline, active_backend="sklearn")

    @pytest.mark.parametrize("name", list(SCENARIOS.keys()))
    def test_scenario_runs(self, name):
        artifacts = self._make_sklearn_artifacts()
        record = SCENARIOS[name]
        result = predict(record, artifacts)
        assert result.succeeded
        assert 0 <= result.anomaly_score <= 100
        assert result.label in ("Normal", "Anomaly")
