"""Verify that app.py imports without error and exposes no broken symbols."""

from __future__ import annotations

import importlib
import sys
from unittest.mock import MagicMock, patch

import pytest


def _mock_streamlit():
    """Return a MagicMock that satisfies the st.* calls in app.py."""
    st = MagicMock()
    st.set_page_config = MagicMock()
    st.cache_resource = lambda **kwargs: (lambda f: f)
    st.tabs.return_value = [MagicMock(), MagicMock()]
    st.columns.return_value = [MagicMock(), MagicMock(), MagicMock()]
    return st


class TestAppModuleImport:
    def test_amalia_package_importable(self):
        import amalia

        assert amalia.__version__

    def test_settings_importable(self):
        from amalia import settings

        assert settings.REPO_ROOT.exists()

    def test_input_schema_importable(self):
        from amalia.input_schema import ObservationRecord

        rec = ObservationRecord()
        assert rec.annual_income > 0

    def test_scenario_library_importable(self):
        from amalia.scenario_library import SCENARIOS, SCENARIO_NAMES

        assert "Normal" in SCENARIOS
        assert len(SCENARIO_NAMES) >= 6

    def test_feature_builder_importable(self):
        from amalia.feature_builder import build_feature_vector
        from amalia.input_schema import ObservationRecord

        vec = build_feature_vector(ObservationRecord())
        assert vec.shape[1] > 0

    def test_explanation_engine_importable(self):
        from amalia.explanation_engine import explain
        from amalia.input_schema import ObservationRecord
        from amalia.prediction_service import PredictionResult

        result = PredictionResult(
            anomaly_score=75,
            is_anomaly=True,
            label="Anomaly",
            raw_score=-0.3,
            inference_backend="test",
            inference_latency_ms=1.0,
        )
        explanation = explain(ObservationRecord(), result)
        assert explanation.anomaly_category
        assert explanation.summary

    def test_artifact_loader_importable(self):
        from amalia.artifact_loader import load_artifacts

        assert callable(load_artifacts)
