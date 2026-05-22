"""Tests for artifact_loader — model loading and fallback logic."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from amalia.artifact_loader import LoadedArtifacts, _try_load_onnx, _try_load_pkl, load_artifacts


class TestLoadedArtifacts:
    def test_ready_onnx(self):
        a = LoadedArtifacts(onnx_session=MagicMock(), active_backend="onnx")
        assert a.ready

    def test_ready_sklearn(self):
        a = LoadedArtifacts(sklearn_pipeline=MagicMock(), active_backend="sklearn")
        assert a.ready

    def test_not_ready_none(self):
        a = LoadedArtifacts(active_backend="none")
        assert not a.ready


class TestTryLoadOnnx:
    def test_missing_file_returns_error(self, tmp_path):
        session, err = _try_load_onnx(tmp_path / "nonexistent.onnx")
        assert session is None
        assert "not found" in err.lower()

    def test_onnxruntime_import_error(self, tmp_path):
        fake = tmp_path / "model.onnx"
        fake.write_bytes(b"dummy")
        with patch.dict("sys.modules", {"onnxruntime": None}):
            session, err = _try_load_onnx(fake)
        assert session is None
        assert err is not None

    def test_onnx_load_exception(self, tmp_path):
        fake = tmp_path / "model.onnx"
        fake.write_bytes(b"not a valid onnx file")
        with patch("amalia.artifact_loader._try_load_onnx", return_value=(None, "ONNX load failed: bad format")):
            session, err = _try_load_onnx(fake)
        assert session is None


class TestTryLoadPkl:
    def test_missing_file_returns_error(self, tmp_path):
        pipeline, err = _try_load_pkl(tmp_path / "nonexistent.pkl")
        assert pipeline is None
        assert "not found" in err.lower()

    def test_joblib_import_error(self, tmp_path):
        fake = tmp_path / "pipeline.pkl"
        fake.write_bytes(b"dummy")
        with patch.dict("sys.modules", {"joblib": None}):
            pipeline, err = _try_load_pkl(fake)
        assert pipeline is None
        assert err is not None


class TestLoadArtifacts:
    def test_falls_back_when_both_missing(self, tmp_path):
        result = load_artifacts(
            onnx_path=tmp_path / "a.onnx",
            pkl_path=tmp_path / "b.pkl",
        )
        assert not result.ready
        assert result.load_error is not None
        assert "Both model backends failed" in result.load_error

    def test_uses_onnx_when_available(self, tmp_path):
        mock_session = MagicMock()
        with patch("amalia.artifact_loader._try_load_onnx", return_value=(mock_session, None)):
            result = load_artifacts(
                onnx_path=tmp_path / "a.onnx",
                pkl_path=tmp_path / "b.pkl",
            )
        assert result.ready
        assert result.active_backend == "onnx"
        assert result.onnx_session is mock_session

    def test_falls_back_to_sklearn_when_onnx_fails(self, tmp_path):
        mock_pipeline = MagicMock()
        with (
            patch("amalia.artifact_loader._try_load_onnx", return_value=(None, "onnx error")),
            patch("amalia.artifact_loader._try_load_pkl", return_value=(mock_pipeline, None)),
        ):
            result = load_artifacts(
                onnx_path=tmp_path / "a.onnx",
                pkl_path=tmp_path / "b.pkl",
            )
        assert result.ready
        assert result.active_backend == "sklearn"
