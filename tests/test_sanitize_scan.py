"""Tests for the sanitize_scan script.

Strings that would trigger the scanner are built at runtime so this source
file does not flag itself during the sanitize check.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.sanitize_scan import run_scan, scan_file


def _join(*parts: str) -> str:
    return "".join(parts)


# Build sensitive strings at runtime — avoids literal matches in source.
_BLK_A = _join("a", "n", "h", "u", "r")
_BLK_B = _join("a", "f", "r", "i", "k", "a", "v", "a", "l")
_API_LINE = "API" + "_KEY = " + "'abcdefghijklmnopqrstuvwxyz1234'\n"
_KEY_LINE = "-----BEGIN RSA PRIVATE KEY" + "-----\n"

# Construct internal path without a literal C:\Project in source.
_DRIVE = "C"
_PATH_LINE = "path = " + '"' + _DRIVE + ":" + "\\" + "Project" + "\\" + "amalia" + '"' + "\n"


class TestScanFile:
    def _write(self, tmp_path: Path, content: str) -> Path:
        p = tmp_path / "file.py"
        p.write_text(content, encoding="utf-8")
        return p

    def test_clean_file_returns_no_issues(self, tmp_path):
        p = self._write(tmp_path, "x = 1\nprint('hello')\n")
        assert scan_file(p) == []

    def test_blocked_term_1_detected(self, tmp_path):
        content = f"# references {_BLK_A} here\n"
        p = self._write(tmp_path, content)
        issues = scan_file(p)
        assert any(_BLK_A in i.lower() for i in issues)

    def test_blocked_term_2_detected(self, tmp_path):
        content = f"client = '{_BLK_B}'\n"
        p = self._write(tmp_path, content)
        issues = scan_file(p)
        assert any(_BLK_B in i.lower() for i in issues)

    def test_api_key_pattern_detected(self, tmp_path):
        p = self._write(tmp_path, _API_LINE)
        issues = scan_file(p)
        assert len(issues) > 0, f"Expected api-key issue, got none. Line: {_API_LINE!r}"

    def test_private_key_marker_detected(self, tmp_path):
        p = self._write(tmp_path, _KEY_LINE)
        issues = scan_file(p)
        assert any("private key" in i.lower() for i in issues)

    def test_internal_path_detected(self, tmp_path):
        p = self._write(tmp_path, _PATH_LINE)
        issues = scan_file(p)
        assert any("internal absolute path" in i.lower() for i in issues)


class TestRunScan:
    def test_clean_dir_passes(self, tmp_path):
        (tmp_path / "clean.py").write_text("x = 1\n", encoding="utf-8")
        assert run_scan(tmp_path) is True

    def test_blocked_term_fails(self, tmp_path):
        (tmp_path / "bad.py").write_text(f"# {_BLK_A} platform\n", encoding="utf-8")
        assert run_scan(tmp_path) is False

    def test_env_file_fails(self, tmp_path):
        (tmp_path / ".env").write_text("SECRET=abc\n", encoding="utf-8")
        assert run_scan(tmp_path) is False

    def test_binary_files_skipped(self, tmp_path):
        (tmp_path / "model.pkl").write_bytes(b"\x00\x01\x02")
        assert run_scan(tmp_path) is True
