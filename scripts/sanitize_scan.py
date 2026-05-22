"""
Sanitize scan — checks the repository for secrets, internal references, and
blocked terms before committing.

Usage:
    python scripts/sanitize_scan.py [--path PATH]

Exit code 0 = clean. Exit code 1 = issues found.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Blocked terms — internal company/product names that must not appear in
# public source files. Add lowercase versions only; matching is case-insensitive.
# ---------------------------------------------------------------------------

BLOCKED_TERMS: list[str] = [
    "afrikaval",
    "africaval",
    "afrikabal",
    "axk",
    "axion",
    "anhur",
    "omni internal",
    "omni platform",
]

# ---------------------------------------------------------------------------
# Secret patterns
# ---------------------------------------------------------------------------

SECRET_PATTERNS: list[tuple[str, str]] = [
    (r"(?i)api[_\-]?key\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{20,}", "API key assignment"),
    (r"(?i)secret\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}", "Secret assignment"),
    (r"(?i)password\s*[:=]\s*['\"]?[^\s'\"]{8,}", "Password assignment"),
    (r"(?i)(mongodb|postgres|mysql|redis|amqp)\+?://[^\s'\"]{10,}", "Database URL"),
    (r"(?i)bearer\s+[A-Za-z0-9_\-\.]{20,}", "Bearer token"),
    (r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----", "Private key marker"),
    (r"(?i)jwt[_\-]?secret\s*[:=]", "JWT secret assignment"),
    (r"eyJ[A-Za-z0-9_\-]{20,}\.[A-Za-z0-9_\-]{20,}\.[A-Za-z0-9_\-]{20,}", "JWT-like string"),
    (r"(?i)ghp_[A-Za-z0-9]{36}", "GitHub personal access token"),
    (r"(?i)sk-[A-Za-z0-9]{32,}", "OpenAI-style API key"),
    (r"(?i)AKIA[0-9A-Z]{16}", "AWS access key"),
    (r"(?i)private_key\s*[:=]", "Private key field"),
]

# Absolute Windows-style paths that look internal (drive-letter paths in source).
INTERNAL_PATH_PATTERN = re.compile(
    r"[A-Za-z]:\\(?:Project|Users|workspace|src)\\[A-Za-z]"
)

# ---------------------------------------------------------------------------
# File filtering
# ---------------------------------------------------------------------------

BINARY_SUFFIXES = {
    ".pkl", ".onnx", ".parquet", ".png", ".jpg", ".jpeg",
    ".gif", ".ico", ".woff", ".woff2", ".ttf", ".eot",
    ".pyc", ".pyo", ".so", ".dll", ".exe",
}

SKIP_DIRS = {
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache",
    "node_modules", ".venv", "venv", "env",
    ".streamlit",
}

SKIP_FILES = {
    ".env",
    ".env.local",
    ".env.production",
    # The scanner itself contains every blocked term by design — exclude it.
    "sanitize_scan.py",
    # Task/brief document — internal reference, not part of the public codebase.
    "CLAUDE_PUBLIC_RELEASE_TASK.md",
}


def should_skip(path: Path) -> bool:
    for part in path.parts:
        if part in SKIP_DIRS:
            return True
    if path.name in SKIP_FILES:
        return True
    if path.suffix.lower() in BINARY_SUFFIXES:
        return True
    return False


# ---------------------------------------------------------------------------
# Scanning logic
# ---------------------------------------------------------------------------

def scan_file(path: Path) -> list[str]:
    issues: list[str] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        issues.append(f"  Could not read file: {exc}")
        return issues

    lines = text.splitlines()

    for lineno, line in enumerate(lines, 1):
        line_lower = line.lower()

        for term in BLOCKED_TERMS:
            if term in line_lower:
                issues.append(f"  Line {lineno}: blocked term '{term}' found")

        for pattern, label in SECRET_PATTERNS:
            if re.search(pattern, line):
                issues.append(f"  Line {lineno}: {label} detected")

        if INTERNAL_PATH_PATTERN.search(line):
            issues.append(f"  Line {lineno}: internal absolute path detected")

    return issues


def scan_for_env_files(root: Path) -> list[Path]:
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fname in filenames:
            if fname == ".env" or fname.startswith(".env."):
                found.append(Path(dirpath) / fname)
    return found


def run_scan(root: Path) -> bool:
    """Return True if the repo is clean, False if issues were found."""
    print(f"Scanning: {root}\n")
    any_issue = False

    # Check for .env files anywhere in the tree.
    env_files = scan_for_env_files(root)
    if env_files:
        any_issue = True
        print("[FAIL] .env file(s) found — must not be committed:")
        for p in env_files:
            print(f"  {p}")
        print()

    # Scan all text files.
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if should_skip(fpath):
                continue
            issues = scan_file(fpath)
            if issues:
                any_issue = True
                rel = fpath.relative_to(root)
                print(f"[FAIL] {rel}")
                for issue in issues:
                    print(issue)
                print()

    if any_issue:
        print("SCAN RESULT: Issues found. Do not commit until resolved.")
        return False

    print("SCAN RESULT: Clean. No blocked terms or secret patterns detected.")
    return True


def main():
    parser = argparse.ArgumentParser(description="Sanitize scan for the Amalia repo.")
    parser.add_argument(
        "--path",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root to scan (default: parent of this script)",
    )
    args = parser.parse_args()

    clean = run_scan(args.path)
    sys.exit(0 if clean else 1)


if __name__ == "__main__":
    main()
