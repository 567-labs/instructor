from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "prepare_release.py"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path
    (root / "pyproject.toml").write_text(
        '[project]\nname = "instructor"\nversion = "1.2.3"\n'
        '[project.urls]\nrepository = "https://github.com/567-labs/instructor"\n',
        encoding="utf-8",
    )
    (root / "uv.lock").write_text(
        'version = 1\n[[package]]\nname = "instructor"\nversion = "1.2.3"\n', encoding="utf-8"
    )
    package = root / "instructor"
    package.mkdir()
    (package / "__init__.py").write_text('__version__ = "1.2.3"\n', encoding="utf-8")
    (root / "CHANGELOG.md").write_text(CHANGELOG, encoding="utf-8")
    return root


def _run(root: Path, expected_version: str = "1.2.3") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--project-root",
            str(root),
            "--output",
            str(root / "release-notes.md"),
            "--expected-version",
            expected_version,
        ],
        check=False,
        capture_output=True,
        text=True,
    )


CHANGELOG = """# Changelog

## [Unreleased]

## [1.2.3] - 2026-08-02

### Fixed
- Correct retry accounting.

---

## [1.2.2] - 2026-07-01

### Fixed
- Previous fix.

[Unreleased]: https://github.com/567-labs/instructor/compare/v1.2.3...HEAD
[1.2.3]: https://github.com/567-labs/instructor/compare/v1.2.2...v1.2.3
"""


@pytest.mark.parametrize(
    "version,previous", [("1.2.3", "1.2.2"), ("2.0.0.dev1", "1.18.0"), ("2.0.0rc1", "2.0.0b1"), ("2.0.0", "2.0.0rc1")]
)
def test_prepare_release_validates_and_extracts_notes(root, version, previous):
    for path in ("pyproject.toml", "uv.lock", "instructor/__init__.py", "CHANGELOG.md"):
        file = root / path
        file.write_text(file.read_text().replace("1.2.3", version).replace("1.2.2", previous))
    result = _run(root, version)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == version
    assert (root / "release-notes.md").read_text() == "### Fixed\n- Correct retry accounting.\n"


@pytest.mark.parametrize(
    "tag,target",
    [
        ("v1.18.1", "refs/heads/release/1.x false"),
        ("v2.0.0", "refs/heads/main false"),
        *((f"v2.0.0{stage}1", "refs/heads/main true") for stage in ("a", "b", "rc")),
        *((tag, "") for tag in ("v2.0.0.dev1", "v2.0.0+local", "v2.00.0", "v1.18.1rc1", "v3.0.0", "v2.0.0\n")),
    ],
)
def test_public_tag_policy(tag, target):
    result = subprocess.run([sys.executable, "-I", str(SCRIPT), "--public-tag", tag], capture_output=True, text=True)
    assert result.returncode == (0 if target else 2), result.stderr
    assert result.stdout.strip() == target


def test_prepare_release_rejects_expected_version_mismatch(root):
    result = _run(root, expected_version="1.2.4")
    assert result.returncode == 2
    assert "expected version 1.2.4, but source declares 1.2.3" in result.stderr


@pytest.mark.parametrize(
    "path,before,after,diagnostics",
    [
        ("CHANGELOG.md", "## [1.2.2]", "## [1.2.3]", ["exactly one dated [1.2.3] section"]),
        ("CHANGELOG.md", "[1.2.3]:", "", ["missing the [1.2.3] comparison link"]),
        ("uv.lock", "1.2.3", "1.2.2", ["pyproject.toml=1.2.3, uv.lock=1.2.2"]),
        ("instructor/__init__.py", "1.2.3", "1.2.2", ["pyproject.toml=1.2.3, instructor.__version__=1.2.2"]),
        ("instructor/__init__.py", "__version__", "other", ["exactly one string __version__"]),
        (
            "pyproject.toml",
            "567-labs",
            "instructor-ai",
            ["repository URL mismatch", "expected=https://github.com/567-labs/instructor"],
        ),
    ],
)
def test_release_rejects_inconsistent_inputs(root, path, before, after, diagnostics):
    file = root / path
    file.write_text(file.read_text().replace(before, after))
    result = _run(root)
    assert result.returncode == 2
    assert all(message in result.stderr for message in diagnostics)
    assert not (root / "release-notes.md").exists()
