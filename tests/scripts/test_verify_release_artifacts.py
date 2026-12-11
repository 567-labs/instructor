import tarfile
import zipfile
from pathlib import Path

import pytest

from packaging.requirements import Requirement
from scripts.verify_release_artifacts import (
    expected_requirements,
    package_files,
    verify_metadata,
    verify_sdist,
    verify_wheel,
)


def test_nested_extras_do_not_leak_into_the_base_package() -> None:
    dependency = "sdk>=1; python_version < '3.12'"
    extras = {"api": [dependency], "legacy": ["instructor[api]"], "dev": ["instructor[api,legacy]"]}
    project = {"name": "instructor", "optional-dependencies": extras}
    assert expected_requirements(project) == {Requirement(f"{dependency} and extra == '{name}'") for name in extras}
    extras["api"] = ["instructor[dev]"]
    with pytest.raises(ValueError, match="Invalid extra"):
        expected_requirements(project)


def test_release_payload_excludes_only_known_development_files(tmp_path: Path) -> None:
    root = tmp_path / "instructor"
    payload = {"__init__.py", "__init__.pyi", "py.typed", "rules.toml", "unexpected.pth"}
    for name in payload | {".ruff.toml", ".ruff_cache/entry", "__pycache__/entry", "old.pyc"}:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert set(package_files(tmp_path)) == {f"instructor/{name}" for name in payload}


def test_wheel_rejects_an_extra_python_startup_hook(tmp_path: Path) -> None:
    wheel = tmp_path / "instructor.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("unexpected.pth", "import sys\n")
    with pytest.raises(ValueError, match="Unexpected.*wheel files"):
        verify_wheel(wheel, tmp_path, {}, {"version": "1"})


def test_wheel_rejects_an_undeclared_dependency() -> None:
    project = {"name": "instructor", "version": "1", "requires-python": ">=3.10"}
    metadata = b"Name: instructor\nVersion: 1\nRequires-Python: >=3.10\nRequires-Dist: unexpected\n"
    with pytest.raises(ValueError, match="dependencies differ"):
        verify_metadata(metadata, project)


def test_source_archive_rejects_an_external_link(tmp_path: Path) -> None:
    sdist = tmp_path / "instructor.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        member = tarfile.TarInfo("instructor-1/README.md")
        member.type = tarfile.SYMTYPE
        member.linkname = "../outside"
        archive.addfile(member)
    with pytest.raises(ValueError, match="source archive member"):
        verify_sdist(sdist, {"README.md": tmp_path / "README.md"}, b"", "1")
