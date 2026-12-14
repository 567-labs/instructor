"""Exercise reporting against real pytest output, including xdist and collection."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.provider_test_evidence import summarize

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/provider_test_evidence.py"


def run_pytest(tmp_path, source, *args, **env):
    (tmp_path / "test_example.py").write_text(source)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *args],
        cwd=tmp_path,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": "", **env},
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize(
    ("source", "expected", "exit_code", "extra"),
    [
        ("def test_ok(): pass", "| 1 | 0 | 0 | 0 |", 0, []),
        ("import pytest\ndef test_skip(): pytest.skip('OPENAI_API_KEY not set')", "credentials unavailable: 1", 0, []),
        (
            "import pytest\npytest.skip('SDK package not installed', allow_module_level=True)",
            "SDK/package unavailable: 1",
            5,
            [],
        ),
        ("def test_bad(): assert False", "| 0 | 1 | 0 | 0 |", 1, []),
        ("raise RuntimeError('collection broke')", "| 0 | 0 | 1 | 0 |", 2, []),
        ("# empty module", "No test outcomes recorded", 5, []),
        ("import pytest\n@pytest.mark.xfail\ndef test_known(): assert False", "expected failure: 1", 0, []),
        (
            "import pytest\ndef test_ok(): pass\ndef test_skip(): pytest.skip('unsupported streaming')",
            "| 1 | 0 | 0 | 1 |",
            0,
            ["-p", "xdist.plugin", "-n", "2"],
        ),
    ],
)
def test_real_pytest_reports(tmp_path: Path, source, expected, exit_code, extra):
    report = tmp_path / "provider.xml"
    run = run_pytest(tmp_path, source, f"--junitxml={report}", *extra)
    assert run.returncode == exit_code, run.stdout + run.stderr
    assert expected in summarize(report)


@pytest.mark.parametrize(
    ("cases", "expected"), [("smoke", "No runnable cases"), ("", "Configured live cases skipped at runtime")]
)
def test_workers_cannot_report_success_for_missing_contracts(tmp_path, cases, expected):
    source = """
import pytest
pytestmark = pytest.mark.llm(provider='google')
@pytest.mark.llm(contract='documented')
def test_smoke(): pass
@pytest.mark.llm(contract='factory')
def test_factory(asynchronous): pytest.skip('would hide an SDK error')
"""
    run = run_pytest(
        tmp_path,
        source,
        "-n",
        "2",
        "-k",
        cases,
        PYTEST_PLUGINS="tests.conftest,xdist.plugin",
        PYTHONPATH=str(SCRIPT.parents[1]),
        INSTRUCTOR_ENV="CI",
        INSTRUCTOR_LIVE_PROVIDER="google",
        GOOGLE_API_KEY="test",
        GOOGLE_GENAI_MODEL="test",
    )
    output = run.stdout + run.stderr
    assert run.returncode != 0 and expected in output, output


def test_absent_and_corrupt_reports_are_unknown(tmp_path: Path):
    report = tmp_path / "missing.xml"
    assert "counts are unknown" in summarize(report)
    report.write_text("<interrupted")
    assert "counts are unknown" in summarize(report)
    assert "| 0 |" not in summarize(report)
    report.write_text("<html/>")
    assert "counts are unknown" in summarize(report)


def test_ci_summary_hides_credentials_and_ignores_stale_reports(tmp_path, monkeypatch, capsys):
    from scripts.provider_test_evidence import main

    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--reports", str(tmp_path)])
    (tmp_path / "provider-evidence-retry.xml").write_text("<testsuite><testcase/></testsuite>")
    main()
    assert "counts are unknown" in summary.read_text()
    (tmp_path / "provider.xml").write_text(
        '<testsuite><testcase><failure message="private: Your credit balance is too low to access the Anthropic API."/></testcase></testsuite>'
    )
    main()
    content = summary.read_text()
    assert "| 0 | 1 | 0 | 0 |" in content and "Anthropic credit exhausted: 1" in content
    assert "private" not in content and content == capsys.readouterr().out
