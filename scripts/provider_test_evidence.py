"""Summarize pytest JUnit evidence without inferring live provider certification."""

from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import xml.etree.ElementTree as ET


_CREDIT = "Your credit balance is too low to access the Anthropic API."


def _skip_reason(skip: ET.Element) -> str:
    if skip.get("type") == "pytest.xfail":
        return "expected failure"
    reason = (skip.get("message", "") + (skip.text or "")).lower()
    for words, label in (
        (("api_key", "api key", "secret", "credential"), "credentials unavailable"),
        (("not configured",), "configuration unavailable"),
        (("--run-decisions-live",), "paid Decisions not enabled"),
        (
            ("not support", "unsupported", "not enabled"),
            "unsupported by test capability policy",
        ),
        (("not installed", "no module", "package"), "SDK/package unavailable"),
    ):
        if any(word in reason for word in words):
            return label
    return "other (see pytest -rs logs)"


def summarize(report: Path) -> str:
    unknown = "No usable JUnit report. Execution and counts are unknown.\n"
    try:
        root = ET.parse(report).getroot()
    except (ET.ParseError, OSError):
        return unknown
    if root.tag not in {"testsuites", "testsuite"}:
        return unknown
    counts: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    for case in root.iter("testcase"):
        if case.find("error") is not None:
            counts["errors"] += 1
        elif (failure := case.find("failure")) is not None:
            counts["failed"] += 1
            if _CREDIT in failure.get("message", ""):
                reasons["Anthropic credit exhausted"] += 1
        elif (skip := case.find("skipped")) is not None:
            counts["skipped"] += 1
            reasons[_skip_reason(skip)] += 1
        else:
            counts["passed"] += 1
    if not counts:
        return "No test outcomes recorded. Provider behavior is unverified.\n"
    columns = ("passed", "failed", "errors", "skipped")
    lines = [
        "## Provider test outcomes\n",
        "Each test can make several API calls.\n",
        "| Passed | Failed | Errors | Skipped |",
        "| ---: | ---: | ---: | ---: |",
        "| " + " | ".join(str(counts[key]) for key in columns) + " |",
    ]
    if not counts["passed"]:
        lines.append("\nNo passing tests recorded.")
    for reason, count in sorted(reasons.items()):
        lines.append(f"\n- {reason}: {count}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    output = summarize(parser.parse_args().reports / "provider.xml")
    print(output)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a", encoding="utf-8") as stream:
            stream.write(output + "\n")


if __name__ == "__main__":
    main()
