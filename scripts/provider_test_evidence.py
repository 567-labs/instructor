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


def outcomes(report: Path) -> tuple[Counter[str], Counter[str]] | None:
    try:
        root = ET.parse(report).getroot()
    except (ET.ParseError, OSError):
        return None
    if root.tag not in {"testsuites", "testsuite"}:
        return None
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
    return counts, reasons


def credit_only(report: Path) -> bool:
    """Suppress a redundant retry only when every failure has the same billing error."""
    if (result := outcomes(report)) is None:
        return False
    counts, reasons = result
    return (
        not counts["errors"]
        and 0 < counts["failed"] == reasons["Anthropic credit exhausted"]
    )


def summarize(report: Path) -> str:
    heading = f"### {report.stem}\n\n"
    if (result := outcomes(report)) is None:
        return heading + "No usable JUnit report. Execution and counts are unknown.\n"
    counts, reasons = result
    lines = [
        heading,
        "| Passed | Failed | Errors | Skipped |",
        "| ---: | ---: | ---: | ---: |",
    ]
    lines.append(
        "| "
        + " | ".join(
            str(counts[key]) for key in ("passed", "failed", "errors", "skipped")
        )
        + " |"
    )
    if not counts:
        lines.append("\nNo test outcomes recorded; this is not provider validation.")
    elif counts["passed"] == 0:
        lines.append("\nNo passing tests recorded; this is not provider validation.")
    for reason, count in sorted(reasons.items()):
        lines.append(f"\n- {reason}: {count}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument(
        "--requirements",
        nargs="*",
        default=os.environ.get("PROVIDER_TEST_REQUIREMENTS", "").split(),
    )
    parser.add_argument("--credit-only", action="store_true")
    args = parser.parse_args()
    initial = args.reports / "provider-evidence-initial.xml"
    if args.credit_only:
        raise SystemExit(0 if credit_only(initial) else 1)
    lines = [
        "## Provider test evidence\n",
        "Passing tests are evidence only for their selected cases, not provider certification. Counts are JUnit outcomes, not API calls. Initial and retry runs remain separate.\n",
    ]
    for key in args.requirements:
        flag = os.environ.get(f"HAS_{key}")
        present = flag == "true" if flag is not None else bool(os.environ.get(key))
        state = "present" if present else "missing"
        lines.append(f"- `{key}`: {state}")
    # Always represent the initial run, even when only a later report exists.
    reports = sorted({initial} | set(args.reports.glob("provider-evidence-*.xml")))
    lines.extend(summarize(report) for report in reports)
    output = "\n".join(lines)
    print(output)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a", encoding="utf-8") as stream:
            stream.write(output + "\n")


if __name__ == "__main__":
    main()
