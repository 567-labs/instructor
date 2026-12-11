"""Check static provider exports and documentation. Use --write to refresh them."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

from instructor.v2.core.mode import DEPRECATED_TO_CORE
from instructor.v2.core.openai_endpoints import OPENAI_ENDPOINTS, _PROTOCOLS
from instructor.v2.core.provider_specs import PROVIDER_SPECS, PUBLIC_FACTORY_ATTRS
from instructor.v2.providers.claude import _CHOICES

ROOT = Path(__file__).resolve().parents[1]


def names(items: Iterable[str]) -> str:
    return ", ".join(f"`{name}`" for name in sorted(items))


def groups(pairs: Iterable[tuple[str, str]]) -> list[str]:
    rows: dict[str, list[str]] = defaultdict(list)
    for name, category in pairs:
        rows[category].append(name)
    return sorted(f"| {names(keys)} | {category} |" for category, keys in rows.items())


def model_rows(rules: Mapping[str, str], **titles: str) -> list[str]:
    if set(rules.values()) != titles.keys():
        raise ValueError(
            f"Unmatched model rules and guide headings: {set(rules.values()) ^ titles.keys()}"
        )
    return [
        f"| {title} | {names(model for model, value in rules.items() if value == rule)} |"
        for rule, title in titles.items()
    ]


def blocks() -> Iterable[tuple[str, str, list[str]]]:
    factories = [
        f"from {module} import {name} as {name}"
        for module, name in sorted(PUBLIC_FACTORY_ATTRS.values())
    ]
    gateways = [
        f"from_{p.value} = _gateway_factory(Provider.{p.name})"
        for p in OPENAI_ENDPOINTS
    ]
    yield "instructor/v2/providers/openai/client.py", "gateways", gateways
    yield "instructor/_types/factories.pyi", "factories", factories

    aliases = groups(
        (old.name, names([core.name])) for old, core in DEPRECATED_TO_CORE.items()
    )
    modes = groups(
        (alias, names(m.name for m in spec.supported_modes))
        for spec in PROVIDER_SPECS.values()
        if spec.supported_modes
        for alias in spec.aliases
    )
    openai = model_rows(
        _PROTOCOLS,
        chat_none="Chat with compatible reasoning",
        responses="Responses with structured text",
        responses_function="Responses with a function",
    )
    anthropic = model_rows(_CHOICES, tool="Named tool", auto="Automatic")
    guide = "integrations/model-selection"
    for file, section, header, rows in (
        ("concepts/mode-migration", "aliases", "Older names | Core mode", aliases),
        ("modes-comparison", "modes", "Provider prefixes | Registered modes", modes),
        (guide, "openai", "Default for extraction | Model IDs", openai),
        (guide, "anthropic", "Default tool choice | Model IDs", anthropic),
    ):
        yield f"docs/{file}.md", section, [f"| {header} |", "| --- | --- |", *rows]


def changes(root: Path = ROOT) -> dict[Path, str]:
    result: dict[Path, str] = {}
    for file, section, lines in blocks():
        path = root / file
        src = result.get(path) or path.read_text(encoding="utf-8")
        marker = "<!-- {} -->" if path.suffix == ".md" else "# {}"
        start = marker.format(f"BEGIN generated {section}")
        end = marker.format(f"END generated {section}")
        before, _, suffix = src.partition(start)
        previous, closing, after = suffix.partition(end)
        if (
            not closing
            or src.count(start) != 1
            or src.count(end) != 1
            or "BEGIN generated " in previous
        ):
            raise ValueError(f"Check the {section} markers in {file}")
        padding = "\n\n" if path.suffix == ".md" else "\n"
        updated = before + padding.join((start, "\n".join(lines), end)) + after
        if updated != src:
            result[path] = updated
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Update the marked blocks in place."
    )
    args = parser.parse_args()
    stale = changes()
    for path, data in stale.items():
        print(path.relative_to(ROOT))
        if args.write:
            path.write_text(data, encoding="utf-8")
    if stale and not args.write:
        raise SystemExit(
            "Run python -m scripts.provider_reference --write to refresh these files."
        )


if __name__ == "__main__":
    main()
