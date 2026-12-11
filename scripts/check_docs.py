"""Read-only checks for Markdown sources. MkDocs validates the rendered anchors."""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import unquote, urlsplit

_FRONT = re.compile(r"^---[ \t]*\n(.*?)\n---[ \t]*(?:\n|$)", re.S)
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)")
_LINK = re.compile(r"\[[^\]]*\]\(<?([^\s)>]+)>?(?:\s+[^)]*)?\)")
_HEADING = re.compile(r"^(#{1,6})\s+(.+)$")


def _lines(source: str) -> Iterator[tuple[int, str]]:
    """Exclude front matter and fenced examples without losing source line numbers."""
    start = _FRONT.match(source)
    begin = start.end() if start else 0
    fence = ""
    for n, line in enumerate(
        source[begin:].splitlines(), source.count("\n", 0, begin) + 1
    ):
        if marker := _FENCE.match(line):
            if not fence:
                fence = marker[1]
            elif marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
        elif not fence:
            yield n, line


def _links(source: str, file: Path, docs: Path, seen: set[Path]) -> Iterator[str]:
    for n, line in _lines(source):
        for url in _LINK.findall(line):
            loc = urlsplit(url)
            if loc.scheme or loc.netloc or not loc.path:
                continue
            root = docs if loc.path.startswith("/") else file.parent
            target = (root / unquote(loc.path.lstrip("/"))).resolve()
            if target.is_dir():
                target /= "index.md"
            if target.is_file():
                seen.add(target)
            else:
                yield f"Line {n}: {url}"


def _headings(source: str) -> Iterator[str]:
    previous = titles = 0
    for n, line in _lines(source):
        if heading := _HEADING.match(line):
            level = len(heading[1])
            if previous and level > previous + 1:
                yield f"Line {n}: H{previous} to H{level}"
            if level == 1:
                titles += 1
                if titles > 1:
                    yield f"Line {n}: Multiple H1 headings"
            previous = level
    if not titles:
        yield "Missing H1 heading"


def _metadata(
    source: str, file: Path, values: dict[tuple[str, str], list[Path]], lengths: bool
) -> Iterator[str]:
    import yaml

    front = _FRONT.match(source)
    if not front:
        yield "Missing front matter"
        return
    try:
        meta = yaml.safe_load(front[1])
    except yaml.YAMLError:
        yield "Invalid YAML front matter"
        return
    for key, low, high in (("title", 50, 60), ("description", 150, 160)):
        text = meta.get(key) if isinstance(meta, dict) else None
        if key == "title" and not text:
            text = next(
                (line[2:] for _, line in _lines(source) if line.startswith("# ")), None
            )
        if not isinstance(text, str) or not text.strip():
            yield f"Missing {key}"
            continue
        values[key, text.strip()].append(file)
        if lengths and not low <= len(text.strip()) <= high:
            yield f"{key.title()} length outside suggested range of {low}–{high}"


def _duplicates(values: dict[tuple[str, str], list[Path]]) -> Iterator[Path]:
    for (key, text), files in sorted(values.items()):
        if len(files) > 1:
            print(f"Duplicate {key} {text!r} in {', '.join(map(str, files))}")
            yield from files


def main(check: str | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    if check is None:
        parser.add_argument("check", choices=["links", "headings", "metadata"])
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    parser.add_argument("--file", type=Path)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--find-orphans", action="store_true")
    parser.add_argument("--check-duplicates", action="store_true")
    parser.add_argument(
        "--lengths",
        default=check == "metadata",
        action="store_true",
        help="Include suggested metadata lengths",
    )
    parser.add_argument(
        "--strict", action="store_true", help="Exit with an error on findings"
    )
    args = parser.parse_args()
    args.check = check or args.check
    files = [args.file] if args.file else sorted(args.docs_dir.rglob("*.md"))
    if not files:
        parser.error(f"No Markdown files under {args.docs_dir}")
    counts = _scan(args, files)
    print(f"Total files checked: {len(files)}")
    if args.check == "links":
        print(
            f"Files with broken links: {len(counts)}\nTotal broken links: {counts.total()}"
        )
    else:
        print(f"Files with issues: {len(counts)}\nTotal issues: {counts.total()}")
    if args.strict and counts:
        raise SystemExit(1)


def _scan(args: argparse.Namespace, files: list[Path]) -> Counter[Path]:
    seen: set[Path] = set()
    values: dict[tuple[str, str], list[Path]] = defaultdict(list)
    counts: Counter[Path] = Counter()
    for file in files:
        source = file.read_text(encoding="utf-8")
        if args.check == "links":
            issues = _links(source, file, args.docs_dir, seen)
        elif args.check == "headings":
            issues = _headings(source)
        else:
            issues = _metadata(source, file, values, args.lengths)
        for issue in issues:
            counts[file] += 1
            if not args.summary:
                print(file, issue)
    if args.find_orphans and args.check == "links":
        special = {"index.md", "AGENT.md", "repository-overview.md"}
        for file in files:
            if file.name not in special and file.resolve() not in seen:
                print("No incoming link", file)
    if args.check_duplicates:
        counts.update(_duplicates(values))
    return counts


if __name__ == "__main__":
    main()
