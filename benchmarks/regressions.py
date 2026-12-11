"""Index explicit links between SDK history and generated regression tests."""

from __future__ import annotations

import argparse
import ast
import csv
import re
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIX = re.compile(
    r"\b(bugs?|(?:bug|hot)?fix(?:ed|es)?|regression|crash|incorrect|avoid|prevent|restore|preserve|handle|errors?)\b",
    re.I,
)
REFERENCE = re.compile(r"\b[0-9a-f]{8}\b")


def properties() -> Iterator[tuple[str, set[str]]]:
    """Use the pytest node ID and require an explicit commit in the function's docstring."""
    for path in sorted((ROOT / "tests").rglob("test_*.py")):
        module = ast.parse(path.read_text(encoding="utf-8"))
        nodes = [(path.relative_to(ROOT).as_posix(), module.body)]
        while nodes:
            parent, body = nodes.pop()
            for node in body:
                if isinstance(node, ast.ClassDef):
                    nodes.append((f"{parent}::{node.name}", node.body))
                elif isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) and node.name.startswith("test_"):
                    if any(
                        isinstance(d, ast.Call)
                        and ast.unparse(d.func) in {"given", "hypothesis.given"}
                        for d in node.decorator_list
                    ):
                        yield (
                            f"{parent}::{node.name}",
                            set(REFERENCE.findall(ast.get_docstring(node) or "")),
                        )


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], encoding="utf-8")


def history(repo: Path, revision: str) -> Iterator[tuple[str, str, list[str]]]:
    if git(repo, "rev-parse", "--is-shallow-repository").strip() != "false":
        raise ValueError(
            "Supply a complete checkout or bare repository with --history."
        )
    base = git(
        repo, "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"
    ).strip()
    log = git(
        repo,
        "log",
        "--no-renames",
        "--no-merges",
        "--name-only",
        "--format=%x00%H%x09%s",
        base,
        "--",
    )
    for record in log.split("\0")[1:]:
        header, *paths = record.split("\n")
        files = [
            p
            for p in paths
            if p == "openai_function_call.py"
            or p.startswith(("openai_function_call/", "instructor/"))
            and p.endswith((".py", ".pyi"))
        ]
        if files:
            sha, title = header.split("\t", 1)
            yield sha, title, files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "base", help="Last commit to include, usually the rewrite's base"
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=ROOT,
        help="Repository with the complete history",
    )
    args = parser.parse_args()
    records = list(history(args.history, args.base))
    ids = Counter(sha[:8] for sha, _, _ in records)
    links = defaultdict(list)
    tests = dict(properties())
    for name, refs in tests.items():
        for ref in refs:
            if ids[ref] != 1:
                parser.error(
                    f"{ref} matches {ids[ref]} SDK commits, referenced in {name}"
                )
            links[ref].append(name)

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["commit", "subject", "fix_keyword", "properties", "sdk_files"])
    for sha, title, files in records:
        writer.writerow(
            [
                sha,
                title,
                bool(FIX.search(title)),
                " ".join(links.get(sha[:8], ())),
                " ".join(files),
            ]
        )
    print(
        f"{len(tests)} generated tests, {len(links)} of {len(records)} SDK commits explicitly linked",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
