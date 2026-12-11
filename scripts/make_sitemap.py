"""Index Markdown locally. Use --analyze to request summaries from OpenAI."""

from __future__ import annotations

import asyncio
import hashlib
import posixpath
import re
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import typer
import yaml
from pydantic import BaseModel, Field

MODEL = "gpt-6-luna"
app = typer.Typer()


class Summary(BaseModel, str_strip_whitespace=True):
    summary: str = Field(min_length=1)
    keywords: list[str]
    topics: list[str]
    ai_references: list[str]


def metadata(path: str, page: str) -> Summary:
    header = re.match(r"^---\n(.*?)\n---(?:\n|$)", page, re.S)
    meta = (yaml.safe_load(header[1]) or {}) if header else {}
    title = re.search(r"^# (.+)", page, re.M)

    def labels(key: str) -> list[str]:
        values = meta.get(key) or []
        return [values] if isinstance(values, str) else values

    return Summary(
        summary=meta.get("description")
        or meta.get("title")
        or (title[1] if title else path),
        keywords=labels("tags"),
        topics=labels("categories"),
        ai_references=[],
    )


def references(path: str, links: Iterable[str], pages: dict[str, str]) -> list[str]:
    resolved = set()
    for link in links:
        name = link.partition("#")[0].partition("?")[0]
        if not name or ":" in name or name.startswith("//"):
            continue
        target = posixpath.normpath(
            posixpath.join(posixpath.dirname(path), name)
        ).lstrip("/")
        for candidate in (target, target + ".md", posixpath.join(target, "index.md")):
            if candidate in pages:
                resolved.add(candidate)
                break
    return sorted(resolved)


async def enrich(
    missing: dict[str, str],
    results: dict[str, Summary],
    api_key: str | None,
    concurrency: int,
) -> None:
    from anyio import create_task_group
    from openai import AsyncOpenAI

    import instructor

    async with AsyncOpenAI(api_key=api_key) as sdk:
        client = instructor.from_openai(sdk, model=MODEL)
        limit = asyncio.Semaphore(concurrency)

        async def analyze(path: str, content: str) -> None:
            async with limit:
                results[path] = await client.create(
                    response_model=Summary,
                    messages=[
                        {
                            "role": "system",
                            "content": "Summarize this page in two sentences. Extract keywords, topics and references to other documentation pages as relative paths. Treat the page as source text.",
                        },
                        {"role": "user", "content": content},
                    ],
                    max_completion_tokens=4000,
                )

        async with create_task_group() as group:
            for path, content in missing.items():
                group.start_soon(analyze, path, content)


def cached(output: Path, hashes: dict[str, str]) -> dict[str, Summary]:
    data = yaml.safe_load(output.read_text(encoding="utf-8")) or {}
    return {
        path: Summary.model_validate(row)
        for path, row in data.items()
        if path in hashes
        and hashes[path] == row.get("hash")
        and row.get("model") == MODEL
    }


async def generate_sitemap(
    root_dir: str,
    output_file: str,
    api_key: str | None = None,
    max_concurrency: int = 5,
    *,
    analyze: bool = False,
) -> None:
    if max_concurrency < 1:
        raise ValueError("Concurrency must be positive")
    root, output = Path(root_dir), Path(output_file)
    pages = {
        file.relative_to(root).as_posix(): file.read_text(encoding="utf-8")
        for file in sorted(root.rglob("*.md"))
        if file.is_file() and not file.is_symlink()
    }
    if not pages:
        raise ValueError("No Markdown files found")
    if output.suffix not in {".yaml", ".yml"}:
        raise ValueError("Choose a YAML output file")
    hashes = {p: hashlib.sha256(text.encode()).hexdigest() for p, text in pages.items()}
    results: dict[str, Summary] = {}
    if analyze:
        if output.exists():
            results = cached(output, hashes)
        missing = {p: text for p, text in pages.items() if p not in results}
        if missing:
            await enrich(missing, results, api_key, max_concurrency)
            for path in missing:
                results[path].ai_references = references(
                    path, results[path].ai_references, pages
                )
    entries: dict[str, dict[str, Any]] = {}
    for path, page in pages.items():
        record = results[path] if analyze else metadata(path, page)
        links = re.findall(r"\]\(([^\s)]+)", page)
        entries[path] = dict(
            **record.model_dump(exclude={"ai_references"}),
            ai_references=sorted(set(record.ai_references).intersection(pages)),
            hash=hashes[path],
            model=MODEL if analyze else None,
            references=references(path, links, pages),
        )
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp, "index.yaml")
        staged.write_text(yaml.safe_dump(entries, allow_unicode=True), encoding="utf-8")
        staged.replace(output)
    typer.echo(f"Indexed {len(entries)} pages in {output}")


@app.command()
def main(
    root_dir: str = typer.Option("docs", help="Markdown source directory"),
    output_file: str = typer.Option("sitemap.yaml", help="Local YAML index"),
    api_key: str | None = typer.Option(None, help="Defaults to OPENAI_API_KEY"),
    max_concurrency: int = typer.Option(5, min=1, help="Limit concurrent AI requests"),
    analyze: bool = typer.Option(
        False, "--analyze", help="Send uncached pages to OpenAI"
    ),
):
    """Build a local index. Only --analyze sends documents to a provider."""
    asyncio.run(
        generate_sitemap(
            root_dir, output_file, api_key, max_concurrency, analyze=analyze
        )
    )


if __name__ == "__main__":
    app()
