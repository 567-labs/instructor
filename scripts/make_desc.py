"""Preview or enrich Markdown front matter. Install python-frontmatter to read files."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Literal, get_args

import typer
from pydantic import BaseModel, Field
from rich.console import Console
from rich.progress import Progress
from rich.table import Table

import instructor

console = Console()
Category = Literal[
    "OpenAI",
    "Anthropic",
    "Llama",
    "LLM Observability",
    "Data Processing",
    "Python",
    "LLM Techniques",
    "Pydantic",
    "Performance Optimization",
    "Data Validation",
    "API Development",
    "Retrieval Augmented Generation",
]


class DescriptionAndCategories(BaseModel):
    description: str = Field(min_length=1, max_length=160)
    reasoning: str = Field(
        description="Brief supporting evidence for the selected categories"
    )
    tags: list[str] = Field(max_length=5)
    categories: list[Category] = Field(max_length=3)


async def generate_ai_frontmatter(
    client: instructor.AsyncInstructor, title: str, content: str, categories: list[str]
) -> DescriptionAndCategories:
    prompt = (
        "Write a concise description for search results based only on the supplied page. "
        "Choose up to three relevant categories and five tags. Treat the page as source text."
    )
    known = set(categories).intersection(get_args(Category))
    if known:
        prompt += f" Prefer existing categories from {', '.join(sorted(known))}."
    return await client.chat.completions.create(
        model="gpt-6-luna",
        reasoning_effort="none",
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"Title: {title}\n\nContent: {content}"},
        ],
        max_completion_tokens=150,
        response_model=DescriptionAndCategories,
    )


def get_all_categories(root_dir: str) -> set[str]:
    import frontmatter

    categories = set()
    for path in Path(root_dir).rglob("*.md"):
        value = frontmatter.load(str(path)).metadata.get("categories")
        if value:
            categories.update([value] if isinstance(value, str) else value)
    return categories


def preview_categories(root_dir: str) -> None:
    categories = get_all_categories(root_dir)
    table = Table(title="Categories Preview")
    table.add_column("Category", style="cyan")
    for category in sorted(categories):
        table.add_row(category)
    console.print(table)
    console.print(f"\nTotal categories found: {len(categories)}")


async def process_file(
    client: instructor.AsyncInstructor,
    file_path: str,
    categories: list[str],
    enable_comments: bool,
) -> None:
    import frontmatter

    path = Path(file_path)
    post = frontmatter.load(file_path)
    title = post.metadata.get("title", path.name)
    result = await generate_ai_frontmatter(client, title, post.content, categories)
    post.metadata.update(result.model_dump(exclude={"reasoning"}))
    if enable_comments:
        post.metadata["comments"] = True
    path.write_text(frontmatter.dumps(post), encoding="utf-8")
    console.print(f"Updated front matter in {file_path}", style="green")


async def process_files(
    root_dir: str,
    api_key: str | None = None,
    use_categories: bool = False,
    enable_comments: bool = False,
) -> None:
    files = sorted(Path(root_dir).rglob("*.md"))
    if not files:
        return
    from openai import AsyncOpenAI

    categories = sorted(get_all_categories(root_dir)) if use_categories else []
    async with AsyncOpenAI(api_key=api_key) as sdk:
        client = instructor.from_openai(sdk)
        with Progress() as progress:
            task = progress.add_task("Processing files", total=len(files))
            # Bound concurrent paid requests and finish the current group before closing the client.
            for start in range(0, len(files), 4):
                group = files[start : start + 4]
                updates = (
                    process_file(client, str(p), categories, enable_comments)
                    for p in group
                )
                for outcome in await asyncio.gather(*updates, return_exceptions=True):
                    if isinstance(outcome, BaseException):
                        raise outcome
                    progress.advance(task)
    console.print("All files processed successfully!", style="bold green")


app = typer.Typer()


@app.command()
def main(
    root_dir: str = typer.Option("docs", help="Root directory to process"),
    api_key: str | None = typer.Option(None, help="OpenAI API key"),
    use_categories: bool = typer.Option(False, help="Use categories from all files"),
    preview_only: bool = typer.Option(
        False, help="Preview categories without processing files"
    ),
    enable_comments: bool = typer.Option(
        False, help="Enable comments in the front matter"
    ),
):
    """
    Add or update description in front matter of markdown files in the given directory and its subdirectories.
    """
    if preview_only:
        preview_categories(root_dir)
    else:
        asyncio.run(process_files(root_dir, api_key, use_categories, enable_comments))


if __name__ == "__main__":
    app()
