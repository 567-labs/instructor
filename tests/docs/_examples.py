"""Discover documentation examples in a stable order across pytest workers."""

from pathlib import Path

from pytest_examples import CodeExample, EvalExample, find_examples

# Unlisted files belong to the core group. Excluded examples are never collected.
GROUPS = {
    "concepts": {
        "operations": ["caching.md", "error_handling.md", "prompt_caching.md", "raw_response.md", "retrying.md"],
        "providers": ["from_provider.md", "migration.md", "mode-migration.md", "patching.md", "usage.md"],
        "advanced": [
            "batch.md",
            "hooks.md",
            "multimodal.md",
            "reask_validation.md",
            "semantic_validation.md",
            "templating.md",
        ],
    },
    "examples": {
        "excluded": ["local_classification.md", "ollama.md", "watsonx.md"],
        "batch": ["batch_classification_langsmith.md", "batch_in_memory.md", "batch_job_oai.md"],
        "multimodal": [
            "audio_extraction.md",
            "extract_slides.md",
            "extracting_receipts.md",
            "image_to_ad_copy.md",
            "multi_modal_gemini.md",
            "tables_from_vision.md",
            "youtube_clips.md",
        ],
        "providers": ["groq.md", "mistral.md", "open_source.md"],
        "integrations": ["search.md", "tracing_with_langfuse.md"],
    },
}


def collect_examples(section: str, group: str | None = None) -> list[CodeExample]:
    root = Path("docs", section)
    groups = GROUPS[section]
    if group is None:
        reserved = {name for names in groups.values() for name in names}
        paths = [path for path in root.glob("*.md") if path.name not in reserved]
    else:
        paths = [root / name for name in groups[group]]
    return [example for path in sorted(paths) for example in find_examples(path)]


def format_or_lint(example: CodeExample, evaluator: EvalExample) -> None:
    if evaluator.update_examples:
        evaluator.format(example)
    else:
        evaluator.lint(example)


def check_example(example: CodeExample, evaluator: EvalExample, *, run: bool = False) -> None:
    format_or_lint(example, evaluator)
    if evaluator.update_examples:
        evaluator.run_print_update(example)
    elif run:
        evaluator.run(example)
