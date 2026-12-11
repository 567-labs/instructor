"""Discover Python blocks once. Formatting never calls a provider."""

import ast
from itertools import groupby
from pathlib import Path

import pytest
from pytest_examples import CodeExample, EvalExample, find_examples

# A new guide gets offline checks automatically. Live execution requires explicit opt-in.
LIVE_CONCEPTS = {
    Path("docs/concepts", f"{name}.md")
    for name in (
        "citation decisions dictionary_operations enums fastapi fields iterable lists logging maybe models "
        "parallel partial philosophy prompting typeddicts types unions validation"
    ).split()
}
EXAMPLES = sorted(find_examples("README.md", "README.zh.md", "docs"), key=lambda block: (block.path, block.start_line))


def test_guide_imports() -> None:
    # Later snippets often reuse a model or client imported earlier on the page.
    common = set(
        "List Set Tuple Dict Optional Union Sequence Literal Annotated Type TypedDict Field BaseModel "
        "OpenAI AsyncOpenAI Anthropic AsyncAnthropic Instructor instructor".split()
    )
    for path, blocks in groupby(EXAMPLES, key=lambda block: block.path):
        if "blog" in path.parts:
            continue
        nodes = [node for block in blocks for node in ast.walk(ast.parse(block.source))]
        imports = {node.asname or node.name.partition(".")[0] for node in nodes if isinstance(node, ast.alias)}
        names = {node.id for node in nodes if isinstance(node, ast.Name)} & common
        assert names <= imports, f"{path} uses {sorted(names - imports)} without an import"


@pytest.mark.parametrize("example", EXAMPLES, ids=str)
def test_documented_python(example: CodeExample, eval_example: EvalExample, pytestconfig: pytest.Config) -> None:
    # Preserve the syntax of dated posts while checking the active guides against our minimum version.
    if "blog" not in example.path.parts:
        eval_example.set_config(target_version="py310")
    ast.parse(example.source, filename=str(example), feature_version=(3, 10))
    if eval_example.update_examples:
        eval_example.format(example)
    else:
        eval_example.lint(example)
    if example.path in LIVE_CONCEPTS and pytestconfig.getoption("run_doc_examples"):
        if eval_example.update_examples:
            eval_example.run_print_update(example)
        else:
            eval_example.run(example)
