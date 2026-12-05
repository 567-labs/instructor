from pathlib import Path
import ast

import pytest
from pytest_examples import find_examples


@pytest.fixture
def scrubbing_models():
    doc = Path("docs/examples/pii.md")
    script = Path("examples/extracting-pii/run.py")
    sources = [example.source for example in find_examples(doc)] + [script.read_text()]
    models = []
    for source in sources:
        if "def scrub_data" not in source:
            continue
        tree = ast.parse(source)
        # Load the real models without initializing an API client or making requests.
        tree.body = [
            node
            for node in tree.body
            if isinstance(node, ast.Import)
            and all(alias.name == "re" for alias in node.names)
            or isinstance(node, ast.ImportFrom)
            and node.module in {"typing", "pydantic"}
            or isinstance(node, ast.ClassDef)
            and node.name in {"Data", "PIIDataExtraction"}
        ]
        namespace = {}
        exec(compile(tree, "<PII example>", "exec"), namespace)
        models.append(namespace["PIIDataExtraction"])
    assert len(models) == 4
    return models


@pytest.mark.parametrize("copy", [0, 1, 2, 3])
@pytest.mark.parametrize(
    "values,content,expected",
    [
        (
            [("name", "Jane"), ("full_name", "Jane Doe")],
            "Jane Doe met Jane.",
            "<full_name_1> met <name_0>.",
        ),
        ([("name", "Jane"), ("type", "name")], "Jane name", "<name_0> <type_1>"),
        (
            [("email", "a.b+tag@example.test")],
            "a.b+tag@example.test axb+tag@example.test",
            "<email_0> axb+tag@example.test",
        ),
        ([("name", "")], "ordinary text", "ordinary text"),
        ([], "ordinary text", "ordinary text"),
        ([("name", "Jane")], "Jane met Jane", "<name_0> met <name_0>"),
        ([("name", "Jane"), ("other", "Jane")], "Jane", "<name_0>"),
        (
            [("name", "小王"), ("full_name", "小王同学")],
            "小王同学和小王",
            "<full_name_1>和<name_0>",
        ),
    ],
)
def test_scrubbing_replaces_only_original_values(
    scrubbing_models, copy, values, content, expected
):
    extraction = scrubbing_models[copy](
        private_data=[
            {"index": i, "data_type": kind, "pii_value": value}
            for i, (kind, value) in enumerate(values)
        ]
    )
    assert extraction.scrub_data(content) == expected
