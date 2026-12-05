from pathlib import Path
import ast

import pytest
from pytest_examples import find_examples


@pytest.fixture
def segmentation_helpers():
    path = Path("docs/examples/document_segmentation.md")
    examples = list(find_examples(path))
    models = {}
    exec(compile(ast.parse(examples[0].source), str(path), "exec"), models)
    helpers = []
    for example in examples:
        for node in ast.parse(example.source).body:
            if isinstance(node, ast.FunctionDef) and node.name == "get_sections_text":
                namespace = models.copy()
                tree = ast.Module(body=[node], type_ignores=[])
                exec(compile(tree, str(path), "exec"), namespace)
                helpers.append(namespace["get_sections_text"])
    assert len(helpers) == 2
    return models, helpers


@pytest.mark.parametrize("copy", [0, 1])
@pytest.mark.parametrize(
    "lines,ranges,expected",
    [
        (["only"], [(0, 0)], ["only"]),
        (["first", "second", "third"], [(0, 1), (2, 2)], ["first\nsecond", "third"]),
        (["first", "second", "last"], [(0, 2)], ["first\nsecond\nlast"]),
        (["first", "", "last"], [(0, 2)], ["first\n\nlast"]),
    ],
)
def test_section_end_line_is_included(
    segmentation_helpers, copy, lines, ranges, expected
):
    models, helpers = segmentation_helpers
    sections = [
        models["Section"](title=f"section {i}", start_index=start, end_index=end)
        for i, (start, end) in enumerate(ranges)
    ]
    document = models["StructuredDocument"](sections=sections)
    result = helpers[copy](document, dict(enumerate(lines)))
    assert [section["content"] for section in result] == expected
    assert [(section["start"], section["end"]) for section in result] == ranges
