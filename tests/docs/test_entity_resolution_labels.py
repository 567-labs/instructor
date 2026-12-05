from pathlib import Path
import ast
import xml.etree.ElementTree as ET

import pytest
from pytest_examples import find_examples


@pytest.fixture
def entity_label_helpers():
    doc = Path("docs/examples/entity_resolution.md")
    script = Path("examples/resolving-complex-entities/run.py")
    sources = [example.source for example in find_examples(doc)] + [script.read_text()]
    helpers = []
    for source in sources:
        if "def generate_html_label" not in source:
            continue
        tree = ast.parse(source)
        # Load the real models and formatter without initializing an API client.
        tree.body = [
            node
            for node in tree.body
            if isinstance(node, ast.ImportFrom)
            and node.module in {"typing", "pydantic", "html"}
            or isinstance(node, ast.ClassDef)
            and node.name in {"Property", "Entity", "DocumentExtraction"}
            or isinstance(node, ast.FunctionDef)
            and node.name == "generate_html_label"
        ]
        namespace = {}
        exec(compile(tree, "<entity example>", "exec"), namespace)
        helpers.append(namespace)
    assert len(helpers) == 3
    return helpers


@pytest.mark.parametrize("copy", [0, 1, 2])
@pytest.mark.parametrize(
    "title,key,value",
    [
        ("R&D <Europe>", "Rate & cap", "x < 5 & y > 2"),
        ("Plain company", "Name", "Plain value"),
        ("组织 & 合同", "<limit>", "\"quoted\" & 'single'"),
    ],
)
def test_extracted_text_is_preserved_in_html_labels(
    entity_label_helpers, copy, title, key, value
):
    namespace = entity_label_helpers[copy]
    entity = namespace["Entity"](
        id=1,
        entity_title=title,
        subquote_string=[],
        dependencies=[],
        properties=[
            namespace["Property"](key=key, value=value, resolved_absolute_value=value)
        ],
    )
    label = namespace["generate_html_label"](entity)
    table = ET.fromstring(label.strip()[1:-1])
    assert ["".join(cell.itertext()) for cell in table.iter("td")] == [
        title,
        key,
        value,
    ]
