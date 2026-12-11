"""Compare typed and legacy batch parsing against Pydantic's root-model semantics."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import example, given, settings, strategies as st
from pydantic import BaseModel, RootModel

from instructor.batch import BatchError, BatchJob, BatchProcessor, BatchSuccess
from tests.coverage._batch import blocks, chat

pytestmark = pytest.mark.unit


class Document(BaseModel):
    root: str
    label: str = "document"


class DefaultDocument(Document):
    root: str = "untitled"


def record(provider: str, payload: Any, *, truncated: bool = False) -> dict[str, Any]:
    if provider != "anthropic":
        row = chat(content=json.dumps(payload))
        row["response"]["body"]["choices"][0]["finish_reason"] = "length" if truncated else "stop"
    else:
        item = (
            {"type": "tool_use", "input": payload}
            if isinstance(payload, dict)
            else {"type": "text", "text": json.dumps(payload)}
        )
        row = blocks(item)
        row["result"]["type"] = "succeeded"
        row["result"]["message"]["stop_reason"] = "max_tokens" if truncated else "tool_use"
    return dict(custom_id="doc", **row)


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("model", [Document, RootModel[Document], DefaultDocument, RootModel[DefaultDocument]])
@settings(max_examples=20)
@example(valid={"root": "Ada"}, invalid=17)
@example(valid={"root": "Ada"}, invalid=None)
@given(
    valid=st.fixed_dictionaries({"root": st.text()}, optional={"label": st.text()}),
    invalid=st.one_of(
        st.text(), st.integers(), st.lists(st.integers()), st.fixed_dictionaries({"root": st.integers()})
    ),
)
def test_both_apis_validate_whole_objects_and_preserve_failures(provider, model, valid, invalid):
    """128cf447, 3ce4086c, 7962b7ae. A 'root' key is data. Token limits override valid data."""
    good = {} if model in (DefaultDocument, RootModel[DefaultDocument]) else valid
    rows = [record(provider, invalid), record(provider, valid, truncated=True), record(provider, good)]
    content = "\n".join(map(json.dumps, rows))
    expected = model.model_validate(good)
    bad, short, ok = BatchProcessor(f"{provider}/model", model).parse_results(content)
    assert isinstance(bad, BatchError) and bad.custom_id == "doc" and bad.error_type == "parsing_error"
    assert bad.raw_data == (invalid if isinstance(invalid, dict) else rows[0])
    assert isinstance(short, BatchError) and short.error_type == "incomplete_output" and short.raw_data == rows[1]
    assert ok == BatchSuccess(custom_id="doc", result=expected)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "results.jsonl"
        path.write_text(content, encoding="utf-8")
        assert (
            BatchJob.parse_from_file(str(path), model)
            == BatchJob.parse_from_string(content, model)
            == ([expected], rows[:2])
        )


@pytest.mark.parametrize("missing", [{}, {"input": None}])
def test_absent_tool_data_never_validates_as_an_empty_object(missing):
    row = record("anthropic", {})
    row["result"]["message"]["content"] = [{"type": "tool_use", **missing}]
    content = json.dumps(row)
    model = RootModel[DefaultDocument | None]
    (bad,) = BatchProcessor("anthropic/model", model).parse_results(content)
    assert isinstance(bad, BatchError) and bad.custom_id == "doc" and bad.raw_data == row
    assert BatchJob.parse_from_string(content, model) == ([], [row])


@pytest.mark.parametrize("provider", ["openai", "mistral", "anthropic"])
@example(value=None)
@given(value=st.integers() | st.none())
def test_nullable_root_distinguishes_a_json_value_from_missing_content(provider, value):
    """#3217. An explicit JSON null reaches validation even when missing content fails."""
    model = RootModel[int | None]
    missing = blocks({"type": "text"}) if provider == "anthropic" else chat()
    if provider == "anthropic":
        missing["result"]["type"] = "succeeded"
    content = "\n".join(map(json.dumps, [record(provider, value), missing]))
    expected = model(value)
    parsed, error = BatchProcessor(f"{provider}/local", model).parse_results(content)
    assert parsed == BatchSuccess(custom_id="doc", result=expected)
    assert isinstance(error, BatchError) and error.raw_data == missing
    assert BatchJob.parse_from_string(content, model) == ([expected], [missing])


@example(space="", value=None)
@given(space=st.text(alphabet=" \t\r\n"), value=st.integers() | st.none())
def test_blank_batch_text_defers_to_the_declared_tool(space, value):
    """#3213. Blank content cannot hide a valid tool argument, including JSON null."""
    model = RootModel[int | None]
    tool = {"function": {"name": model.__name__, "arguments": json.dumps(value)}}
    missing = [chat(content=space)]
    for fields in ({}, {"arguments": None}):
        missing.append(chat(content=space, tool_calls=[{"function": {"name": model.__name__, **fields}}]))
    rows = [chat(content=space, tool_calls=[tool]), *missing, chat(content="0", tool_calls=[tool])]
    assert BatchJob.parse_from_string("\n".join(map(json.dumps, rows)), model) == ([model(value), model(0)], missing)
