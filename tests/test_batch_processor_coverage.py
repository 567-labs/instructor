"""Focused tests for the public batch processor API and result parsing."""

from __future__ import annotations

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import create_autospec

import pytest
from hypothesis import example, given, settings, strategies as st
from pydantic import BaseModel

import instructor.batch.processor as processor_module
from instructor import from_provider
from instructor.batch import BatchRequest, RequestBody
from instructor.batch.models import BatchError, BatchSuccess
from instructor.batch.processor import BatchProcessor
from instructor.batch.providers import BatchProvider
from instructor.v2.core.errors import ConfigurationError
from tests.coverage._batch import Person, blocks, chat, parse_legacy

pytestmark = pytest.mark.unit


class DefaultedResult(BaseModel):
    status: str = "ok"


def chat_result(custom_id: str, content: str) -> str:
    return json.dumps(dict(custom_id=custom_id, **chat(content=content)))


@given(st.text(min_size=1))
def test_batch_and_chat_share_the_model_name_grammar(model):
    """40fc8c8e. An empty provider or model is invalid on both entry points."""
    proc = BatchProcessor("openai/" + model, Person)
    assert (proc.provider_name, proc.model_name) == ("openai", model)
    for invalid in ("name", "openai/", "/" + model):
        with pytest.raises(ValueError, match='Model string must be in format "provider/model-name"'):
            BatchProcessor(invalid, Person)
        with pytest.raises(ConfigurationError, match="both parts non-empty"):
            from_provider(invalid)


PERSON_SCHEMA = dict(Person.model_json_schema(), additionalProperties=False)
JSON_FORMAT = {"type": "json_schema", "json_schema": {"name": "Person", "strict": True, "schema": PERSON_SCHEMA}}
TOOL = {"name": "extract_data", "description": "Extract data matching the Person schema", "input_schema": PERSON_SCHEMA}


@pytest.mark.parametrize("family", ["openai", "anthropic", "mistral"])
@settings(max_examples=24)
@example(texts=["Ada", "Bob"], temperature=None, custom=False)
@example(texts=['" }}\n{ "custom_id": "injected"', "Ada ☃\u2028"], temperature=0.1, custom=True)
@given(
    texts=st.lists(st.text(max_size=40), min_size=1, max_size=4),
    temperature=st.sampled_from([None, 0.0, 0.1, 0.3, 1.0]),
    custom=st.booleans(),
)
def test_bulk_rows_match_file_and_rewound_buffer_appends(family, texts, temperature, custom):
    """012d86e8, 7962b7ae, 3302ba80, d94ce1be. Typed rows round-trip through files and buffers."""
    body = RequestBody(model="local", messages=[], tools=None, tool_choice=None)
    assert body.temperature == 1.0
    assert RequestBody.model_validate(dict(body.model_dump(), temperature=temperature)).temperature == temperature
    if family == "mistral":
        pytest.importorskip("mistralai.extra")
    processor = BatchProcessor(family + "/test-model", Person)
    turns = [[{"role": "user", "content": text}] for text in texts]
    options: dict[str, Any] = dict(max_tokens=321, temperature=temperature)
    model = {"model": "test-model", **options}
    claude = {"tools": [TOOL], "tool_choice": {"type": "tool", "name": "extract_data"}, **model}
    if temperature is None:
        del claude["temperature"]
    post = {"method": "POST", "url": "/v1/chat/completions"}
    prefix, route, field, params = {
        "openai": (texts[0], post, "body", dict(model, response_format=JSON_FORMAT)),
        "anthropic": ("id_", {}, "params", claude),
        "mistral": (texts[0], {}, "body", dict(options, response_format=JSON_FORMAT)),
    }[family]
    prefix = prefix if custom else "request-"
    ids = [prefix + str(i) for i in range(len(turns))]
    rows = processor.create_batch_from_messages(iter(turns), custom_ids=ids if custom else None, **options)
    assert isinstance(rows, io.BytesIO)
    assert rows.tell() == 0
    expected = rows.read()
    records = list(map(json.loads, expected.splitlines()))
    memory = io.BytesIO()
    with TemporaryDirectory() as folder:
        path = Path(folder, "batch.jsonl")
        for ref, messages, row in zip(ids, turns, records, strict=True):
            request = BatchRequest(custom_id=ref, messages=messages, response_model=Person, **model)
            memory.seek(0)
            request.save_to_file(memory, family)
            request.save_to_file(str(path), family)
            assert row == getattr(request, f"to_{family}_format")()
            assert row == {"custom_id": ref, **route, field: {"messages": messages, **params}}
        assert memory.getvalue() == path.read_bytes() == expected
        path.write_bytes(b"replace me")
        assert processor.create_batch_from_messages(turns, str(path), custom_ids=ids, **options) == str(path)
        assert path.read_bytes() == expected


def test_new_file_and_buffer_report_row_count_and_use_defaults(capsys, tmp_path):
    for cls in (BatchSuccess, BatchRequest):
        assert "Config" not in vars(cls)
        assert cls.model_config["arbitrary_types_allowed"]
    proc = BatchProcessor("anthropic/test-model", Person)
    path = str(tmp_path / "new")
    assert proc.create_batch_from_messages([[]], path) == path
    buffer = proc.create_batch_from_messages([[]])
    assert isinstance(buffer, io.BytesIO)
    assert buffer.read() == Path(path).read_bytes()
    data = json.loads(buffer.getvalue())["params"]
    assert (data["temperature"], data["max_tokens"]) == (0.1, 1000)
    assert capsys.readouterr().out.splitlines() == [
        f"Created batch file {path} with 1 requests",
        "Created batch buffer with 1 requests",
    ]


@pytest.mark.parametrize("family", ["openai", "anthropic"])
def test_invalid_destinations_fail_before_upload(family, monkeypatch):
    monkeypatch.delenv(f"{family.upper()}_API_KEY", raising=False)
    request = BatchRequest(custom_id="a", messages=[], response_model=Person, model="test")
    invalid: Any = 32
    with pytest.raises(ValueError, match="Unsupported file_path_or_buffer"):
        request.save_to_file(invalid, family)
    with pytest.raises(ValueError, match="Unsupported file_path_or_buffer"):
        BatchProcessor(family + "/test", Person).submit_batch(invalid)


@pytest.mark.parametrize(
    ("model", "custom_ids", "match"),
    [
        ("openai/gpt-4.1-mini", ["only-one"], "has 1 items but messages_list has 2"),
        ("openai/gpt-4.1-mini", ["same", "same"], "must be unique"),
        ("anthropic/claude-sonnet", ["ok", "user:42"], "Anthropic custom_ids"),
        ("anthropic/claude-sonnet", ["ok", "x" * 65], "Anthropic custom_ids"),
    ],
)
def test_custom_ids_are_checked_before_writing(tmp_path, model, custom_ids, match):
    path = tmp_path / "requests.jsonl"
    path.write_text("existing")
    with pytest.raises(ValueError, match=match):
        BatchProcessor(model, Person).create_batch_from_messages([[], []], str(path), custom_ids=custom_ids)
    assert path.read_text() == "existing"


def test_sdk_is_bound_once_on_first_remote_operation(monkeypatch, tmp_path):
    sdk = create_autospec(BatchProvider, instance=True)
    load = create_autospec(processor_module.get_provider, return_value=sdk)
    monkeypatch.setattr(processor_module, "get_provider", load)
    person = Person(name="Ada", age=36)
    sdk.retrieve_results.return_value = chat_result("one", person.model_dump_json())
    sdk.download_results.side_effect = lambda _, path: Path(path).write_text(sdk.retrieve_results.return_value)
    batch = BatchProcessor("openai/local", Person)
    buffer = batch.create_batch_from_messages([[]])
    assert batch.parse_results("") == []
    load.assert_not_called()

    assert batch.submit_batch(buffer, completion_window="24h") is sdk.submit_batch.return_value
    sdk.submit_batch.assert_called_with(
        buffer, metadata={"description": "Instructor batch job"}, completion_window="24h"
    )
    batch.submit_batch("input", metadata={})
    sdk.submit_batch.assert_called_with("input", metadata={})
    for method, backend, arg in [
        ("get_batch_status", "get_status", "id"),
        ("list_batches", "list_batches", 3),
        ("cancel_batch", "cancel_batch", "id"),
        ("delete_batch", "delete_batch", "id"),
    ]:
        operation = getattr(sdk, backend)
        assert getattr(batch, method)(arg) is operation.return_value
        operation.assert_called_once_with(arg)
    path = str(tmp_path / "results.jsonl")
    assert batch.get_results("id") == batch.get_results("id", path) == [BatchSuccess(custom_id="one", result=person)]
    sdk.download_results.assert_called_once_with("id", path)
    sdk.retrieve_results.assert_called_once_with("id")
    load.assert_called_once_with("openai")


@pytest.mark.parametrize("family", ["openai", "mistral"])
@given(st.text(), st.integers())
@example("name", 0)
def test_malformed_rows_do_not_erase_other_outcomes(family, name, age):
    person = Person(name=name, age=age)
    bad = {"name": name, "age": "unknown"}
    rows = [chat_result("ok", person.model_dump_json()), "  ", chat_result("invalid", json.dumps(bad)), "not-json"]
    ok, invalid, broken = BatchProcessor(f"{family}/local", Person).parse_results("\n".join(rows))
    assert ok == BatchSuccess(custom_id="ok", result=person)
    assert isinstance(invalid, BatchError)
    assert (invalid.custom_id, invalid.error_type, invalid.raw_data) == ("invalid", "parsing_error", bad)
    assert "Failed to parse into Person" in invalid.error_message
    assert isinstance(broken, BatchError)
    assert (broken.custom_id, broken.error_type) == ("unknown", "json_parse_error")
    assert broken.raw_data == {"raw_line": "not-json"}


@pytest.mark.parametrize("item", [{"type": "tool_use", "input": {}}, {"type": "text", "text": "{}"}])
def test_anthropic_skips_bad_text_but_honors_token_limits(item):
    row = blocks({"type": "image"}, {"type": "text", "text": "not json"}, item)
    row["result"]["type"] = "succeeded"
    processor = BatchProcessor("anthropic/local", DefaultedResult)
    row["result"]["message"]["stop_reason"] = "end_turn"
    assert processor.parse_results(json.dumps(row)) == [BatchSuccess(custom_id="unknown", result=DefaultedResult())]
    row["result"]["message"]["stop_reason"] = "max_tokens"
    (short,) = processor.parse_results(json.dumps(row))
    assert not short.success
    assert (short.error_type, short.raw_data) == ("incomplete_output", row)


@pytest.mark.parametrize("family", ["anthropic", "openai", "mistral"])
@given(st.text(min_size=1, max_size=48), st.integers(300, 599), st.lists(st.integers(), min_size=1, max_size=6))
@example("slow down", 503, [1])
def test_errors_win_over_valid_content_and_do_not_hide_other_rows(family, text, status, numbers):
    """1c27c6b8, 7962b7ae. Check both parsers against the same mixed batch."""
    detail = {"type": "rate_limit_error", "code": "limited", "message": text}
    numeric = {"type": 429, "message": numbers}
    missing = ("extraction_error", "Unknown error")
    generic = f"{family}_error"
    failures: list[tuple[dict[str, Any], str, str]]
    if family == "anthropic":
        success = blocks({"type": "tool_use", "input": {}})
        result = success["result"]
        result["type"] = "succeeded"
        failures = [
            ({"result": {"type": "error", "error": {"error": detail}}}, detail["type"], text),
            ({"result": {"type": "error", "error": text}}, generic, text),
            ({"result": dict(result, type="errored", error={"error": {"message": text}})}, generic, text),
            ({}, *missing),
            *[({"result": dict(result, message=m)}, *missing) for m in (None, {"content": "bad"}, {"content": []})],
            ({"result": dict(result, message={"content": [{"type": "image"}]})}, *missing),
            *(({"result": dict(result, type=state)}, *missing) for state in ("canceled", "expired")),
            ({"error": {"error": numeric}}, "429", str(numbers)),
        ]
    else:
        success = chat(content="{}")
        body = success["response"]["body"]
        failures = [
            (chat(content="not json"), *missing),
            ({"response": {"body": {"choices": []}}}, *missing),
            ({"error": text, "response": None}, generic, text),
            ({"response": None, "error": detail}, detail["type"], text),
            ({"error": {"code": "expired", "message": text}}, "expired", text),
            ({"response": {"body": dict(body, error=detail)}}, detail["type"], text),
            ({"response": {"status_code": 400, "body": {"error": text}}}, generic, text),
            ({"response": {"status_code": status, "body": body}}, generic, f"HTTP {status} error"),
            ({"response": {"status_code": 200, "body": {}}}, *missing),
            ({"error": numeric}, "429", str(numbers)),
        ]
    rows, errors = [], []
    for i, (row, kind, reason) in enumerate(failures):
        ref = row["custom_id"] = f"{text}-{i}"
        rows.append(row)
        errors.append(BatchError(custom_id=ref, error_type=kind, error_message=reason, raw_data=row))
    content = "\n".join(map(json.dumps, [*rows, dict(success, custom_id="ok")]))
    assert parse_legacy(content, DefaultedResult) == ([DefaultedResult()], rows)
    expected = [*errors, BatchSuccess(custom_id="ok", result=DefaultedResult())]
    assert BatchProcessor(f"{family}/test", DefaultedResult).parse_results(content) == expected


def test_unknown_provider_cannot_encode_or_extract(monkeypatch):
    with pytest.raises(ValueError, match="Unsupported provider"):
        BatchProcessor("other/local", Person)
    monkeypatch.setattr(processor_module, "get_provider", lambda _: object())
    other = BatchProcessor("other/local", Person)
    assert other._extract_from_response({}) is None
    (error,) = other.parse_results(chat_result("job", '{"name":"Ada","age":32}'))
    assert isinstance(error, BatchError)
    assert error.error_type == "extraction_error"
    with pytest.raises(ValueError, match="Unsupported provider"):
        other.create_batch_from_messages([[]])


@pytest.mark.parametrize("exists,mode", [(False, 0o600), (True, 0o644)], ids=["new", "existing"])
def test_batch_publish_is_atomic_and_preserves_mode(exists, mode, tmp_path):
    path = tmp_path / "requests"
    batch = BatchProcessor("openai/local", Person)
    if exists:
        path.write_text("previous")
        path.chmod(0o644)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(TypeError):
        batch.create_batch_from_messages([[], [{"role": "user", "content": object()}]], str(path))
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
    batch.create_batch_from_messages([[]], str(path))
    assert path.stat().st_mode & 0o777 == mode


def test_atomic_batch_write_replaces_a_symlink_without_touching_its_target(tmp_path: Path) -> None:
    original = tmp_path / "original"
    link = tmp_path / "batch"
    original.write_text("unrelated")
    link.symlink_to(original)
    BatchProcessor("openai/local", Person).create_batch_from_messages([[]], str(link))
    assert not link.is_symlink() and original.read_text() == "unrelated"
    assert json.loads(link.read_text())["custom_id"] == "request-0"


@given(st.integers(0, 8), st.integers(0, 8))
def test_one_pass_batches_publish_only_on_exact_id_match(count: int, num_ids: int) -> None:
    batch = BatchProcessor("openai/local", Person)
    messages = ([{"role": "user", "content": str(n)}] for n in range(count))
    ids = [str(n) for n in range(num_ids)]
    with TemporaryDirectory() as directory:
        path = Path(directory, "batch")
        path.write_bytes(b"existing")
        if count == num_ids:
            batch.create_batch_from_messages(messages, str(path), custom_ids=ids)
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
            assert [r["custom_id"] for r in rows] == ids
            assert [r["body"]["messages"][0]["content"] for r in rows] == ids
        else:
            with pytest.raises(ValueError):
                batch.create_batch_from_messages(messages, str(path), custom_ids=ids)
            assert path.read_bytes() == b"existing"
        assert list(Path(directory).iterdir()) == [path]


@given(size=st.integers(2, 10))
def test_one_pass_input_cannot_invalidate_checked_ids(size):
    ids = [str(n) for n in range(size)]
    expected = ids.copy()

    def messages():
        ids[1] = ids[0]
        yield from ([] for _ in range(size))

    rows = BatchProcessor("anthropic/local", Person).create_batch_from_messages(messages(), custom_ids=ids)
    assert isinstance(rows, io.BytesIO)
    assert [json.loads(line)["custom_id"] for line in rows] == expected


def test_an_unreadable_line_never_hides_the_next_row():
    person = Person(name="Ada", age=36)
    broken = "  " + "[" * 5000
    source = "\r\n".join([broken, chat_result("ok", person.model_dump_json())])
    expected = ([person], [{"error": "Failed to parse JSON", "raw_line": broken}])
    assert parse_legacy(source, Person) == expected

    processor = BatchProcessor("openai/local", Person)
    bad, valid = processor.parse_results(source)
    assert bad.success is False
    assert bad.raw_data == {"raw_line": broken}
    assert valid == BatchSuccess(custom_id="ok", result=person)
    (escaped,) = processor.parse_results(chat_result("\\ud800", person.model_dump_json()))
    assert escaped == BatchSuccess(custom_id="\\ud800", result=person)
    (invalid_id,) = processor.parse_results('{"custom_id": false}')
    assert (invalid_id.success, invalid_id.custom_id) == (False, "unknown")
