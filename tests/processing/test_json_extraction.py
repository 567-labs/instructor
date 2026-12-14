"""Legacy extraction helpers must reproduce the wire JSON exactly."""

import json
from types import SimpleNamespace

import pytest
from hypothesis import example, given, strategies as st
from pydantic import ValidationError

from instructor.processing.function_calls import ResponseSchema, _extract_text_content, _validate_model_from_json
from instructor.utils import extract_json_from_codeblock, extract_json_from_stream
from tests.coverage._streams import partition

words = st.text(max_size=12)
tree = st.recursive(
    words | st.integers() | st.none() | st.booleans(),
    lambda value: st.lists(value, max_size=4) | st.dictionaries(words, value, max_size=4),
    max_leaves=16,
)


@given(tree, st.lists(st.integers(), max_size=20), st.sampled_from(["", "```", "```json"]))
@example(['"quoted"', r"C:\dir\file", "雪😀", {"deep": ["```{}[]```"]}], [1, 6, 32, 33], "```json")
def test_nested_json_survives_fences_and_arbitrary_chunk_boundaries(value, cuts, fence):
    """48c37f8c. Nested delimiters and quoted braces survive extraction from prose."""
    body = json.dumps({"tree": value}, indent=2, ensure_ascii=False)
    content = f"answer\n{fence}\n{body}\n```\ndone" if fence else body
    assert extract_json_from_codeblock(content) == body
    assert "".join(extract_json_from_stream(partition(content, cuts))) == body


@pytest.mark.parametrize("prefix", ['{"earlier": 1}', "outer\n```\ninner\n```json", "``json"])
def test_last_object_wins_even_inside_a_malformed_fence(prefix):
    text = '{"id": 2}'
    assert extract_json_from_codeblock(f"{prefix}\n{text}\n```\nend\n```") == text


@pytest.mark.parametrize("text", ["", "plain text", '{"x":}', '{/*comment*/"ok":true}'])
def test_unrecognized_input_is_preserved(text):
    assert extract_json_from_codeblock(text) == text


def bedrock(*blocks):
    return {"output": {"message": {"content": list(blocks)}}}


def chat(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


@given(words, words)
def test_text_selection_follows_the_provider_envelope(first, second):
    blocks = [{"type": "text", "text": text} for text in (first, second)]
    assert _extract_text_content(chat(blocks)) == first + second
    assert _extract_text_content(chat(first)) == first
    assert _extract_text_content(SimpleNamespace(text=first)) == first
    assert _extract_text_content(SimpleNamespace(content=[SimpleNamespace(**b) for b in blocks])) == first
    assert _extract_text_content(bedrock(*blocks)) == first
    assert _extract_text_content(object()) == ""


class Person(ResponseSchema):
    name: str
    age: int
    skills: list[str] = []


@given(age=st.integers(0, 125), control=st.integers(0, 31).map(chr))
def test_strict_mode_controls_coercion_and_json_error_type(age, control):
    """f5af0dda, b77fd5dd. Literal control characters are only valid in permissive legacy JSON."""
    literal = '{"age":0,"name":"' + control + '"}'
    assert _validate_model_from_json(Person, literal, strict=False).name == control
    with pytest.raises(ValidationError):
        _validate_model_from_json(Person, literal, strict=True)
    values = {"name": "Jane", "age": age, "skills": ["python"]}
    assert _validate_model_from_json(Person, json.dumps(values), strict=True).model_dump() == values
    encoded = json.dumps(dict(values, age=str(age)))
    assert _validate_model_from_json(Person, encoded, strict=False).model_dump() == values


def test_truncated_json_errors_by_validation_mode():
    with pytest.raises(ValidationError, match="Invalid JSON"):
        _validate_model_from_json(Person, '{"name":', strict=True)
    with pytest.raises(json.JSONDecodeError):
        _validate_model_from_json(Person, '{"name":', strict=False)


@given(words, st.booleans(), st.integers(0, 4), st.booleans())
def test_bedrock_takes_first_text_after_reasoning(name, fenced, reasoning_count, trailing):
    expected = Person(name=name, age=27, skills=["sql"])
    body = expected.model_dump_json()
    text = f"```json\n{body}\n```" if fenced else body
    blocks = [{"reasoningText": "thought"}] * reasoning_count + [{"text": text}]
    if trailing:
        blocks.append({"text": '{"name":"another","age":0}'})
    with pytest.warns(DeprecationWarning):
        result = Person.parse_bedrock_json(bedrock(*blocks))
    assert result.model_dump() == expected.model_dump()


def test_bedrock_rejects_reasoning_without_text():
    with (
        pytest.warns(DeprecationWarning, match="parse_bedrock_json") as seen,
        pytest.raises(ValueError, match="No text content found"),
    ):
        Person.parse_bedrock_json(bedrock({"reasoningText": "thought"}, {"otherContent": "data"}))
    assert seen[0].filename == __file__
