"""The codeblock API picks the last answer. Streams can preserve all answers."""

import json
from itertools import cycle, islice

import pytest
from hypothesis import example, given, strategies as st

from instructor.v2.core.json import MAX_JSON_DEPTH, MAX_JSON_EXTRACTION_CHARS, extract_json_from_codeblock
from tests.coverage._streams import extract_json, partition


@pytest.mark.parametrize(
    "chunks,expected",
    [
        (["before ", '{"a":', "1}", " after"], '{"a":1}'),
        (["See [section]. ```json\n", '{"a":"{ok}"}', "\n```"], '{"a":"{ok}"}'),
        (["before ", '[{"a":', "1},", '{"a":2}]', " after"], '[{"a":1},{"a":2}]'),
        (["prefix ```json\n", "[", '{"a":"[ok]"}', "]\n``` suffix"], '[{"a":"[ok]"}]'),
        (['prefix {"path":"C:', r'\\","name":"Ada"} suffix'], r'{"path":"C:\\","name":"Ada"}'),
        (['{"md":"use ', "`", "pip install`", ' here"}'], '{"md":"use `pip install` here"}'),
        (['{"code":"', "```", "py```", '"}'], '{"code":"```py```"}'),
        (["```json\n", '{"code":"`inline`"}', "\n```"], '{"code":"`inline`"}'),
        (["Keep ", "{original casing} ", "in ", '{"name":"Ada"}'], '{"name":"Ada"}'),
        (['{"only": 1} trailing prose'], '{"only": 1}'),
    ],
)
async def test_single_answer_survives_prose_strings_and_split_delimiters(asynchronous, chunks, expected):
    assert await extract_json(chunks, asynchronous) == extract_json_from_codeblock("".join(chunks)) == expected


@given(st.text(max_size=18), st.booleans(), st.booleans(), st.lists(st.integers(0, 500), max_size=8))
@example("Ada", False, False, [])
@example("Ada", True, True, [])
async def test_final_candidate_keeps_its_whole_root(asynchronous, value, array, fenced, cuts):
    """36394b83, c0ff0136. Prose and nested values cannot override the final object or array."""
    item = {"person": {"name": value}}
    final = json.dumps([item] if array else item)
    all_answers = '{"verified":true}' + final
    document = f"```json\n{all_answers}\n```" if fenced else f"Result: {all_answers}."
    assert extract_json_from_codeblock(document) == final
    assert await extract_json(partition(document, cuts), asynchronous) == all_answers


@given(st.lists(st.booleans(), min_size=1, max_size=15), st.integers(125, 131), st.booleans())
@example([True], 128, False)
@example([True], 129, True)
@example([False], 129, False)
def test_depth_limit_includes_overwritten_duplicate_keys(objects, depth, overwrite):
    """5ea35cdb. Every container contributes a level, including values hidden by a duplicate key."""
    endings = ',"a":0}' if overwrite else "}"
    payload = "0"
    for is_object in islice(cycle(objects), depth):
        left, right = ('{"a": \t', endings) if is_object else ("[", "]")
        payload = left + payload + right
    if depth > MAX_JSON_DEPTH:
        with pytest.raises(ValueError, match="128 level limit"):
            extract_json_from_codeblock(payload)
    else:
        assert extract_json_from_codeblock(payload) == payload


def test_decoder_budget_boundaries():
    at_limit = '{"a":' + "0" * (MAX_JSON_EXTRACTION_CHARS - 6) + "}"
    assert extract_json_from_codeblock(at_limit) == at_limit
    # Sixteen failed openers leave exactly 120 characters of work for the final suffix.
    valid = '{"valid":1}'
    assert extract_json_from_codeblock(("{" * 16 + valid).ljust(136)) == valid
    assert extract_json_from_codeblock(" ".join([valid] * 25)) == valid
