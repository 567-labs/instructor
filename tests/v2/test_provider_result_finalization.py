"""Shared handler finalization preserves result shapes and response identity."""

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel

from instructor.v2.core.handler import ModeHandler
from instructor.v2.dsl.iterable import IterableModel
from instructor.v2.dsl.parallel import ParallelBase
from instructor.v2.dsl.response_list import ListResponse, ResponseList
from instructor.v2.dsl.simple_type import ModelAdapter


class Item(BaseModel):
    value: int


item_tasks = IterableModel(Item)
integer_tasks = IterableModel(ModelAdapter.__class_getitem__(int))


@given(st.lists(st.integers(), max_size=8))
def test_finalization_preserves_model_identity_and_parallel_laziness(values: list[int]):
    """7ca00738. Returning a task list never copies its models or consumes a parallel iterator."""
    finish = ModeHandler._finalize_parsed_result
    raw = {"metadata": values}
    assert finish(Item, raw, raw) is raw
    items = [Item(value=n) for n in values]
    for item in items:
        assert finish(Item, raw, item) is item
        assert item._raw_response is raw
    result = finish(item_tasks, raw, item_tasks.model_validate({"tasks": items}))
    assert isinstance(result, list)
    assert all(a is b for a, b in zip(result, items, strict=True))
    iterator = iter(items)
    assert finish(ParallelBase(Item), raw, iterator) is iterator
    assert list(iterator) == items


@pytest.mark.parametrize("value", [0, False, ""])
def test_falsey_values_are_unwrapped_with_their_type(value):
    adapter = ModelAdapter.__class_getitem__(type(value))
    result = ModeHandler._finalize_parsed_result(adapter, {}, adapter.model_validate({"content": value}))
    assert type(result) is type(value) and result == value


@given(st.lists(st.integers(), min_size=1, max_size=20), st.data())
def test_slices_keep_usage_and_custom_iterable_parsers_unwrap_items(values: list[int], data: st.DataObject) -> None:
    """96ca9fe8, f8cd6d1a, f9389c18, cea534fd. List results and their slices retain completion and usage."""
    from instructor.v2.core.retry import _finalize_parsed_response

    raw = object()
    usage = object()
    parsed = integer_tasks.model_validate({"tasks": [{"content": n} for n in values]})
    result = _finalize_parsed_response(parsed, raw, usage, owned=True)
    assert ResponseList is ListResponse and ListResponse().get_raw_response() is None
    wrapped = ListResponse.from_list(values, raw_response=raw, total_usage=usage)
    assert wrapped == result == values and result._raw_response is raw
    assert wrapped[0] == values[0] and wrapped.get_raw_response() is raw
    selection = data.draw(st.slices(len(values)))
    window = result[selection]
    assert window == values[selection]
    assert window.get_raw_response() is raw
    assert window.get_total_usage() is usage
    assert _finalize_parsed_response(result, raw) is result
    assert result.get_total_usage() is None
    assert window.get_total_usage() is usage


@given(st.integers())
def test_reused_parser_models_cannot_report_a_previous_requests_usage(value):
    from instructor.v2.core.retry import _finalize_parsed_response

    item = Item(value=value)
    _finalize_parsed_response(item, object(), {"tokens": 7})
    raw = object()
    assert _finalize_parsed_response(item, raw) is item
    assert item._raw_response is raw and getattr(item, "_total_usage", None) is None
