"""``frozenset`` is a simple response model, like ``set`` and ``tuple``."""

from typing import Any, cast

import pytest
from pydantic import BaseModel

from instructor.dsl import is_simple_type
from instructor.utils.core import prepare_response_model


@pytest.mark.parametrize("annotation", [frozenset, frozenset[int], frozenset[str]])
def test_frozenset_is_a_simple_type(annotation: Any) -> None:
    assert is_simple_type(annotation)


@pytest.mark.parametrize("annotation", [set, set[int], tuple, tuple[int, ...], dict[str, int]])
def test_the_other_collections_stay_simple(annotation: Any) -> None:
    assert is_simple_type(annotation)


def test_a_frozenset_response_model_prepares_and_validates() -> None:
    prepared = cast(type[BaseModel], prepare_response_model(frozenset[int]))

    assert "content" in prepared.model_fields
    assert prepared.model_validate({"content": [1, 2]}).model_dump()["content"] == frozenset({1, 2})
