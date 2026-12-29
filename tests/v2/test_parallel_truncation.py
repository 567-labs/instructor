"""Truncated VertexAI parallel tool responses must not parse as complete."""

from enum import IntEnum
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from instructor import Iterable
from instructor.v2.core.errors import IncompleteOutputException
from instructor.v2.providers.vertexai.handlers import (
    VertexAIParallelToolsHandler,
    VertexAIToolsHandler,
)


class Order(BaseModel):
    item: str
    quantity: int = 1


class FinishReason(IntEnum):
    STOP = 1
    MAX_TOKENS = 2


def response(reason, payload):
    part = SimpleNamespace(
        function_call=SimpleNamespace(name="Order", args=payload),
        text="",
    )
    candidate = SimpleNamespace(
        finish_reason=reason, content=SimpleNamespace(parts=[part])
    )
    return SimpleNamespace(candidates=[candidate], text="")


@pytest.mark.parametrize(
    "handler_cls", [VertexAIToolsHandler, VertexAIParallelToolsHandler]
)
def test_truncated_parallel_response_raises(handler_cls):
    handler = handler_cls()
    incomplete = response(FinishReason.MAX_TOKENS, {"item": "notebook"})

    with pytest.raises(IncompleteOutputException) as exc:
        handler.parse_response(
            incomplete, Iterable[Order], None, None, False, False
        )

    assert exc.value.last_completion is incomplete


@pytest.mark.parametrize(
    "handler_cls", [VertexAIToolsHandler, VertexAIParallelToolsHandler]
)
def test_complete_parallel_response_still_parses(handler_cls):
    handler = handler_cls()
    complete = response(FinishReason.STOP, {"item": "notebook", "quantity": 3})

    result = handler.parse_response(
        complete, Iterable[Order], None, None, False, False
    )

    assert list(result) == [Order(item="notebook", quantity=3)]
