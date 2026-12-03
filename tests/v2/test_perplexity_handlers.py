"""Perplexity-specific handler behavior and regression tests."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel

from instructor import Mode, Provider
from instructor.v2.core.registry import mode_registry
from instructor.v2.dsl.partial import Partial
from tests.coverage._openai import chat_completion


class User(BaseModel):
    name: str
    age: int


def test_perplexity_reask_does_not_mutate_caller_messages_directly() -> None:
    """Calling reask_handler directly must not mutate the caller's messages list."""
    caller_messages = [{"role": "user", "content": "Ada is 37"}]
    original_snapshot = deepcopy(caller_messages)
    response = chat_completion(content='{"name": "Ada"}')
    handlers = mode_registry.get_handlers(Provider.PERPLEXITY, Mode.MD_JSON)

    reasked = handlers.reask_handler(
        {"model": "sonar", "messages": caller_messages},
        response,
        ValueError("age is required"),
    )

    assert caller_messages == original_snapshot
    assert reasked["messages"] is not caller_messages
    assert len(reasked["messages"]) == 3


def test_perplexity_prepare_request_tracks_streaming_partial_model() -> None:
    """Sequential prepare_request -> parse_response should stream Partial models."""
    handlers = mode_registry.get_handlers(Provider.PERPLEXITY, Mode.MD_JSON)
    partial_model: Any = Partial[User]
    caller_messages = [{"role": "user", "content": "Alice is 30"}]

    prepared_model, new_kwargs = handlers.request_handler(
        response_model=partial_model,
        kwargs={"model": "sonar", "messages": caller_messages, "stream": True},
    )

    assert prepared_model is partial_model
    assert new_kwargs["messages"] is not caller_messages

    chunks = [
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content='{"name": "Alice"'))]
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=', "age": 30}'))]
        ),
    ]
    stream = handlers.response_parser(chunks, prepared_model)
    snapshots = list(stream)

    assert snapshots
    assert snapshots[-1].name == "Alice"
    assert snapshots[-1].age == 30
