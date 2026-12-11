from collections.abc import Iterable
from functools import reduce
from operator import or_
from typing import Any, cast

import pytest
from pydantic import BaseModel, ConfigDict, create_model

from instructor import Mode
from instructor.dsl.parallel import (
    AnthropicParallelModel,
    ParallelModel,
    VertexAIParallelModel,
    handle_anthropic_parallel_model,
    handle_parallel_model,
)
from instructor.v2.core.providers import Provider
from instructor.v2.core.registry import mode_registry
from instructor.v2.core.response import process_response, process_response_async
from tests.coverage._anthropic import message, tool
from tests.coverage._openai import chat_completion, tool_call


class DefaultName(BaseModel):
    value: int


class ConfiguredName(BaseModel):
    model_config = ConfigDict(title="extract_value")
    value: int


class SchemaExtraName(BaseModel):
    model_config = ConfigDict(json_schema_extra={"title": "extra_value"})
    value: int


def entry(name, title):
    return create_model(name, __config__=ConfigDict(title=title), value=(int, ...))


@pytest.mark.parametrize(
    "models",
    [
        (DefaultName,),
        (ConfiguredName,),
        (SchemaExtraName,),
        (entry("Entry", "first_entry"), entry("Entry", "second_entry")),
        (entry("First", "Second"), entry("Second", "First")),
    ],
)
@pytest.mark.parametrize("provider", [Provider.OPENAI, Provider.ANTHROPIC])
@pytest.mark.parametrize("path", ["legacy", "sync", "async", "tools"])
async def test_dispatch_by_declared_name_even_when_class_names_collide(models, provider, path):
    schema = cast(Any, Iterable)[reduce(or_, models)]
    handlers = mode_registry.get_handlers(provider, Mode.PARALLEL_TOOLS)
    _, request = handlers.request_handler(
        response_model=schema, kwargs={"messages": [{"role": "user", "content": "Read"}]}
    )
    if provider is Provider.OPENAI:
        tools = handle_parallel_model(schema) if path == "legacy" else request["tools"]
        names = [t["function"]["name"] for t in tools]
        response = chat_completion(tool_calls=[tool_call(n, {"value": i}, f"call_{i}") for i, n in enumerate(names, 1)])
        parallel, mode = ParallelModel, Mode.PARALLEL_TOOLS
    else:
        tools = handle_anthropic_parallel_model(schema) if path == "legacy" else request["tools"]
        names = [t["name"] for t in tools]
        response = message(
            *(tool(n, {"value": i}, f"toolu_{i}") for i, n in enumerate(names, 1)), stop_reason="tool_use"
        )
        parallel, mode = AnthropicParallelModel, Mode.ANTHROPIC_PARALLEL_TOOLS
    assert names == [m.model_json_schema()["title"] for m in models]
    if path == "legacy":
        items = parallel(schema).from_response(response, mode)
    elif path == "async":
        items = await process_response_async(
            response, response_model=schema, mode=Mode.PARALLEL_TOOLS, provider=provider
        )
    else:
        mode = Mode.TOOLS if path == "tools" else Mode.PARALLEL_TOOLS
        items = process_response(response, response_model=schema, mode=mode, provider=provider, stream=False)
    assert list(items) == [m(value=i) for i, m in enumerate(models, 1)]


def test_vertexai_parallel_preserves_class_name_dispatch() -> None:
    gm = pytest.importorskip("vertexai.generative_models")
    from instructor.v2.providers.vertexai.handlers import _create_vertexai_tool

    tool = _create_vertexai_tool(Iterable[ConfiguredName])
    name = tool.to_dict()["function_declarations"][0]["name"]
    assert name == "ConfiguredName"
    response = gm.GenerationResponse.from_dict(
        {
            "candidates": [
                {"content": {"role": "model", "parts": [{"function_call": {"name": name, "args": {"value": 1}}}]}}
            ]
        }
    )
    model = VertexAIParallelModel(Iterable[ConfiguredName])
    assert list(model.from_response(response, Mode.VERTEXAI_PARALLEL_TOOLS)) == [ConfiguredName(value=1)]
