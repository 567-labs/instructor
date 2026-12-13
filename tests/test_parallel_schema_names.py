from collections.abc import Iterable
from functools import reduce
from operator import or_
from typing import Any, cast

import pytest
from pydantic import ConfigDict, create_model

from instructor import Mode, Provider
from instructor.dsl.parallel import (
    AnthropicParallelModel,
    ParallelModel,
    handle_anthropic_parallel_model,
    handle_parallel_model,
)
from instructor.v2.core.registry import mode_registry
from instructor.v2.core.response import process_response, process_response_async
from tests._models import turn
from tests.v2._answers import Value, sdk_response


class ConfiguredName(Value):
    model_config = ConfigDict(title="extract_value")


class SchemaExtraName(Value):
    model_config = ConfigDict(json_schema_extra={"title": "extra_value"})


def entry(name, title):
    return create_model(name, __config__=ConfigDict(title=title), value=(int, ...))


@pytest.mark.parametrize(
    "models",
    [
        (Value,),
        (ConfiguredName,),
        (SchemaExtraName,),
        (entry("Entry", "first_entry"), entry("Entry", "second_entry")),
        (entry("First", "Second"), entry("Second", "First")),
    ],
)
@pytest.mark.parametrize(
    "provider,declare,parallel,legacy",
    [
        (Provider.OPENAI, handle_parallel_model, ParallelModel, Mode.PARALLEL_TOOLS),
        (Provider.ANTHROPIC, handle_anthropic_parallel_model, AnthropicParallelModel, Mode.ANTHROPIC_PARALLEL_TOOLS),
    ],
    ids=["openai", "anthropic"],
)
@pytest.mark.parametrize("path", ["legacy", "sync", "async", "tools"])
async def test_dispatch_by_declared_name_even_when_class_names_collide(
    models, provider, declare, parallel, legacy, path
):
    schema = cast(Any, Iterable)[reduce(or_, models)]
    handlers = mode_registry.get_handlers(provider, Mode.PARALLEL_TOOLS)
    _, request = handlers.request_handler(response_model=schema, kwargs={"messages": turn("Read")})
    names = [entry.get("function", entry)["name"] for entry in request["tools"]]
    assert names == [m.model_json_schema()["title"] for m in models]
    reply = sdk_response(provider, [(n, i) for i, n in enumerate(names, 1)])
    match path:
        case "legacy":
            assert request["tools"] == declare(schema)
            items = parallel(schema).from_response(reply, legacy)
        case "async":
            items = await process_response_async(
                reply, response_model=schema, mode=Mode.PARALLEL_TOOLS, provider=provider
            )
        case _:
            mode = {"sync": Mode.PARALLEL_TOOLS, "tools": Mode.TOOLS}[path]
            items = process_response(reply, response_model=schema, mode=mode, provider=provider, stream=False)
    assert list(items) == [m(value=i) for i, m in enumerate(models, 1)]


def test_vertexai_parallel_preserves_class_name_dispatch() -> None:
    from instructor.v2.providers.genai.handlers import GenAIParallelToolsHandler

    handler = GenAIParallelToolsHandler()
    model, request = handler.prepare_request(Iterable[ConfiguredName], {"messages": []})
    name = request["config"].tools[0].function_declarations[0].name
    assert name == "ConfiguredName"
    response = sdk_response(Provider.VERTEXAI, [(name, 1)])
    assert list(handler.parse_response(response, model)) == [ConfiguredName(value=1)]
