"""Parallel tool names must identify exactly one response model."""

from __future__ import annotations

from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any, cast

import pytest
from hypothesis import example, given, strategies as st
from pydantic import BaseModel, ConfigDict, ValidationError

from instructor import Provider
from instructor.v2.core import errors
from instructor.v2.core.mode import Mode
from instructor.v2.core.registry import mode_registry
from instructor.v2.dsl.parallel import ParallelBase, ParallelModel, VertexAIParallelModel, handle_parallel_model
from instructor.v2.providers.anthropic.parallel import (
    AnthropicParallelModel,
    handle_parallel_model as handle_anthropic_parallel_model,
)
from instructor.v2.providers.mistral.handlers import MistralToolsHandler
from tests._models import User
from tests.coverage._openai import chat_completion, tool_call
from tests.v2._answers import Answer, sdk_response


class Payment(BaseModel):
    model_config = ConfigDict(title="Record")
    amount: int = 0


class Contact(BaseModel):
    model_config = ConfigDict(title="Record")
    name: str = ""


class Payments:
    class Record(BaseModel):
        model_config = ConfigDict(title="Payment")
        amount: int = 0


class Contacts:
    class Record(BaseModel):
        model_config = ConfigDict(title="Contact")
        name: str = ""


@pytest.mark.parametrize(
    "factory", [ParallelModel, AnthropicParallelModel, handle_parallel_model, handle_anthropic_parallel_model]
)
def test_parallel_models_and_tools_reject_duplicate_schema_titles(factory):
    with pytest.raises(ValueError, match="unique.*Record"):
        factory(Iterable[Payment | Contact])


def test_mistral_preparation_rejects_duplicate_names() -> None:
    with pytest.raises(ValueError, match="unique.*Record"):
        MistralToolsHandler().prepare_request(
            cast(Any, Iterable[Payment | Contact]), {"messages": [{"role": "user", "content": "Extract records"}]}
        )


def test_mistral_parallel_empty_choices_raise_a_retryable_error() -> None:
    models = cast(Any, Iterable[Payments.Record | Contacts.Record])
    with pytest.raises(errors.ResponseParsingError, match="No choices in Mistral response"):
        MistralToolsHandler().parse_response(SimpleNamespace(choices=[]), models)


def test_vertex_rejects_duplicate_class_names() -> None:
    with pytest.raises(ValueError, match="unique.*Record"):
        VertexAIParallelModel(Iterable[Payments.Record | Contacts.Record])


@pytest.mark.parametrize("factory", [ParallelModel, AnthropicParallelModel])
def test_distinct_titles_keep_models_with_the_same_class_name(factory: Any) -> None:
    parallel = factory(Iterable[Payments.Record | Contacts.Record])
    assert parallel.registry == {"Payment": Payments.Record, "Contact": Contacts.Record}


def test_vertex_uses_class_names_instead_of_schema_titles() -> None:
    parallel = VertexAIParallelModel(Iterable[Payment | Contact])
    assert parallel.registry == {"Payment": Payment, "Contact": Contact}


def test_distinct_names_preserve_tool_call_routing() -> None:
    parallel = ParallelModel(Iterable[Payments.Record | Contacts.Record])
    assert ParallelModel(parallel) is parallel
    calls = [tool_call("Payment", {"amount": 42}, "call_0"), tool_call("Contact", {"name": "Ada"}, "call_1")]
    response = chat_completion(tool_calls=calls)
    assert list(parallel.from_response(response, Mode.PARALLEL_TOOLS)) == [
        Payments.Record(amount=42),
        Contacts.Record(name="Ada"),
    ]


class Person(User):
    """A person mentioned in the message."""


union = cast(type[BaseModel], Iterable[Person | Answer])
parallel = pytest.mark.parametrize(
    "provider,mode",
    [(p, Mode.TOOLS) for p in (Provider.OPENAI, Provider.ANTHROPIC, Provider.MISTRAL)]
    + [(p, Mode.PARALLEL_TOOLS) for p in (Provider.OPENAI, Provider.ANTHROPIC, Provider.XAI)],
    ids=lambda p: p.value,
)


@parallel
def test_parallel_declarations_preserve_names_and_tool_choice(provider, mode):
    handlers = mode_registry.get_handlers(provider, mode)
    empty = {"messages": []}
    missing, raw = handlers.request_handler(None, empty)
    assert missing is None and (raw is empty if provider is Provider.XAI else raw == empty)
    user = {"role": "user", "content": "find both"}
    source = dict(system="existing", messages=[dict(role="system", content="extract"), user])
    prepared, request = handlers.request_handler(union, source)
    assert "tools" not in source
    if mode is Mode.PARALLEL_TOOLS:
        with pytest.raises(errors.ConfigurationError, match="stream=True"):
            handlers.request_handler(union, {"stream": True})
    if mode is Mode.TOOLS or provider is Provider.ANTHROPIC:
        assert prepared is union
    else:
        assert isinstance(prepared, ParallelBase) and prepared.registry == {"Person": Person, "Answer": Answer}
    tools = request.get("tools") or request["_xai_tools"]
    assert [t.get("function", t)["name"] for t in tools] == ["Person", "Answer"]
    if provider is Provider.ANTHROPIC:
        assert request["tool_choice"] == {"type": "auto"} and request["messages"] == [user]
        assert request["system"] == [{"type": "text", "text": t} for t in ("existing", "extract")]
        assert tools == handle_anthropic_parallel_model(union)
        assert tools[0]["description"] == Person.__doc__
        assert [t["input_schema"]["required"] for t in tools] == [["name", "age"], ["answer"]]
        invalid = [None, object(), SimpleNamespace(content=[SimpleNamespace(text="ignored")])]
    elif provider is Provider.XAI:
        invalid = [SimpleNamespace(tool_calls=None)]
    else:
        assert request["tool_choice"] == ("any" if provider is Provider.MISTRAL else "auto")
        invalid = [sdk_response(provider, [])]
    for reply in invalid:
        with pytest.raises(errors.ResponseParsingError, match="No tool calls"):
            handlers.response_parser(reply, union)


@parallel
@given(number=st.integers(-1000, 1000), name=st.text())
def test_parallel_calls_validate_in_reply_order(provider, mode, number, name):
    parse = mode_registry.get_handlers(provider, mode).response_parser
    person, answer = Person(name=name, age=31), Answer(answer=number)
    reply = sdk_response(provider, [("Answer", answer.model_dump()), ("Person", person.model_dump())])
    if provider is Provider.XAI:
        decoded = SimpleNamespace(function=SimpleNamespace(name="Answer", arguments=answer.model_dump()))
        reply = SimpleNamespace(tool_calls=[decoded, reply.tool_calls[1]])
    elif provider is Provider.MISTRAL:
        reply.choices[0].message.tool_calls[1].function.arguments = person.model_dump()
    elif provider is Provider.ANTHROPIC:
        reply.content.insert(0, SimpleNamespace(text="ignored"))
    first, second = parse(reply, union, validation_context={"scale": 2}, strict=True)
    assert type(first) is Answer and first.answer == number * 2
    assert type(second) is Person and second == person


@parallel
@given(values=st.lists(st.integers(-1000, 1000), max_size=12), unknown=st.none() | st.integers(0, 12))
@example(values=[], unknown=0)
@example(values=[], unknown=None)
def test_parallel_batches_are_atomic_and_replies_match_every_id(provider, mode, values, unknown):
    """#2485, b113c931, c16d622e, fcaf722a, 02f4b0bb, ad046fbc, a5ea6e5c. Reject bad batches. Keep reply order."""
    handlers = mode_registry.get_handlers(provider, mode)
    calls = [("Person", {"name": str(v), "age": 31}) if v % 2 else ("Answer", {"answer": v}) for v in values]
    if unknown is None:
        calls.append(("Person", {}))
        error_type, message = ValidationError, "name"
    else:
        calls.insert(unknown, ("Unknown", {}))
        error_type, message = errors.ResponseParsingError, "Unknown"
    reply = sdk_response(provider, calls)
    if provider is Provider.ANTHROPIC:
        # Bedrock sends an explicit null caller, which Anthropic rejects on replay (#2277).
        reply.content[-1] = reply.content[-1].model_copy(update={"caller": None})
        reply.content.insert(0, sdk_response(provider, [], text="calls").content[0])
    with pytest.raises(error_type, match=message) as error:
        handlers.response_parser(reply, union, strict=True)
    failure = error.value
    if unknown is not None:
        failure = (errors.ValidationError if unknown % 2 else ValueError)("wrong job")
    original = {"messages": [{"role": "user", "content": "Count"}]}
    first, assistant, *results = handlers.reask_handler(original, reply, failure)["messages"]
    assert first == {"role": "user", "content": "Count"} and assistant["role"] == "assistant"
    hint = f"Validation Error found:\n{failure}\nRecall the function correctly, fix the errors"
    if provider is Provider.XAI:
        assert assistant["content"] == str(reply) and results == [{"role": "user", "content": hint}]
        return
    assert original == {"messages": [first]}
    if provider is Provider.ANTHROPIC:
        assert all("caller" not in b and None not in b.values() for b in assistant["content"])
        blocks = [
            dict(type="tool_result", tool_use_id=f"call_{i}", is_error=True, content=hint) for i in range(len(calls))
        ]
        assert results == [{"role": "user", "content": blocks}]
    else:
        wire = [c.model_dump() for c in reply.choices[0].message.tool_calls]
        assert assistant == dict(role="assistant", content="", tool_calls=wire)
        assert results == [
            dict(role="tool", tool_call_id=f"call_{i}", name=name, content=hint) for i, (name, _) in enumerate(calls)
        ]
        assert handlers.message_converter
        converted = handlers.message_converter([assistant, *results], autodetect_images=True)
        assert converted[0]["tool_calls"] == wire and converted[1:] == results
