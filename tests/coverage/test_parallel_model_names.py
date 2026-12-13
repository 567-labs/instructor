"""Parallel tool names must identify exactly one response model."""

from __future__ import annotations

from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any, cast

import pytest
from hypothesis import example, given, strategies as st
from pydantic import BaseModel, ConfigDict, ValidationError

from instructor import Mode, Provider
from instructor.v2.core import errors
from instructor.v2.core.registry import mode_registry
from instructor.v2.dsl.parallel import ParallelBase, ParallelModel, VertexAIParallelModel, handle_parallel_model
from instructor.v2.providers.anthropic.parallel import (
    AnthropicParallelModel,
    handle_parallel_model as handle_anthropic_parallel_model,
)
from instructor.v2.providers.mistral.handlers import MistralToolsHandler
from tests._models import User, turn
from tests.v2._answers import PARALLEL_CASES, Answer, sdk_response


class Payment(BaseModel):
    model_config = ConfigDict(title="Record")
    amount: int = 0


class Contact(BaseModel):
    model_config = ConfigDict(title="Record")
    name: str = ""


class Payments:
    class Record(Payment):
        model_config = ConfigDict(title="Payment")


class Contacts:
    class Record(Contact):
        model_config = ConfigDict(title="Contact")


@pytest.mark.parametrize(
    "factory", [ParallelModel, AnthropicParallelModel, handle_parallel_model, handle_anthropic_parallel_model]
)
def test_parallel_models_and_tools_reject_duplicate_schema_titles(factory):
    with pytest.raises(ValueError, match="unique.*Record"):
        factory(Iterable[Payment | Contact])


def test_mistral_preparation_rejects_duplicate_names() -> None:
    with pytest.raises(ValueError, match="unique.*Record"):
        MistralToolsHandler().prepare_request(
            cast(Any, Iterable[Payment | Contact]), {"messages": turn("Extract records")}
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
    response = sdk_response(Provider.OPENAI, [("Payment", {"amount": 42}), ("Contact", {"name": "Ada"})])
    assert list(parallel.from_response(response, Mode.PARALLEL_TOOLS)) == [
        Payments.Record(amount=42),
        Contacts.Record(name="Ada"),
    ]


class Person(User):
    """A person mentioned in the message."""


union = cast(type[BaseModel], Iterable[Person | Answer])
parallel = pytest.mark.parametrize("provider,mode", PARALLEL_CASES, ids=lambda p: p.value)


@parallel
def test_parallel_declarations_preserve_names_and_tool_choice(provider, mode):
    handlers = mode_registry.get_handlers(provider, mode)
    empty = {"messages": []}
    missing, raw = handlers.request_handler(None, empty)
    assert (missing, raw) == (None, empty)
    user = {"role": "user", "content": "find both"}
    source = dict(system="existing", messages=[dict(role="system", content="extract"), user])
    prepared, request = handlers.request_handler(union, source)
    assert "tools" not in source
    if mode is Mode.PARALLEL_TOOLS:
        with pytest.raises(errors.ConfigurationError, match="stream=True"):
            handlers.request_handler(union, {"stream": True})
    if (provider, mode) in ((Provider.OPENAI, Mode.PARALLEL_TOOLS), (Provider.XAI, Mode.PARALLEL_TOOLS)):
        assert isinstance(prepared, ParallelBase)
        assert prepared.registry == {"Person": Person, "Answer": Answer}
    else:
        assert prepared is union
    tools = request.get("tools", request.get("_xai_tools"))
    assert [t.get("function", t)["name"] for t in tools] == ["Person", "Answer"]
    match provider:
        case Provider.ANTHROPIC:
            assert (request["tool_choice"], request["messages"]) == ({"type": "auto"}, [user])
            assert request["system"] == [{"type": "text", "text": t} for t in ("existing", "extract")]
            assert tools == handle_anthropic_parallel_model(union)
            assert tools[0]["description"] == Person.__doc__
            assert [t["input_schema"]["required"] for t in tools] == [["name", "age"], ["answer"]]
            invalid = [None, object(), SimpleNamespace(content=[SimpleNamespace(text="ignored")])]
        case Provider.XAI:
            assert raw is empty
            invalid = [SimpleNamespace(tool_calls=None)]
        case _:
            assert request["tool_choice"] == {Provider.MISTRAL: "any", Provider.OPENAI: "auto"}[provider]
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
    match provider:
        case Provider.XAI:
            decoded = SimpleNamespace(function=SimpleNamespace(name="Answer", arguments=answer.model_dump()))
            reply = SimpleNamespace(tool_calls=[decoded, reply.tool_calls[1]])
        case Provider.MISTRAL:
            reply.choices[0].message.tool_calls[1].function.arguments = person.model_dump()
        case Provider.ANTHROPIC:
            reply.content.insert(0, SimpleNamespace(text="ignored"))
    first, second = parse(reply, union, validation_context={"scale": 2}, strict=True)
    assert type(first) is Answer
    assert type(second) is Person
    assert (first.answer, second) == (number * 2, person)


answer_call = st.integers(-1000, 1000).map(lambda n: ("Answer", {"answer": n}))
person_call = st.text(max_size=10).map(lambda n: ("Person", {"name": n, "age": 31}))


@parallel
@pytest.mark.parametrize(
    "bad,problem,detail,feedback",
    [
        ("Person", ValidationError, "name", None),
        ("Unknown", errors.ResponseParsingError, "Unknown", errors.ValidationError),
        ("Unknown", errors.ResponseParsingError, "Unknown", ValueError),
    ],
)
@given(calls=st.lists(answer_call | person_call, max_size=12), index=st.integers(0, 12))
@example(calls=[], index=0)
def test_parallel_batches_are_atomic_and_replies_match_every_id(
    provider, mode, bad, problem, detail, feedback, calls, index
):
    """#2485, b113c931, c16d622e, fcaf722a, 02f4b0bb, ad046fbc, a5ea6e5c. Reject bad batches. Keep reply order."""
    handlers = mode_registry.get_handlers(provider, mode)
    calls = [*calls[:index], (bad, {}), *calls[index:]]
    reply = sdk_response(provider, calls)
    if provider is Provider.ANTHROPIC:
        # Bedrock sends an explicit null caller, which Anthropic rejects on replay (#2277).
        reply.content[-1] = reply.content[-1].model_copy(update={"caller": None})
        reply.content.insert(0, sdk_response(provider, [], text="calls").content[0])
    with pytest.raises(problem, match=detail) as error:
        handlers.response_parser(reply, union, strict=True)
    failure = feedback("wrong job") if feedback else error.value
    original = {"messages": turn("Count")}
    first, assistant, *results = handlers.reask_handler(original, reply, failure)["messages"]
    assert [first] == turn("Count")
    assert assistant["role"] == "assistant"
    hint = f"Validation Error found:\n{failure}\nRecall the function correctly, fix the errors"
    match provider:
        case Provider.XAI:
            assert (assistant["content"], results) == (str(reply), turn(hint))
            return
        case Provider.ANTHROPIC:
            assert all("caller" not in b for b in assistant["content"])
            assert all(None not in b.values() for b in assistant["content"])
            blocks = [
                dict(type="tool_result", tool_use_id=f"call_{i}", is_error=True, content=hint)
                for i in range(len(calls))
            ]
            assert results == [{"role": "user", "content": blocks}]
        case _:
            wire = [c.model_dump() for c in reply.choices[0].message.tool_calls]
            assert assistant == dict(role="assistant", content="", tool_calls=wire)
            assert results == [
                dict(role="tool", tool_call_id=f"call_{i}", name=name, content=hint)
                for i, (name, _) in enumerate(calls)
            ]
            assert handlers.message_converter
            converted = handlers.message_converter([assistant, *results], autodetect_images=True)
            assert (converted[0]["tool_calls"], converted[1:]) == (wire, results)
    assert original == {"messages": [first]}
