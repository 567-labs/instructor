"""Parallel tool names must identify exactly one response model."""

from __future__ import annotations

from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any, Union, cast

import pytest
from pydantic import BaseModel, ConfigDict

from instructor.v2.core.errors import ResponseParsingError
from instructor.v2.core.mode import Mode
from instructor.v2.dsl.parallel import ParallelModel, handle_parallel_model
from instructor.v2.providers.anthropic.parallel import (
    AnthropicParallelModel,
    handle_parallel_model as handle_anthropic_parallel_model,
)
from instructor.v2.providers.mistral.handlers import MistralToolsHandler
from instructor.v2.providers.vertexai.parallel import VertexAIParallelModel
from tests.coverage._openai import chat_completion, tool_call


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


@pytest.mark.parametrize("factory", [ParallelModel, AnthropicParallelModel])
def test_parallel_models_reject_duplicate_schema_titles(factory: Any) -> None:
    with pytest.raises(ValueError, match="unique.*Record"):
        factory(Iterable[Union[Payment, Contact]])


@pytest.mark.parametrize("factory", [handle_parallel_model, handle_anthropic_parallel_model])
def test_tool_schemas_reject_duplicate_names(factory: Any) -> None:
    with pytest.raises(ValueError, match="unique.*Record"):
        factory(Iterable[Union[Payment, Contact]])


def test_mistral_preparation_rejects_duplicate_names() -> None:
    with pytest.raises(ValueError, match="unique.*Record"):
        MistralToolsHandler().prepare_request(
            cast(Any, Iterable[Union[Payment, Contact]]),  # type: ignore[arg-type]
            {"messages": [{"role": "user", "content": "Extract records"}]},
        )


def test_mistral_parallel_empty_choices_raise_a_retryable_error() -> None:
    models = cast(Any, Iterable[Union[Payments.Record, Contacts.Record]])
    with pytest.raises(ResponseParsingError, match="No choices in Mistral response"):
        MistralToolsHandler().parse_response(SimpleNamespace(choices=[]), models)


def test_vertex_rejects_duplicate_class_names() -> None:
    with pytest.raises(ValueError, match="unique.*Record"):
        VertexAIParallelModel(Iterable[Union[Payments.Record, Contacts.Record]])


@pytest.mark.parametrize("factory", [ParallelModel, AnthropicParallelModel])
def test_distinct_titles_keep_models_with_the_same_class_name(factory: Any) -> None:
    parallel = factory(Iterable[Union[Payments.Record, Contacts.Record]])
    assert parallel.registry == {"Payment": Payments.Record, "Contact": Contacts.Record}


def test_vertex_uses_class_names_instead_of_schema_titles() -> None:
    parallel = VertexAIParallelModel(Iterable[Union[Payment, Contact]])
    assert parallel.registry == {"Payment": Payment, "Contact": Contact}


def test_distinct_names_preserve_tool_call_routing() -> None:
    class PaymentRecord(Payment):
        model_config = ConfigDict(title="Payment")

    class ContactRecord(Contact):
        model_config = ConfigDict(title="Contact")

    parallel = ParallelModel(Iterable[Union[PaymentRecord, ContactRecord]])
    calls = [tool_call("Payment", {"amount": 42}, "call_0"), tool_call("Contact", {"name": "Ada"}, "call_1")]
    response = chat_completion(tool_calls=calls)
    assert list(parallel.from_response(response, Mode.PARALLEL_TOOLS)) == [
        PaymentRecord(amount=42),
        ContactRecord(name="Ada"),
    ]
