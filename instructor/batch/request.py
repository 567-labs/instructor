"""Provider-specific JSONL request envelopes."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, Generic

from pydantic import BaseModel, ConfigDict

from instructor.v2.core.openai_endpoints import _protocol, chat_defaults
from instructor.v2.core.protocols import Payload
from instructor.v2.core.wire_schema import wire_schema
from instructor.v2.providers.claude import adaptive_tool_choice, combine_system_messages

from .models import T
from .providers.base import Source, _source

_RESPONSES = "/v1/responses"


def _uses_responses(provider: str, model: str) -> bool:
    return provider == "openai" and _protocol(model) in ("responses", "responses_function")


class Function(BaseModel):
    name: str
    description: str
    parameters: Any


class Tool(BaseModel):
    type: str
    function: Function


class RequestBody(BaseModel):
    model: str
    messages: list[Payload]
    max_tokens: int | None = 1000
    temperature: float | None = 1.0
    tools: list[Tool] | None
    tool_choice: Payload | None


class BatchModel(BaseModel):
    custom_id: str
    body: RequestBody
    url: str
    method: str


class _Row(BaseModel):
    custom_id: str
    messages: list[Payload]

    def _record(self, provider: str, options: Payload) -> Payload:
        row: Payload = {"custom_id": self.custom_id}
        if provider == _RESPONSES:
            from instructor.v2.core.messages import convert_messages
            from instructor.v2.core.mode import Mode

            row.update(method="POST", url=provider)
            row["body"] = {"input": convert_messages(self.messages, Mode.RESPONSES_TOOLS), **options}
            return row
        if provider == "openai":
            row.update(method="POST", url="/v1/chat/completions")
        if provider != "anthropic":
            row["body"] = {"messages": self.messages, **options}
        else:
            params: Payload = {"messages": []}
            for message in self.messages:
                if message.get("role") != "system":
                    params["messages"].append(message)
                elif content := message.get("content"):
                    params["system"] = combine_system_messages(params.get("system"), content)
            row["params"] = {**params, **options}
        return row


class BatchRequest(_Row, Generic[T]):
    """Compile a homogeneous request once and add each row's ID and messages."""

    response_model: type[T]
    model: str
    max_tokens: int | None = 1000
    temperature: float | None = 0.1
    strict: bool = True

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def get_json_schema(self) -> Payload:
        return wire_schema(self.response_model)

    def _envelope(self, provider: str) -> tuple[str, Payload]:
        if _uses_responses(provider, self.model):
            from instructor.v2.providers.openai.handlers import _native_handler

            options = dict(model=self.model, store=False, max_tokens=self.max_tokens, strict=self.strict)
            _, prepared = _native_handler(self.model).request_handler(
                response_model=self.response_model, kwargs=options
            )
            prepared.pop("messages")
            return _RESPONSES, prepared
        body: Payload = {"max_tokens": self.max_tokens, "temperature": self.temperature}
        if provider == "mistral":
            from mistralai.extra import response_format_from_pydantic_model

            fmt = response_format_from_pydantic_model(self.response_model)
            body["response_format"] = (
                fmt.model_dump(by_alias=True, exclude_none=True) if isinstance(fmt, BaseModel) else fmt
            )
            return provider, body
        if provider not in ("anthropic", "openai"):
            raise ValueError(f"Unsupported provider: {provider}")
        body["model"] = self.model
        schema = self.get_json_schema()
        name = self.response_model.__name__
        if provider == "anthropic":
            tool = {
                "name": "extract_data",
                "description": f"Extract data matching the {name} schema",
                "input_schema": {"type": "object", "additionalProperties": False, **schema},
            }
            default = adaptive_tool_choice(self.model)
            choice = {"type": "auto"} if default == "auto" else {"type": "tool", "name": tool["name"]}
            body.update(tools=[tool], tool_choice=choice)
            if self.temperature is None or default is not None:
                del body["temperature"]
            return provider, body

        from instructor.v2.providers.openai.schema import make_strict_schema

        chat_defaults(body)
        spec = {"name": name, "strict": self.strict, "schema": make_strict_schema(schema) if self.strict else schema}
        body["response_format"] = {"type": "json_schema", "json_schema": spec}
        return provider, body

    def to_openai_format(self) -> Payload:
        return self._record(*self._envelope("openai"))

    def to_mistral_format(self) -> Payload:
        return self._record(*self._envelope("mistral"))

    def to_anthropic_format(self) -> Payload:
        return self._record(*self._envelope("anthropic"))

    def _encoder(self, provider: str) -> Callable[[_Row], bytes]:
        # _record always ends in a nonempty body object. Append the encoded
        # options inside it. IDs, messages and options all use the JSON encoder.
        provider, options = self._envelope(provider)
        suffix = b", " + json.dumps(options)[1:].encode() + b"}\n"

        def encode(row: _Row) -> bytes:
            return json.dumps(row._record(provider, {}))[:-2].encode() + suffix

        return encode

    def save_to_file(self, file_path_or_buffer: Source, provider: str) -> None:
        """Append one JSONL record. A caller-owned buffer is left open."""
        line = self._encoder(provider)(self)
        with _source(file_path_or_buffer, append=True) as output:
            output.write(line)
