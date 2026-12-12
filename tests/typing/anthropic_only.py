"""A consumer may have Anthropic and no OpenAI installation."""

from collections.abc import AsyncGenerator, Generator

import anthropic
from pydantic import BaseModel
from typing_extensions import assert_type

from instructor import AsyncInstructor, Instructor, from_anthropic, from_provider


class Answer(BaseModel):
    value: int


async def check_clients(sync: anthropic.Anthropic, remote: anthropic.AsyncAnthropic) -> None:
    from instructor import v2
    from instructor.v2.providers import anthropic as provider
    from instructor.v2.providers.claude import requires_auto_tool_choice

    thinking: anthropic.types.ThinkingConfigEnabledParam = {"type": "enabled", "budget_tokens": 1024}
    assert_type(requires_auto_tool_choice("claude", thinking), bool)

    assert_type(v2.from_anthropic(sync), Instructor)
    assert_type(provider.from_anthropic(remote), AsyncInstructor)
    client = from_anthropic(sync)
    from_anthropic(sync, validation_feedback="compactt")  # ty: ignore[no-matching-overload]
    turns: list[anthropic.types.MessageParam] = [{"role": "user", "content": "lookup"}]
    assert_type(client.create(Answer, turns), Answer)
    assert_type(client, Instructor)
    assert_type(from_provider("anthropic/example"), Instructor)
    assert_type(client.create(Answer, [], validation_feedback="compact"), Answer)
    assert_type(client.create_iterable([], Answer), Generator[Answer, None, None])
    assert_type(from_anthropic(remote), AsyncInstructor)
    assert_type(await from_anthropic(remote).create(Answer, []), Answer)
    assert_type(from_anthropic(remote).create_partial(Answer, [], snapshot_interval=16), AsyncGenerator[Answer, None])
