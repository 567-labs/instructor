"""Cache identity tracks system prompts even after provider-specific hoisting."""

import anthropic
from anthropic.types import TextBlock

import instructor
from instructor._types import Message
from instructor.cache import AutoCache
from tests._models import Answer
from tests.coverage._anthropic import message


def test_hoisted_system_prompt_partitions_anthropic_cache(monkeypatch):
    calls = []

    def send(**request):
        calls.append(request["system"])
        return message(TextBlock(type="text", text=Answer(value=len(calls)).model_dump_json()))

    with anthropic.Anthropic(api_key="local") as sdk:
        monkeypatch.setattr(sdk.messages, "create", send)
        client, cache = instructor.from_anthropic(sdk, mode=instructor.Mode.JSON), AutoCache()

        def ask(prompt):
            messages: list[Message] = [{"role": "system", "content": prompt}, {"role": "user", "content": "hello"}]
            return client.create(Answer, messages, model="local", max_tokens=100, cache=cache).value

        assert [ask(prompt) for prompt in ("French", "German", "French")] == [1, 2, 1]
        assert len(calls) == 2 and calls[0] != calls[1]
