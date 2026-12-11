"""Lint runnable examples in the maintained provider guides."""

import json
import re
from functools import partial
from pathlib import Path
from typing import get_args

import pytest
from pydantic import BaseModel
from pytest_examples import CodeExample, EvalExample, find_examples

from instructor.models import _EXAMPLES, KnownModelName
from instructor.v2.core.openai_endpoints import _PROTOCOLS
from instructor.v2.providers.claude import _CHOICES
from tests.docs._examples import format_or_lint

GUIDES = (_EXAMPLES.keys() - {"azure_openai"}) | {"azure", "vertex", "openai-responses"}
EXAMPLES = list(find_examples(*(f"docs/integrations/{name}.md" for name in sorted(GUIDES))))


@pytest.mark.parametrize("example", EXAMPLES, ids=str)
def test_current_provider_guide(example: CodeExample, eval_example: EvalExample) -> None:
    format_or_lint(example, eval_example)


def test_guide_ids_and_routes_match_editor_suggestions():
    text = Path("docs/integrations/model-selection.md").read_text()
    known = set(get_args(KnownModelName.__value__))
    examples = set(re.findall(r"`([^ `]+/[^ `]+)`", text.split("## OpenAI")[0]))
    assert examples == set(_EXAMPLES.values()) <= known
    assert {f"openai/{name}" for name in _PROTOCOLS} | {f"anthropic/{name}" for name in _CHOICES} <= known


@pytest.mark.parametrize(
    ("path", "name", "age"),
    [
        ("README.md", "John", 25),
        ("README.zh.md", "John", 25),
        ("docs/index.md", "John", 30),
        ("docs/start-here.md", "John", 30),
        ("docs/getting-started.md", "John Doe", 30),
        ("docs/integrations/index.md", "Mina", 32),
        ("docs/integrations/openai.md", "Jason", 25),
        ("docs/integrations/anthropic.md", "Jason", 25),
        ("docs/integrations/openai-responses.md", "Ivan", 28),
    ],
)
def test_intro_sends_documented_sdk_request(path, name, age, monkeypatch):
    import instructor
    from tests import openai_http
    from tests.coverage import _anthropic as claude
    from tests.coverage._openai import chat_completion, tool_call

    anthropic = path.endswith("anthropic.md")
    http = claude.sdk_httpx if anthropic else openai_http
    base = "https://api.anthropic.com" if anthropic else "https://api.openai.com/v1"
    example = next(iter(find_examples(path)))
    assert "reasoning_effort" not in example.source
    calls = []
    fields = dict(name=name, age=age, city="New York", occupation="software engineer")

    def send(request):
        body = json.loads(request.content)
        calls.append(body)
        if anthropic:
            assert request.url.path == "/v1/messages" and body["model"] == "claude-haiku-5-5"
            assert body["max_tokens"] == 4096 and "temperature" not in body
            assert body["tool_choice"]["name"] == "User"
            block = claude.tool("User", dict(name=name, age=age))
            return http.Response(200, json=claude.message(block, stop_reason="tool_use").model_dump(exclude_none=True))
        if path.endswith("openai-responses.md"):
            assert request.url.path == "/v1/responses" and not body["store"]
            assert body["model"] == "gpt-6.2-sol" and "tools" not in body and body["text"]["format"]["strict"]
            content = [{"type": "output_text", "text": json.dumps(dict(name=name, age=age))}]
            return http.Response(200, json={"status": "completed", "output": [{"type": "message", "content": content}]})
        assert request.url.path == "/v1/chat/completions"
        assert body["model"] == "gpt-6-luna" and body["reasoning_effort"] == "none"
        fn = body["tools"][0]["function"]
        result = {key: fields[key] for key in fn["parameters"]["properties"]}
        reply = chat_completion(tool_calls=[tool_call(fn["name"], result)])
        return http.Response(200, json=reply.model_dump(exclude_none=True))

    scope = {}
    with http.Client(transport=http.MockTransport(send), trust_env=False) as transport:
        local = partial(instructor.from_provider, api_key="local-only", http_client=transport, base_url=base)
        monkeypatch.setattr(instructor, "from_provider", local)
        exec(compile(example.source, path, "exec"), scope)
    assert len(calls) == 1
    assert any(isinstance(obj, BaseModel) and obj.model_dump()["name"] == name for obj in scope.values())


def test_batch_models_match_the_provider_guide():
    from instructor.cli import batch

    assert batch.PROVIDER_MODEL_MAP == {key: _EXAMPLES[key] for key in ("openai", "anthropic", "mistral")}


def test_registration_tables_and_type_exports_are_current():
    from scripts.provider_reference import changes

    assert not list(changes()), "Run python -m scripts.provider_reference --write"
