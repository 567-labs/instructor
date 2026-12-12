"""Keep the advertised models, routes and examples consistent with real SDK calls."""

import json
import re
import subprocess
import sys
from functools import partial, partialmethod
from pathlib import Path
from typing import Any, get_args
from unittest.mock import Mock

import pytest
from pydantic import BaseModel
from pytest_examples import find_examples

import instructor
from instructor.cli.batch import PROVIDER_MODEL_MAP
from instructor.models import _EXAMPLES, KnownModelName
from instructor.v2.core.openai_endpoints import _PROTOCOLS
from instructor.v2.providers.claude import _CHOICES
from scripts.provider_reference import changes
from tests import openai_http
from tests.coverage import _anthropic as claude
from tests.coverage._openai import chat_completion, tool_call

GEMINI_HOST = "generativelanguage.googleapis.com"


def test_guide_ids_and_routes_match_editor_suggestions():
    text = Path("docs/integrations/model-selection.md").read_text()
    known = set(get_args(KnownModelName.__value__))
    examples = set(re.findall(r"`([^ `]+/[^ `]+)`", text.split("## OpenAI")[0]))
    assert examples == set(_EXAMPLES.values())
    deprecated = {"openai/gpt-5.4-nano", "openai/gpt-5-pro", "openai/o1-pro", "openai/o3-pro"}
    routes = {f"openai/{name}" for name in _PROTOCOLS} | {f"anthropic/{name}" for name in _CHOICES}
    assert deprecated <= routes and not deprecated & known
    assert known == examples | (routes - deprecated)


def test_batch_models_match_the_provider_guide():
    assert PROVIDER_MODEL_MAP == {key: _EXAMPLES[key] for key in ("openai", "anthropic", "mistral")}


def test_registration_tables_and_type_exports_are_current():
    assert not changes(), "Run python -m scripts.provider_reference --write"


def openai_chat(path: str, **payload: object) -> tuple[str, str, str, dict[str, object]]:
    return path, "api.openai.com", "gpt-6-luna", payload or dict(name="John", age=30)


GUIDES = [
    openai_chat("README.md", name="John", age=25),
    openai_chat("README.zh.md", name="John", age=25),
    openai_chat("docs/index.md", name="John", age=30, occupation="software engineer"),
    openai_chat("docs/start-here.md", name="John", age=30, city="New York"),
    openai_chat("docs/getting-started.md", name="John Doe", age=30),
    openai_chat("docs/why.md", name="Priya", age=31),
    openai_chat("docs/blog/posts/whats-new-in-v2.md", name="Jason", age=36),
    openai_chat("docs/concepts/alias.md", invoiceId="INV-204"),
    openai_chat("docs/concepts/caching.md"),
    openai_chat("docs/concepts/from_provider.md"),
    openai_chat("docs/concepts/migration.md"),
    openai_chat("docs/concepts/raw_response.md", name="Jason", age=25),
    openai_chat("docs/concepts/retrying.md"),
    openai_chat("docs/concepts/semantic_validation.md", is_valid=True, reason=None, fixed_value=None),
    openai_chat("docs/concepts/typeadapter.md", content=12),
    openai_chat("docs/concepts/usage.md", name="Jason", age=25),
    openai_chat("docs/integrations/index.md", name="Mina", age=32),
    openai_chat("docs/integrations/openai.md", name="Jason", age=25),
    ("docs/blog/posts/google-openai-client.md", GEMINI_HOST, "gemini-3.8-flash", dict(name="Mina", age=32)),
    ("docs/integrations/anthropic.md", "api.anthropic.com", "claude-haiku-5-5", dict(name="Jason", age=25)),
    ("docs/integrations/openai-responses.md", "api.openai.com", "gpt-6.2-sol", dict(name="Ivan", age=28)),
    ("docs/integrations/databricks.md", "workspace.example", "Team/Model", dict(name="Jason", age=25)),
    ("docs/integrations/deepseek.md", "api.deepseek.com", "deepseek-flash", dict(name="Jason", age=25)),
    ("docs/integrations/openrouter.md", "openrouter.ai", "google/gemini-3.8-flash", dict(name="Ivan", age=28)),
    ("docs/integrations/together.md", "api.together.ai", "Qwen/Qwen3.8-Flash", dict(name="Jason", age=25)),
    ("docs/integrations/ollama.md", "localhost", "llama3.2", dict(name="Mina", age=32)),
    ("docs/integrations/perplexity.md", "api.perplexity.ai", "sonar", dict(name="Jason", age=25)),
    ("docs/integrations/writer.md", "api.writer.com", "palmyra-x6", dict(name="John", age=30)),
]


def test_standalone_intros_type_check(tmp_path: Path):
    pytest.importorskip("ty")
    paths = {Path(row[0]) for row in GUIDES} | set(Path("docs/integrations").glob("*.md"))
    for path in paths:
        if example := next(iter(find_examples(path)), None):
            filename = re.sub(r"\W", "_", str(path.with_suffix(""))) + ".py"
            (tmp_path / filename).write_text(example.source, encoding="utf-8")
    cmd = [sys.executable, "-m", "ty", "check", "--project", str(tmp_path), "--python", sys.executable]
    subprocess.run([*cmd, "--extra-search-path", ".", "--error", "deprecated", "--error-on-warning"], check=True)


def run_guide(path: str, request: Mock, payload: dict[str, object]) -> None:
    blocks = iter(find_examples(path))
    source = next(blocks).source
    assert "reasoning_effort" not in source
    if path.endswith("/from_provider.md"):
        nested = next(e for e in blocks if "openrouter/google/" in e.source)
        exec(compile(nested.source, path, "exec"), {})
        request.assert_not_called()
    scope: dict[str, Any] = {}
    exec(compile(source, path, "exec"), scope)
    request.assert_called_once()
    if path.endswith("/caching.md"):
        assert scope["first"] is not scope["second"]
    if "ticket" in scope:
        assert scope["ticket"].summary == "The calendar view shows Tuesday's meetings on Monday."
        with pytest.raises(ValueError, match="at least 8 characters"):
            scope["Ticket"](summary="short")
    elif "quantity" in scope:
        assert scope["quantity"] == payload["content"]
    else:
        assert any(isinstance(v, BaseModel) and v.model_dump(by_alias=True) == payload for v in scope.values())


@pytest.mark.parametrize("path,host,model,payload", GUIDES)
def test_intro_sends_documented_sdk_request(path: str, host: str, model: str, payload: dict[str, object], monkeypatch):
    http = claude.sdk_httpx if host == "api.anthropic.com" else openai_http
    if host == "api.writer.com":
        pytest.importorskip("writerai")
        http = pytest.importorskip("httpx")
    for sdk in "OPENAI ANTHROPIC WRITER DATABRICKS GOOGLE OPENROUTER TOGETHER DEEPSEEK PERPLEXITY".split():
        monkeypatch.delenv(f"{sdk}_BASE_URL", raising=False)
        monkeypatch.setenv(f"{sdk}_API_KEY", f"local-{sdk}")
    if host == "workspace.example":
        monkeypatch.setenv("DATABRICKS_HOST", f"https://{host}")
        monkeypatch.setenv("DATABRICKS_MODEL", model)
        monkeypatch.setenv("DATABRICKS_TOKEN", "local-TOKEN")

    def reply(request):
        body = json.loads(request.content)
        assert request.url.host == host and body["model"] == model
        if key := {GEMINI_HOST: "GOOGLE", "workspace.example": "TOKEN", "openrouter.ai": "OPENROUTER"}.get(host):
            assert request.headers.get("authorization") == f"Bearer local-{key}"
        if host == GEMINI_HOST:
            assert request.url.path == "/v1beta/openai/chat/completions"
        if host == "api.anthropic.com":
            assert request.url.path == "/v1/messages" and body["max_tokens"] == 4096 and "temperature" not in body
            assert body["tool_choice"]["name"] == "User"
            return claude.message(claude.tool("User", payload), stop_reason="tool_use").model_dump(exclude_none=True)
        if model == "gpt-6.2-sol":
            assert request.url.path == "/v1/responses" and not body["store"]
            assert "tools" not in body and body["text"]["format"]["strict"]
            content = [{"type": "output_text", "text": json.dumps(payload)}]
            return {"status": "completed", "output": [{"type": "message", "content": content}]}
        return chat_reply(request.url.path, body, payload)

    send = Mock(side_effect=lambda req: http.Response(200, json=reply(req)))
    with http.Client(transport=http.MockTransport(send), trust_env=False) as transport:
        monkeypatch.setattr(instructor, "from_provider", partial(instructor.from_provider, http_client=transport))
        run_guide(path, send, payload)


def chat_reply(path: str, body: dict[str, Any], payload: dict[str, object]) -> dict[str, Any]:
    if body["model"] == "gpt-6-luna":
        assert path == "/v1/chat/completions" and body["reasoning_effort"] == "none"
    if body["model"] == "sonar":
        schema = body["response_format"]["json_schema"]["schema"]
        completion = chat_completion(content=json.dumps(payload))
    else:
        tool = body["tools"][0]["function"]
        schema = tool["parameters"]
        completion = chat_completion(tool_calls=[tool_call(tool["name"], payload)])
    assert payload.keys() == schema["properties"].keys()
    return completion.model_dump(exclude_none=True)


@pytest.mark.parametrize("page", ["google", "vertex", "genai"])
def test_google_guide_uses_the_selected_backend(page, monkeypatch):
    genai = pytest.importorskip("google.genai")
    import httpx
    from google.oauth2.credentials import Credentials

    vertex = page == "vertex"
    payload: dict[str, object] = dict(name="Jason", age=25)
    monkeypatch.setenv("GOOGLE_API_KEY", "local-key")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    for key in ("GENAI_USE_VERTEXAI", "GENAI_USE_ENTERPRISE", "GEMINI_BASE_URL", "VERTEX_BASE_URL"):
        monkeypatch.delenv(f"GOOGLE_{key}", raising=False)

    def send(request: httpx.Request) -> httpx.Response:
        assert request.url.host == ("aiplatform.googleapis.com" if vertex else GEMINI_HOST)
        route = "/projects/project/locations/global/publishers/google" if vertex else ""
        assert request.url.path.endswith(route + "/models/gemini-3.8-flash:generateContent")
        assert request.headers.get("authorization") == ("Bearer local-token" if vertex else None)
        assert request.headers.get("x-goog-api-key") == (None if vertex else "local-key")
        tool = json.loads(request.content)["tools"][0]["functionDeclarations"][0]
        assert tool["name"] == "User" and tool["parameters"]["properties"].keys() == payload.keys()
        part = {"functionCall": {"name": "User", "args": payload}}
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [part]}, "finishReason": "STOP"}]})

    request = Mock(side_effect=send)
    with httpx.Client(transport=httpx.MockTransport(request), trust_env=False) as transport:
        opts = {"credentials": Credentials(token="local-token")} if vertex else {}
        init = partialmethod(genai.Client.__init__, http_options={"httpx_client": transport}, **opts)
        monkeypatch.setattr(genai.Client, "__init__", init)
        run_guide(f"docs/integrations/{page}.md", request, payload)
