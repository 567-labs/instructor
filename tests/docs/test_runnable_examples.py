"""Exercise the examples without credentials, network requests or persistent databases."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError
from pytest_examples import find_examples

from instructor.models import _EXAMPLES
from tests.openai_http import chat_reply, connected


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_batch_example_prepares_local_rows(provider, monkeypatch, capsys):
    script = "examples/batch_api/in_memory_batch_example.py"
    monkeypatch.setattr(sys, "argv", [script, "--model", _EXAMPLES[provider]])
    run_path(script, run_name="__main__")
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["custom_id"] for row in rows] == ["mina", "omar"]


async def test_cache_example_sends_one_request():
    example = run_path("examples/caching/run.py")
    calls = []
    user = example["UserDetail"](name="Mina", age=32)
    async with connected("https://example.invalid", False, chat_reply(calls, user)) as sdk:
        result = example["extract_twice"](sdk)
        assert isinstance(result, type(user)) and result.model_dump() == user.model_dump()
    assert len(calls) == 1


async def test_citation_example_keeps_source_text_and_treats_patterns_literally(monkeypatch):
    example = run_path("examples/citation_with_extraction/citation_fuzzy_match.py")
    ask = example["ask_ai"]
    question, source = "Where did Mina study?", "Mina studied at Waterloo."
    generated = example["QuestionAnswer"](
        question=question,
        answer=[
            {"statement": "at Waterloo", "substring_quotes": ["Waterlo0"]},
            {"statement": "elsewhere", "substring_quotes": [".*"]},
        ],
    )
    async with connected("https://example.invalid", False, chat_reply([], generated)) as sdk:
        monkeypatch.setitem(ask.__globals__, "OpenAI", lambda: nullcontext(sdk))
        assert ask(question, source).model_dump()["answer"] == [
            {"statement": "at Waterloo", "substring_quotes": ["Waterloo"]}
        ]


def test_sql_example_keeps_database_id_out_of_the_prompt():
    sqlmodel = pytest.importorskip("sqlmodel")
    example = run_path("examples/sqlmodel/run.py")
    engine = sqlmodel.create_engine("sqlite://")
    sqlmodel.SQLModel.metadata.create_all(engine)
    try:
        hero = example["Hero"](name="Nova", power_level=7)
        assert "id" not in type(hero).model_json_schema()["properties"]
        with sqlmodel.Session(engine) as session:
            assert example["save"](hero, session).id == 1
        with sqlmodel.Session(engine) as session:
            assert session.get(example["HeroRow"], 1).name == "Nova"
    finally:
        engine.dispose()


def guide(name, monkeypatch, module, **exports):
    """Load one documented example, substituting only its optional integration."""
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(**exports))
    (example,) = find_examples(Path("docs/examples", name + ".md"))
    result = {"__name__": name}
    exec(compile(example.source, str(example.path), "exec"), result)
    return result


async def test_tracing_binds_the_original_async_client(monkeypatch):
    wrap = Mock(side_effect=lambda client: client)
    scope = guide("batch_classification_langsmith", monkeypatch, "langsmith.wrappers", wrap_openai=wrap)
    labels = scope["Labels"](topics=["email"])
    calls = []
    async with connected("https://example.invalid", True, chat_reply(calls, labels)) as sdk:
        scope["AsyncOpenAI"] = lambda: nullcontext(sdk)
        (result,) = await scope["classify"](["Find mail"])
        assert isinstance(result, type(labels)) and result.topics == ["email"]
        wrap.assert_called_once_with(sdk)
    assert len(calls) == 1


def test_clip_indices_are_bounded_by_the_supplied_transcript(monkeypatch):
    scope = guide("youtube_clips", monkeypatch, "youtube_transcript_api", YouTubeTranscriptApi=Mock())
    clip = scope["Clip"]
    data = {"title": "Introduction", "first": 0, "last": 2}
    assert clip.model_validate(data, context={"count": 3}).last == 2
    with pytest.raises(ValidationError, match="caption"):
        clip.model_validate(data, context={"count": 2})
