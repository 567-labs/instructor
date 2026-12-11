"""Regression properties for raw blocks, strict variables and sandboxing.

f6781717, 757acf18, b869047e, 9368ad9f, f536202e.
"""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hypothesis import given, strategies as st
from jinja2 import Template, UndefinedError
from jinja2.sandbox import SecurityError

from instructor import Mode
from instructor.v2.core.templating import _short_template, apply_template, handle_templating, process_message


@given(st.text(alphabet="0123456789ABCDEF_{}é🦊"))
def test_raw_blocks_are_literal_and_context_is_single_pass(name: str) -> None:
    content = "{% raw %}{{ example }}{% endraw %} {{ name }}"
    req = {"messages": [{"role": "user", "content": content}]}
    result = handle_templating(req, Mode.TOOLS, context={"name": name})
    assert result["messages"][0]["content"] == "{{ example }} " + name
    assert req["messages"][0]["content"] == content
    with pytest.raises(UndefinedError):
        handle_templating(req, Mode.TOOLS, context={"other": name})


def test_cached_template_keeps_neither_values_nor_permissions() -> None:
    class Secret:
        pass

    obj = Secret()
    ref = weakref.ref(obj)
    apply_template("{{ obj }}", {"obj": obj})
    del obj
    gc.collect()
    assert ref() is None
    for _ in range(2):
        with pytest.raises(SecurityError):
            apply_template("{{ obj.__class__ }}", {"obj": 42})


def test_render_context_is_private_under_concurrency() -> None:
    def render(n: int) -> str:
        return apply_template("request {{ id }}", {"id": n})

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(render, range(64))) == [f"request {i}" for i in range(64)]


def test_large_templates_bypass_cache() -> None:
    before = _short_template.cache_info()
    assert apply_template("x" * 4096 + "{{ n }}", {"n": 1}) == "x" * 4096 + "1"
    assert _short_template.cache_info() == before


def test_native_file_and_empty_turn_are_opaque() -> None:
    from google.genai import types

    from instructor import Provider

    file = types.File(name="files/ABC", display_name="{{ private }}")
    assert process_message(file, {"id": 42}, Provider.GENAI) is file
    empty = SimpleNamespace(parts=[])
    assert process_message(empty, {"id": 42}, Provider.VERTEXAI) is empty


@given(st.text(alphabet=st.characters(exclude_characters="{")))
def test_plain_text_matches_jinja_whitespace_rules(text):
    assert apply_template(text, {}) == dedent(Template(text).render())


@given(suffix=st.from_regex("[a-z]{1,12}", fullmatch=True))
def test_templates_cannot_read_private_object_attributes(suffix):
    """b869047e. Template lookup must stay inside the Jinja sandbox."""
    name = "_" + suffix
    with pytest.raises(SecurityError):
        apply_template("{{ obj[name] }}", {"name": name, "obj": SimpleNamespace(**{name: "secret"})})


@given(name=st.text(alphabet="abĕ {}012"))
def test_chat_adapters_only_render_their_text_fields(name):
    """9368ad9f. Render Cohere's current turn and its history with the same context."""
    from instructor.v2.providers.cohere import templating as cohere
    from instructor.v2.providers.openai import templating as openai

    source, context = "Hi {{ name }}", {"name": name}
    for adapter, key in [(openai, "content"), (cohere, "message")]:
        render = Mock(wraps=apply_template)
        for value in (None, [{"type": "text", "text": source}], source):
            turn = {key: value}
            assert adapter.process_message(turn, context, render) is turn
            assert turn[key] == ("Hi " + name if value == source else value)
        assert adapter.process_message({}, context, render) == {}
        render.assert_called_once_with(source, context)
    request = {"message": source, "chat_history": [{"message": source}]}
    result = handle_templating(request, Mode.COHERE_TOOLS, context=context)
    assert result["message"] == result["chat_history"][0]["message"] == "Hi " + name
    assert request == {"message": source, "chat_history": [{"message": source}]}
