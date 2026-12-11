"""The Google SDK accepts dicts and config objects with the same precedence."""

from copy import deepcopy
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import example, given, settings, strategies as st
from pydantic import BaseModel

from instructor.mode import Mode
from instructor.utils.providers import Provider
from instructor.v2.core.registry import mode_registry
from instructor.v2.providers.gemini import utils

types = pytest.importorskip("google.genai.types")


class Price(BaseModel):
    amount: Decimal
    rank: int | str
    comment: str | None


budgets = st.one_of(st.none(), st.integers(-1, 32768))


@pytest.mark.parametrize("object_config", [False, True])
@example(configured=None, override=None, pinned=False)
@example(configured=1024, override=2048, pinned=True)
@given(configured=budgets, override=budgets, pinned=st.booleans())
def test_config_precedence(object_config, configured, override, pinned):
    """b31ffee1, 00493462, 5ac647fc, 125ae734. Keep labels and honor explicit thinking budgets, including zero."""
    user = {"automatic_function_calling": True, "labels": {"env": "prod"}, "cached_content": "caches/user"}
    if configured is not None:
        user["thinking_config"] = {"thinking_budget": configured}
    kwargs: dict[str, Any] = {"config": SimpleNamespace(**user) if object_config else user}
    if override is not None:
        kwargs["thinking_config"] = {"thinking_budget": override}
    original = deepcopy(kwargs)
    base = {"labels": {"key": "base"}, "cached_content": "caches/base"} if pinned else {}
    expected = dict(base or user)
    result = utils.update_genai_kwargs(kwargs, base)
    assert kwargs == original
    assert result["automatic_function_calling"] is True
    for key in ("labels", "cached_content"):
        assert result[key] == expected[key]
    budget = configured if override is None else override
    if budget is None:
        assert "thinking_config" not in result
    else:
        assert result["thinking_config"] == {"thinking_budget": budget}


@given(st.integers(0, 10), st.booleans(), st.text(max_size=24))
def test_generation_aliases_preserve_values_without_mutating_the_source(n, optional, stop):
    """e495d969. Both Google APIs translate chat options without weakening safety settings."""
    same = dict(temperature=n / 10, top_p=n / 10, seed=n, presence_penalty=n / 10, frequency_penalty=n / 10)
    opts = dict(same, max_tokens=n if optional else None, n=n if optional else None, stop=[stop])
    before = deepcopy(opts)
    config = utils.update_genai_kwargs({"generation_config": opts}, {})
    config.pop("safety_settings")
    limits = dict(max_output_tokens=n, candidate_count=n) if optional else {}
    assert config == dict(same, **limits, stop_sequences=[stop])
    category = types.HarmCategory.HARM_CATEGORY_HATE_SPEECH
    threshold = types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE
    request = dict(
        generation_config=opts,
        max_tokens=2000,
        safety_settings={category: threshold},
        messages=[{"role": "user", "content": "text"}],
    )
    original = deepcopy(request)
    legacy = utils.update_gemini_kwargs(request)
    assert request == original and legacy["generation_config"] == config
    assert "messages" not in legacy and legacy["contents"] == [{"role": "user", "parts": ["text"]}]
    assert len(legacy["safety_settings"]) >= 3 and legacy["safety_settings"][category] == threshold
    assert opts == before
    native = dict(top_k=n, stop_sequences=["X"], candidate_count=n + 1, max_output_tokens=1 + n)
    for kwargs in ({"generation_config": opts | native}, opts | native):
        assert utils.update_genai_kwargs(kwargs, None) == same | native
    assert utils.update_genai_kwargs({"stop": "END"}, None) == {"stop_sequences": ["END"]}


@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.JSON])
@pytest.mark.parametrize("model", [Price, None])
@pytest.mark.parametrize("source", ["native", "dict", "top"])
@settings(max_examples=12)
@example(cache=None, temp=0)
@given(cache=st.one_of(st.none(), st.integers(0, 10000)), temp=st.integers(0, 10))
def test_request_owns_its_schema_but_never_changes_reusable_options(mode, model, source, cache, temp):
    """e72ac077, 5b9a641a, 142be680 and #2366. Keep thinking and labels in the native config."""
    resource = None if cache is None else f"caches/{cache}"
    config: dict[str, Any] = {"labels": {"cost-center": "123"}}
    options: dict[str, Any] = {
        "messages": [{"role": "system", "content": "rules"}, {"role": "user", "content": "quote"}],
        "generation_config": {"temperature": temp / 10, "seed": 0},
        "thinking_config": {"thinking_budget": temp},
        "n": 1,
        "stop": ["END"],
        "max_tokens": 16,
        "top_p": 0.7,
        "presence_penalty": 0.1,
        "frequency_penalty": 0.2,
    }
    if source == "top":
        options["cached_content"] = resource
    else:
        config["cached_content"] = resource
        if resource:
            options["cached_content"] = "caches/lower-priority"
    options["config"] = types.GenerateContentConfig(**config) if source == "native" else config
    before = deepcopy(options)
    prepare = mode_registry.get_handlers(Provider.GENAI, mode).request_handler
    for overrides in ({"temperature": 0.25}, {}):
        schema, result = prepare(model, options | overrides)
        assert options == before
        assert set(result) == {"contents", "config"}
        assert len(result["contents"]) == 1
        turn = result["contents"][0]
        assert (turn.role, turn.parts[0].text) == ("user", "quote")
        native = result["config"]
        assert native.thinking_config.thinking_budget == temp
        assert native.cached_content == resource and native.labels == config["labels"]
        assert native.system_instruction == ("rules\n\n" if resource is None else None)
        assert native.temperature == overrides.get("temperature", temp / 10)
        assert (native.seed, native.candidate_count, native.max_output_tokens) == (0, 1, 16)
        assert (native.top_p, native.presence_penalty, native.frequency_penalty) == (0.7, 0.1, 0.2)
        assert native.stop_sequences == ["END"]
        if mode == Mode.TOOLS and model is not None and resource is None:
            assert native.tools[0].function_declarations[0].name == model.__name__
            assert native.tool_config.function_calling_config.allowed_function_names == [model.__name__]
        else:
            assert native.tools is None and native.tool_config is None
        if mode == Mode.JSON and model is not None:
            assert schema is not None and issubclass(schema, Price)
            assert native.response_schema is schema and native.response_mime_type == "application/json"


@given(st.integers(0, 6))
def test_nested_unions_and_decimal_remain_representable(depth):
    """59fb9850, a3ca7053. Collapse Optional alone, preserve all other alternatives."""
    source = Price.model_json_schema()
    for _ in range(depth):
        source = {"type": "array", "items": source}
    original = deepcopy(source)
    assert utils.verify_no_unions(source)
    result = utils.map_to_gemini_function_schema(source)
    assert source == original
    for _ in range(depth):
        result = result["items"]
    fields = result["properties"]
    assert fields["comment"] == {"type": "string", "nullable": True}
    for field, numeric in (("amount", "number"), ("rank", "integer")):
        assert [item["type"] for item in fields[field]["anyOf"]] == [numeric, "string"]


@pytest.mark.parametrize("mode", ["raw", "json", "tools"])
@pytest.mark.parametrize("native", [False, True])
@given(st.integers(0, 100), st.integers(0, 1000), st.booleans())
@settings(max_examples=16)
def test_safety_and_generation_options_survive_adding_a_response_model(mode, native, sample, budget, null_override):
    """5debbd70, 8b8f48a7. Never replace a caller threshold with a weaker default."""
    from instructor.v2.providers.genai.handlers import GenAIStructuredOutputsHandler, GenAIToolsHandler

    category = types.HarmCategory.HARM_CATEGORY_HARASSMENT
    limit = types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE
    threshold = types.SafetySetting(category=category, threshold=limit)
    options = {
        "safety_settings": [threshold],
        "temperature": sample / 100,
        "thinking_config": types.ThinkingConfig(thinking_budget=budget),
    }
    turns = [types.Content(role="user", parts=[types.Part.from_text(text="extract")])]
    kwargs: dict[str, Any] = {
        "contents": turns,
        "config": types.GenerateContentConfig(**options) if native else options,
    }
    if null_override:
        kwargs["safety_settings"] = None
    original = deepcopy(kwargs)
    handler = GenAIToolsHandler() if mode == "tools" else GenAIStructuredOutputsHandler()
    _, request = handler.prepare_request(None if mode == "raw" else Price, kwargs)
    assert kwargs == original
    assert request["contents"] == turns
    config = request["config"]
    assert config.safety_settings == [threshold]
    assert config.temperature == sample / 100
    assert config.thinking_config.thinking_budget == budget


@given(st.booleans(), st.sets(st.sampled_from(list(types.HarmCategory))))
@settings(max_examples=24)
def test_genai_only_sends_supported_categories_even_with_images(images, requested):
    """3b692a7d, 22a5bdce. The current SDK excludes image-only categories even for image requests."""
    image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC1lEQVR42mP8/x8AAwMCAO6q0S8AAAAASUVORK5CYII="
    categories = types.HarmCategory
    settings = dict.fromkeys(requested, types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE)
    _, request = utils.handle_genai_tools(
        Price,
        {
            "messages": [{"role": "user", "content": ["describe", image] if images else "text"}],
            "safety_settings": settings,
        },
        autodetect_images=images,
    )
    supported = {
        c
        for c in categories
        if c.name not in {"HARM_CATEGORY_UNSPECIFIED", "HARM_CATEGORY_JAILBREAK"}
        and not c.name.startswith("HARM_CATEGORY_IMAGE_")
    }
    assert {entry.category: entry.threshold for entry in request["config"].safety_settings} == {
        c: settings.get(c, types.HarmBlockThreshold.OFF) for c in supported
    }
    if images:
        assert request["contents"][0].parts[-1].inline_data.mime_type == "image/png"


@given(st.lists(st.text(alphabet="xyz 雪", min_size=1, max_size=14), min_size=1, max_size=6), st.booleans())
def test_system_text_blocks_are_preserved_by_both_google_sdks(parts, native):
    """c3ff3356, aee5250f. Preserve list turns and reject unsupported system templates."""
    blocks = [{"type": "text", "text": part} for part in parts] if native else parts
    system: Any = {"role": "system", "content": [{"type": "image_url"}, {"type": "text", "text": 42}, False, *blocks]}
    user: Any = {"role": "user", "content": parts}
    turns: Any = [system, user, {"role": "system", "content": None}, {"role": "system", "content": "end"}]
    before = deepcopy(turns)
    expected = "\n\n".join([*parts, "end"])
    assert utils.extract_genai_system_message([42, "raw", *turns]) == expected + "\n\n"
    assert utils.convert_to_genai_messages(turns) == [
        types.Content(role="user", parts=[types.Part(text=t) for t in parts])
    ]
    legacy: Any = [
        *turns,
        {"role": "tool", "tool_call_id": "1", "content": "private"},
        {"role": "assistant", "content": "ok"},
    ]
    assert utils.transform_to_gemini_prompt(legacy) == [
        {"role": "user", "parts": ["*" + expected + "*", *parts]},
        {"role": "model", "parts": ["ok"]},
    ]
    assert utils.transform_to_gemini_prompt([]) == [] and turns == before
    with pytest.raises(ValueError, match="At least one user message"):
        utils.extract_genai_system_message([system] * (1 + len(parts)))
    system["content"].append({"type": "text", "text": "{{\nvariable\n}}"})
    with pytest.raises(ValueError, match="Jinja templating"):
        utils.extract_genai_system_message(turns)


def test_native_aliases_do_not_compete_with_generated_schema_or_disable_safety():
    category = types.HarmCategory.HARM_CATEGORY_HARASSMENT
    limit = types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE
    options = {
        "cachedContent": "caches/user",
        "responseJsonSchema": {"type": "string"},
        "safetySettings": [{"category": category, "threshold": limit}],
        "thinkingConfig": {"thinkingBudget": 42},
    }
    _, result = utils.handle_genai_structured_outputs(Price, {"config": options})
    config = result["config"]
    assert config.response_schema is Price and config.response_json_schema is None
    assert config.cached_content == "caches/user" and config.system_instruction is None
    assert config.safety_settings[0].threshold == limit
    assert config.thinking_config.thinking_budget == 42
    raw = utils.update_genai_kwargs({"config": options, "thinking_config": {"thinking_budget": 3}}, None)
    assert raw["response_json_schema"] == {"type": "string"}
    assert raw["thinking_config"] == options["thinkingConfig"]


def test_streaming_keeps_list_envelope_and_reuses_partial_model():
    from instructor.v2.dsl.iterable import IterableModel

    tasks = IterableModel(Price)
    assert utils._wrap_streaming_model(tasks, True) is tasks
    partial = utils._wrap_streaming_model(Price, True)
    assert partial is not Price and utils._wrap_streaming_model(Price, True) is partial
    assert utils._wrap_streaming_model(partial, True) is partial
