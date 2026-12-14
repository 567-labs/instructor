"""The Google SDK accepts dicts and config objects with the same precedence."""

from copy import deepcopy
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import example, given, settings, strategies as st
from pydantic import BaseModel

from instructor import Mode, Provider
from instructor.v2.core.registry import mode_registry
from instructor.v2.providers.genai import utils
from tests._models import turn

types = pytest.importorskip("google.genai.types")


class Price(BaseModel):
    amount: Decimal
    rank: int | str
    comment: str | None


budgets = st.one_of(st.none(), st.integers(-1, 32768))
modes = pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.JSON])
models = pytest.mark.parametrize("model", [Price, None])


@pytest.mark.parametrize("config", [dict, SimpleNamespace, types.GenerateContentConfig])
@example(configured=None, override=None, pinned=False)
@example(configured=1024, override=2048, pinned=True)
@given(configured=budgets, override=budgets, pinned=st.booleans())
def test_config_precedence(config, configured, override, pinned):
    """b31ffee1, 00493462, 5ac647fc, 125ae734. Keep labels and honor explicit thinking budgets, including zero."""
    thinking, automatic = dict, True
    if config is types.GenerateContentConfig:
        thinking, automatic = types.ThinkingConfig, types.AutomaticFunctionCallingConfig(disable=False)
    user = {"automatic_function_calling": automatic, "labels": {"env": "prod"}, "cached_content": "caches/user"}
    if configured is not None:
        user["thinking_config"] = thinking(thinking_budget=configured)
    explicit = {} if override is None else {"thinking_config": thinking(thinking_budget=override)}
    kwargs = dict(config=config(**user), **explicit)
    base = {"labels": {"key": "base"}, "cached_content": "caches/base"} if pinned else {}
    original = deepcopy((kwargs, base))
    expected = user | base | explicit
    result = utils.update_genai_kwargs(kwargs, base)
    assert (kwargs, base) == original
    assert result == expected
    assert type(result["automatic_function_calling"]) is type(automatic)


@given(st.integers(0, 10), st.booleans(), st.text(max_size=24))
def test_generation_aliases_preserve_values_without_mutating_the_source(n, optional, stop):
    """e495d969. Both Google APIs translate chat options without weakening safety settings."""
    same = dict(temperature=n / 10, top_p=n / 10, seed=n, presence_penalty=n / 10, frequency_penalty=n / 10)
    count = n if optional else None
    opts = dict(same, max_tokens=count, n=count, stop=[stop])
    before = deepcopy(opts)
    config = utils.update_genai_kwargs({"generation_config": opts}, {})
    assert opts == before
    limits = dict(max_output_tokens=n, candidate_count=n) if optional else {}
    assert config == dict(same, **limits, stop_sequences=[stop])
    category = types.HarmCategory.HARM_CATEGORY_HATE_SPEECH
    threshold = types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE
    request = dict(
        generation_config=opts, max_tokens=2000, safety_settings={category: threshold}, messages=turn("text")
    )
    original = deepcopy(request)
    merged = utils.update_genai_kwargs(request, {})
    assert request == original
    expected = [dict(category=category, threshold=threshold)]
    assert merged == dict(config, max_output_tokens=2000, safety_settings=expected)


def _sampling_options(source, resource, temp, tokens, safety):
    config: dict[str, Any] = {"labels": {"cost-center": "123"}}
    options: dict[str, Any] = {
        "messages": [{"role": "system", "content": "rules"}, {"role": "user", "content": "quote"}],
        "generation_config": {"temperature": temp / 100, "seed": 0, "max_tokens": tokens},
        "thinking_config": {"thinking_budget": temp},
        "n": 1,
        "stop": ["END"],
        "top_p": 0.7,
        "presence_penalty": 0.1,
        "frequency_penalty": 0.2,
    }
    entry = types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_ONLY_HIGH")
    thresholds = None
    if safety != "none":
        thresholds = [entry]
        options["safety_settings"] = {"list": thresholds, "mapping": {entry.category: entry.threshold}}[safety]
    options["config"] = config
    if resource:
        options["cached_content"] = "caches/lower-priority"
    target = options if source == "top" else config
    target["cached_content"] = resource
    if source == "native":
        config["max_output_tokens"] = tokens + 1
        options["thinking_config"] = types.ThinkingConfig(thinking_budget=temp)
        options["config"] = types.GenerateContentConfig(**config)
    return options, config, thresholds


@modes
@models
@pytest.mark.parametrize("source", ["native", "dict", "top"])
@settings(max_examples=18)
@example(None, 0, 25, 16, "none")
@example(None, 30, 0, 64, "list")
@given(
    st.none() | st.integers(0, 10000).map("caches/{}".format),
    st.integers(0, 100),
    st.integers(0, 100),
    st.integers(1, 500),
    st.sampled_from(["none", "list", "mapping"]),
)
def test_request_owns_its_schema_but_never_changes_reusable_options(
    mode, model, source, resource, temp, override, tokens, safety
):
    """e72ac077, 5b9a641a, 142be680, f539bf2b, 00493462 and #2366. Options and sampling overrides are request-local."""
    options, config, thresholds = _sampling_options(source, resource, temp, tokens, safety)
    instruction = "rules\n\n" if resource is None else None
    before = deepcopy(options)
    prepare = mode_registry.get_handlers(Provider.GENAI, mode).request_handler
    for overrides in ({"temperature": override / 100, "max_tokens": 16}, {}):
        schema, result = prepare(model, options | overrides)
        assert options == before
        assert set(result) == {"contents", "config"}
        (turn,) = result["contents"]
        assert (turn.role, turn.parts[0].text) == ("user", "quote")
        native = result["config"]
        assert isinstance(native, types.GenerateContentConfig)
        assert (native.safety_settings, native.thinking_config.thinking_budget) == (thresholds, temp)
        assert (native.cached_content, native.system_instruction) == (resource, instruction)
        assert native.labels == {"cost-center": "123"}
        assert native.temperature == overrides.get("temperature", temp / 100)
        assert (native.seed, native.candidate_count, native.stop_sequences) == (0, 1, ["END"])
        assert native.max_output_tokens == config.get("max_output_tokens", overrides.get("max_tokens", tokens))
        assert (native.top_p, native.presence_penalty, native.frequency_penalty) == (0.7, 0.1, 0.2)
        match mode, model, resource:
            case _, None, _:
                assert schema is native.response_schema is None
            case Mode.JSON, _, _:
                assert schema is not None
                assert issubclass(schema, Price)
                assert native.response_schema == schema.model_json_schema()
                assert native.response_mime_type == "application/json"
            case Mode.TOOLS, _, None:
                assert native.tools[0].function_declarations[0].name == model.__name__
                assert native.tool_config.function_calling_config.allowed_function_names == [model.__name__]
                continue
        assert native.tools is native.tool_config is None


@given(st.integers(0, 6))
def test_nested_unions_and_decimal_remain_representable(depth):
    """59fb9850, a3ca7053. Collapse Optional alone, preserve all other alternatives."""
    source = Price.model_json_schema()
    for _ in range(depth):
        source = {"type": "array", "items": source}
    original = deepcopy(source)
    result = utils.map_to_gemini_function_schema(source)
    assert source == original
    for _ in range(depth):
        result = result["items"]
    fields = result["properties"]
    assert fields["comment"] == {"type": "string", "nullable": True}
    for field, numeric in (("amount", "number"), ("rank", "integer")):
        assert [item["type"] for item in fields[field]["anyOf"]] == [numeric, "string"]


@modes
@models
@pytest.mark.parametrize("config_type", [dict, types.GenerateContentConfig])
@given(st.integers(0, 100), st.integers(0, 1000), st.booleans())
@settings(max_examples=16)
def test_native_contents_preserve_configured_safety_and_sampling(
    mode, model, config_type, sample, budget, null_override
):
    """5debbd70, 8b8f48a7. Never replace a caller threshold with a weaker default."""
    threshold = types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_LOW_AND_ABOVE")
    thinking = types.ThinkingConfig(thinking_budget=budget)
    options = config_type(safety_settings=[threshold], temperature=sample / 100, thinking_config=thinking)
    turns = [types.Content(role="user", parts=[types.Part.from_text(text="extract")])]
    kwargs: dict[str, Any] = dict(contents=turns, config=options)
    if null_override:
        kwargs["safety_settings"] = None
    original = deepcopy(kwargs)
    _, request = mode_registry.get_handlers(Provider.GENAI, mode).request_handler(model, kwargs)
    assert kwargs == original
    assert request["contents"] == turns
    config = request["config"]
    assert config.safety_settings == [threshold]
    assert config.temperature == sample / 100
    assert config.thinking_config.thinking_budget == budget


@given(st.booleans(), st.sets(st.sampled_from(list(types.HarmCategory))))
@settings(max_examples=24)
def test_genai_sends_only_explicit_categories_even_with_images(images, requested):
    """3b692a7d, 22a5bdce. The presence of an image never adds image-only categories."""
    image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC1lEQVR42mP8/x8AAwMCAO6q0S8AAAAASUVORK5CYII="
    settings = dict.fromkeys(requested, types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE)
    options = dict(messages=turn(["describe", image] if images else "text"), safety_settings=settings)
    _, request = utils.handle_genai_tools(Price, options, autodetect_images=images)
    assert {entry.category: entry.threshold for entry in request["config"].safety_settings} == settings
    if images:
        assert request["contents"][0].parts[-1].inline_data.mime_type == "image/png"


@given(st.lists(st.text(alphabet="xyz 雪", min_size=1, max_size=14), min_size=1, max_size=6), st.booleans())
def test_system_text_blocks_are_preserved_by_both_google_sdks(parts, native):
    """c3ff3356, aee5250f. Preserve list turns and reject unsupported system templates."""
    blocks = [{"type": "text", "text": part} for part in parts] if native else parts
    system: Any = {"role": "system", "content": [{"type": "image_url"}, {"type": "text", "text": 42}, False, *blocks]}
    turns: Any = [system, *turn(parts), {"role": "system", "content": None}, {"role": "system", "content": "end"}]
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
    assert utils.transform_to_gemini_prompt([]) == []
    assert turns == before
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
    assert (config.response_schema, config.response_json_schema) == (Price.model_json_schema(), None)
    assert (config.cached_content, config.system_instruction) == ("caches/user", None)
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
    assert partial is not Price
    assert utils._wrap_streaming_model(Price, True) is utils._wrap_streaming_model(partial, True) is partial
