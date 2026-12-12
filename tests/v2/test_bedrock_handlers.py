"""Converse round trips, request ownership and native strict schemas."""

import json
from copy import deepcopy
from typing import Annotated, Any, cast

import pytest
from hypothesis import example, given, settings, strategies as st
from pydantic import BaseModel, Field, create_model

from instructor import Mode, Provider
from instructor.v2.core.errors import ConfigurationError
from instructor.v2.core.registry import mode_registry
from tests._models import User
from tests.coverage._bedrock import Answer, response, text_response, tool_response
from tests.coverage._streams import partition
from tests.v2._answers import Address


class Message(BaseModel):
    text: str = Field(alias="wire")


class Profile(BaseModel):
    user: User
    addresses: list[Address]


class FreeFormMetadata(BaseModel):
    metadata: dict[str, str]


class AnyOfConstrainedResponse(BaseModel):
    value: Annotated[int, Field(ge=0)] | str


TOOLS = (Mode.TOOLS, Mode.TOOLS_STRICT)
NATIVE = (Mode.JSON_SCHEMA, Mode.TOOLS_STRICT)
USER = {"role": "user", "content": "Extract"}
FORCED = {"tool": {"name": "Answer"}}


def handler(mode):
    return mode_registry.get_handlers(Provider.BEDROCK, mode)


def prepare(mode, target, **kwargs):
    kwargs.setdefault("messages", [USER])
    original = deepcopy(kwargs)
    model, options = handler(mode).request_handler(target, kwargs)
    assert (model is None) == (target is None)
    assert kwargs == original
    return options


def strict_schema(mode, target):
    options = prepare(mode, target)
    if mode == Mode.TOOLS_STRICT:
        spec = options["toolConfig"]["tools"][0]["toolSpec"]
        assert spec["strict"] is True and spec["name"] == target.__name__
        return spec["inputSchema"]["json"]
    output = options["outputConfig"]["textFormat"]
    schema = output["structure"]["jsonSchema"]
    assert output["type"] == "json_schema" and schema["name"] == target.__name__
    return json.loads(schema["schema"])


@pytest.mark.parametrize("mode", [*TOOLS, Mode.MD_JSON, Mode.JSON_SCHEMA])
@given(st.text(max_size=32))
@settings(max_examples=20)
def test_raw_requests_preserve_converse_blocks_and_normalize_once(mode, text):
    """1436d873, 9acf3008, 3eebbf87. Native tool exchanges survive conversion."""
    use = {"toolUseId": "t1", "name": "weather", "input": {"city": text}}
    result = {"toolUseId": "t1", "content": [{"text": text}]}
    turns = [
        USER,
        {"role": "assistant", "content": [{"toolUse": use}]},
        {"role": "user", "content": [{"toolResult": result}]},
    ]
    system = [{"text": "Be brief"}, {"text": text}]
    request = prepare(mode, None, model="m", messages=turns, system=system)
    assert request == {
        "modelId": "m",
        "system": system,
        "messages": [{"role": "user", "content": [{"text": "Extract"}]}, *turns[1:]],
    }
    assert prepare(mode, None, **request) == request


@pytest.mark.parametrize("mode", TOOLS)
@example(model="other", config={"toolChoice": {"auto": {}}}, thinking=None)
@given(
    model=st.sampled_from(
        [
            "other",
            "us.anthropic.claude-opus-5-5",
            "global.anthropic.claude-fable-5-2",
            "global.anthropic.claude-opus-5-5",
            "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-opus-5-5",
        ]
    ),
    thinking=st.sampled_from([None, "adaptive", "enabled", "disabled"]),
    config=st.sampled_from(
        [None, {}, {"tools": []}, {"toolChoice": {"auto": {}}}, {"toolChoice": {"any": {}}}, {"toolChoice": FORCED}]
    ),
)
def test_explicit_tool_choice_wins_over_model_defaults(mode, model, config, thinking):
    """55414302, 87d36cc7, 9a6eb1d5, adbb5f5f. The model and thinking settings only affect defaults."""
    fields = {"thinking": {"type": thinking}} if thinking else {}
    default = FORCED if model == "other" and thinking in (None, "disabled") else {"auto": {}}
    tools = prepare(mode, Answer, model=model, toolConfig=config, additionalModelRequestFields=fields)["toolConfig"]
    assert tools is not config
    assert tools["toolChoice"] == (config or {}).get("toolChoice", default)
    assert tools["tools"][0]["toolSpec"]["name"] == "Answer"


@given(st.integers(1, 1000), st.integers(0, 1000), st.sampled_from(["top_k", "topK"]))
def test_native_options_win_without_mutating_inputs(max_tokens, top_k, alias):
    """adbb5f5f, 754e4fb8. Repeated aliases must not escape as invalid SDK parameters."""
    config = {"maxTokens": max_tokens}
    extra = {"thinking": {"type": "enabled"}}
    options = prepare(
        Mode.TOOLS,
        Answer,
        model="unused",
        modelId="native",
        **{alias: top_k},
        temperature=0.2,
        maxTokens=1,
        max_tokens=2,
        inferenceConfig=config,
        additionalModelRequestFields=extra,
    )
    assert options["modelId"] == "native"
    assert not {"maxTokens", "max_tokens", "top_k", "topK", "model"}.intersection(options)
    assert options["inferenceConfig"] == dict(config, temperature=0.2)
    assert options["additionalModelRequestFields"] == dict(extra, top_k=top_k)
    assert options["toolConfig"]["toolChoice"] == {"auto": {}}


def test_markdown_system_instruction_is_appended():
    options = prepare(Mode.MD_JSON, User, system=[{"text": "Existing"}])
    assert options["system"][0] == {"text": "Existing"}
    assert "User" in options["system"][1]["text"]
    assert options["messages"] == [{"role": "user", "content": [{"text": "Extract"}]}]


@pytest.mark.parametrize("mode", [*TOOLS, Mode.MD_JSON, Mode.JSON_SCHEMA])
def test_parser_and_retry_keep_the_original_turns(mode):
    reply = tool_response({"answer": 4}) if mode in TOOLS else text_response('{"answer":4}')
    h = handler(mode)
    assert h.response_parser(reply, Answer) == Answer(answer=4)
    with pytest.raises(ConfigurationError, match=f"Bedrock in {'TOOLS' if mode in TOOLS else mode.name} mode"):
        h.response_parser(reply, Answer, stream=True)
    original = {"messages": [USER]}
    retried = h.reask_handler(original, reply, ValueError("invalid"))
    assert original == {"messages": [USER]}
    assert retried["messages"][:2] == [USER, reply["output"]["message"]]
    assert "invalid" in str(retried["messages"][-1])


@given(st.integers(0, 12), st.integers(-999, 999))
def test_tool_selection_and_retry_cover_every_invocation(extras, value):
    calls = [{"toolUse": {"toolUseId": f"t{i}", "name": "search", "input": {}}} for i in range(extras)]
    reply = response(*calls, {"toolUse": {"toolUseId": "last", "name": "Answer", "input": {"answer": value}}})
    policy = handler(Mode.TOOLS)
    assert policy.response_parser(reply, Answer) == Answer(answer=value)
    assistant, user = policy.reask_handler({}, reply, ValueError("try again"))["messages"]
    ids = [b["toolUse"]["toolUseId"] for b in assistant["content"]]
    results = [b["toolResult"] for b in user["content"]]
    assert [r["toolUseId"] for r in results] == ids
    assert all(r["status"] == "error" and "try again" in r["content"][0]["text"] for r in results)


@example("first\nsecond", True, [], "decoy")
@given(st.text(max_size=42), st.booleans(), st.lists(st.integers(0, 150), max_size=10), st.text(max_size=32))
def test_reasoning_before_plain_or_fenced_json(text, fenced, cuts, before):
    """394fe2a3, aea93656. Ignore reasoning blocks and decoy JSON in think tags."""
    value = json.dumps({"wire": text})
    payload = f"```json\n{value}\n```" if fenced else value
    reasoning = {"reasoningContent": {"reasoningText": {"text": before}}}
    fragments = partition('<think>Discard {"wire":"decoy"}\nand {oops}.</think>\n' + payload, cuts)
    earlier = json.dumps({"wire": before})
    # Two independent blocks select the first answer. A single block selects its final JSON.
    for parts, expected in ((fragments, text), ([earlier + "\n" + payload], text), ([earlier, payload], before)):
        reply = response(reasoning, *({"text": part} for part in parts))
        result = handler(Mode.MD_JSON).response_parser(reply, Message)
        assert isinstance(result, Message) and result.text == expected


@pytest.mark.parametrize("mode", NATIVE)
def test_native_modes_enforce_nested_objects(mode):
    schema = strict_schema(mode, Profile)
    for obj in (schema, schema["$defs"]["User"], schema["$defs"]["Address"]):
        assert obj["additionalProperties"] is False
    profile = Profile(user=User(name="Ada", age=37), addresses=[Address(city="London")])
    if mode == Mode.JSON_SCHEMA:
        parsed = handler(mode).response_parser(text_response(profile.model_dump_json()), Profile)
        assert parsed == profile
    with pytest.raises(ConfigurationError, match="free-form mappings"):
        strict_schema(mode, FreeFormMetadata)
    with pytest.raises(ConfigurationError, match=r"`minimum`.*\$\.properties\.value\.anyOf\[0\]"):
        strict_schema(mode, AnyOfConstrainedResponse)


CONSTRAINTS = {
    "minimum": (int, "ge"),
    "maximum": (int, "le"),
    "multipleOf": (int, "multiple_of"),
    "minLength": (str, "min_length"),
    "maxLength": (str, "max_length"),
    "minItems": (list[str], "min_length"),
}


@pytest.mark.parametrize("mode", NATIVE)
@pytest.mark.parametrize("keyword", CONSTRAINTS)
@settings(max_examples=18)
@given(bound=st.integers(2, 100))
def test_only_schema_positions_reject_constraints(mode, keyword, bound):
    """ea7e9cde, 80f744be, 94850802. A property can itself be called minItems."""
    value_type, arg = CONSTRAINTS[keyword]
    field = Field(**cast(dict[str, Any], {arg: bound}))
    inner = create_model("Bounded", value=(value_type, field))
    outer = create_model("Nested", nested=(inner, ...))
    with pytest.raises(ConfigurationError) as exc:
        strict_schema(mode, outer)
    assert f"`{keyword}`" in str(exc.value)
    assert "$.$defs.Bounded.properties.value" in str(exc.value)
    custom = create_model("Custom", value=(list[int], Field(json_schema_extra={keyword: bound})))
    with pytest.raises(ConfigurationError, match=keyword):
        strict_schema(mode, custom)
    named = create_model("Named", **cast(dict[str, Any], {keyword: (str, ...)}))
    aliased = create_model("Aliased", value=(str, Field(alias=keyword)))
    for record in (named, aliased):
        assert keyword in strict_schema(mode, record)["properties"]


def test_locked_sdk_exposes_native_converse_shapes():
    from botocore.session import Session

    service = Session().get_service_model("bedrock-runtime")
    fields = cast(Any, service.operation_model("Converse").input_shape).members
    tools = fields["toolConfig"].members["tools"]
    assert "outputConfig" in fields
    assert "strict" in tools.member.members["toolSpec"].members
