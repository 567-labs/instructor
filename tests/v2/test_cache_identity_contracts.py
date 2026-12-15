"""Cache identity must preserve validation policy semantics."""

from __future__ import annotations

import json
from enum import Enum
from typing import Any

import pytest
from pydantic import BaseModel, Field

from instructor.cache import make_request_cache_key


class Answer(BaseModel):
    value: int


def key(context: dict[str, Any]) -> str | None:
    return make_request_cache_key(
        request={"model": "local"},
        args=(),
        response_model=Answer,
        provider="openai",
        mode="json",
        namespace="contract",
        context=context,
        strict=True,
    )


@pytest.mark.parametrize("mapping_key", [1, False, None, 1.5])
def test_context_mapping_keys_do_not_alias_json_strings(mapping_key: Any) -> None:
    typed = {"policy": {mapping_key: "allowed"}}
    stringified = json.loads(json.dumps(typed))
    typed_key = key(typed)
    string_key = key(stringified)
    assert string_key is not None
    # JSON stringifies these keys; bypass caching rather than alias a policy.
    assert typed_key is None


def test_context_mapping_order_does_not_change_identity() -> None:
    first = key({"policy": {"a": 1, "b": 2}})
    assert first is not None
    assert first == key({"policy": {"b": 2, "a": 1}})


@pytest.mark.parametrize("container", [list, tuple])
def test_context_mapping_keys_inside_sequences_bypass_cache(container: Any) -> None:
    assert key({"policy": container([{1: "allowed"}])}) is None


@pytest.mark.parametrize("value", [object(), float("nan"), float("inf")])
def test_unsupported_context_keeps_bypassing_cache(value: Any) -> None:
    assert key({"policy": value}) is None


def test_cyclic_context_bypasses_cache() -> None:
    context: dict[str, Any] = {}
    context["self"] = context
    assert key(context) is None


@pytest.mark.parametrize("nested", [False, True])
def test_context_models_with_excluded_fields_bypass_cache(nested: bool) -> None:
    class Policy(BaseModel):
        allowed: int = Field(exclude=True)

    first = Policy(allowed=1)
    second = Policy(allowed=2)
    assert first.model_dump(mode="json") == second.model_dump(mode="json")
    assert key({"policy": [first] if nested else first}) is None
    assert key({"policy": [second] if nested else second}) is None


def test_context_tuples_do_not_alias_lists() -> None:
    assert key({"policy": {"allowed": (1, 2)}}) is None
    assert key({"policy": {"allowed": [1, 2]}}) is not None


def test_context_string_enums_do_not_alias_plain_strings() -> None:
    class PolicyName(str, Enum):
        ALLOWED = "allowed"

    assert key({"policy": PolicyName.ALLOWED}) is None
    assert key({"policy": "allowed"}) is not None


def test_context_string_enum_keys_bypass_cache() -> None:
    class PolicyName(str, Enum):
        ALLOWED = "allowed"

    assert key({"policy": {PolicyName.ALLOWED: True}}) is None
    assert key({"policy": {"allowed": True}}) is not None


def test_json_context_does_not_reuse_a_legacy_lossy_policy_key() -> None:
    # v2 used this key for both a plain empty policy and a Pydantic policy
    # whose allowed field was excluded from serialization.
    legacy_key = "d958c61e86d45899a301e12af88344d1b516f432c3ea9b49b2c9e78fa25cd839"
    current_key = key({"policy": {}})
    assert current_key is not None
    assert current_key != legacy_key
