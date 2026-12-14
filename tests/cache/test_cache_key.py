"""Legacy keys stay stable across representations but distinguish material changes."""

from datetime import date, datetime
from enum import Enum
from typing import Any

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel, Field, create_model

from instructor.cache import make_cache_key


def key(messages=(), response_model=None, **options):
    return make_cache_key(messages=messages, model="local", response_model=response_model, **options)


def test_equivalent_values_and_type_boundaries():
    class Settings(BaseModel):
        seed: int

    class Choice(Enum):
        FIRST = "first"

    assert key(Settings(seed=4)) == key({"seed": 4})
    assert key(Settings) == key(Settings.model_json_schema())
    assert key(Choice.FIRST) == key("first")
    values = [
        date(2026, 9, 4),
        "2026-09-04",
        datetime(2026, 9, 4),
        "2026-09-04T00:00:00",
        b"a",
        {"__instructor_bytes__": "61"},
        ["bytes", "61"],
        {1: "value"},
        {"1": "value"},
        True,
        1,
    ]
    assert len(set(map(key, values))) == len(values)


@given(st.dictionaries(st.text(), st.integers(), max_size=6))
@pytest.mark.parametrize("field", ["temperature", "config", "inferenceConfig", "extra_body"])
def test_generation_identity_tracks_nested_values_but_ignores_mapping_order(field, options):
    def setting(kwargs, enabled):
        return key(request_kwargs={field: {"chat_template_kwargs": kwargs, "enable_thinking": enabled}})

    assert setting(options, True) == setting(dict(reversed(options.items())), True) != setting(options, False)
    assert key(request_kwargs={field: None}) == key(request_kwargs={})
    with pytest.raises(TypeError, match="disable caching"):
        setting({"opaque": object()}, True)


@given(st.text())
def test_request_identity_is_separated_by_provider_account_and_hoisted_prompt(value):
    assert key() == key(system=None)
    for field in ("provider", "namespace", "system"):
        assert key(**{field: value}) != key(**{field: value + "!"})


def test_genai_generation_identity_ignores_transport_settings():
    types = pytest.importorskip("google.genai.types")
    config = {"temperature": 0.2, "seed": 4}
    transport = {**config, "http_options": {"headers": {"Authorization": "local"}}}
    for value in (transport, types.GenerateContentConfig(**config)):
        assert key(request_kwargs={"config": value}) == key(request_kwargs={"config": config})


def test_schema_identity_depends_on_shape_and_documentation():
    def record(field="name", doc="User profile", description="Given name"):
        # Fix the title so a differing model name cannot mask an ignored field.
        fields: dict[str, Any] = {field: (str, Field(description=description))}
        return create_model("User", __doc__=doc, **fields)

    original = key(response_model=record())
    assert key(response_model=record()) == original
    for model in (record("surname"), record(doc="Modified"), record(description="Family name")):
        assert key(response_model=model) != original
