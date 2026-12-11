"""Historical import paths resolve to the supported implementation."""

import importlib
import warnings
from typing import get_args

import pytest


def test_legacy_type_and_dsl_modules_keep_their_v2_exports() -> None:
    model_names = importlib.import_module("instructor._types._alias").ModelNames
    assert "gpt-4o" in get_args(model_names)
    assert "text-embedding-3-large" in get_args(model_names)

    exports = [
        ("citation", "CitationMixin"),
        ("json_tracker", "JsonCompleteness"),
        ("maybe", "Maybe"),
        ("parallel", "ParallelModel"),
        ("simple_type", "is_simple_type"),
    ]
    for module_name, symbol in exports:
        legacy = importlib.import_module(f"instructor.dsl.{module_name}")
        current = importlib.import_module(f"instructor.v2.dsl.{module_name}")
        assert getattr(legacy, symbol) is getattr(current, symbol)

    legacy_calls = importlib.import_module("instructor.function_calls")
    current_calls = importlib.import_module("instructor.processing.function_calls")
    assert legacy_calls.ResponseSchema is current_calls.ResponseSchema


def test_legacy_exceptions_and_hooks_warn_and_keep_their_exports() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exceptions = importlib.import_module("instructor.exceptions")
        exceptions = importlib.reload(exceptions)

    assert any("instructor.exceptions" in str(item.message) for item in caught)
    core_exceptions = importlib.import_module("instructor.core.exceptions")
    assert exceptions.InstructorRetryException is core_exceptions.InstructorRetryException
    assert "InstructorRetryException" in exceptions.__all__

    hooks = importlib.import_module("instructor.hooks")
    with pytest.warns(DeprecationWarning, match="instructor.core.hooks.Hooks"):
        hook_type = hooks.__getattr__("Hooks")
    assert hook_type is importlib.import_module("instructor.core.hooks").Hooks

    with pytest.warns(DeprecationWarning), pytest.raises(AttributeError, match="has no attribute 'missing_hook'"):
        hooks.__getattr__("missing_hook")


def test_legacy_provider_and_utility_lazy_exports_have_clear_missing_errors() -> None:
    providers = importlib.import_module("instructor.providers")
    providers.__dict__.pop("from_openai", None)
    exported = providers.__getattr__("from_openai")
    current = importlib.import_module("instructor.v2.providers.openai.client")
    assert exported is current.from_openai
    assert providers.from_openai is exported

    with pytest.raises(AttributeError, match="missing_provider"):
        providers.__getattr__("missing_provider")

    compat = importlib.import_module("instructor.providers._compat")
    from instructor.providers.openai import utils as legacy_tools

    assert not hasattr(legacy_tools, "__path__")
    resolved = compat.resolve_provider_attr("openai", ("handlers", "client"), "from_openai")
    assert resolved is current.from_openai
    assert compat.make_getattr("openai", ("client",))("from_openai") is resolved
    with pytest.raises(AttributeError, match="missing_factory"):
        compat.resolve_provider_attr("openai", ("handlers",), "missing_factory")

    utils = importlib.import_module("instructor.utils")
    gemini_utils = importlib.import_module("instructor.v2.providers.gemini.utils")
    anthropic_handlers = importlib.import_module("instructor.v2.providers.anthropic.handlers")
    assert utils.__getattr__("map_to_gemini_function_schema") is gemini_utils.map_to_gemini_function_schema
    assert utils.__getattr__("combine_system_messages") is anthropic_handlers.combine_system_messages
    with pytest.raises(AttributeError, match="missing_utility"):
        utils.__getattr__("missing_utility")
