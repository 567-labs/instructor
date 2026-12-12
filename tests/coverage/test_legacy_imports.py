"""Historical import paths resolve to the supported implementation."""

from importlib import import_module, reload

import pytest


def test_legacy_dsl_modules_keep_their_v2_exports() -> None:
    exports = [
        ("citation", "CitationMixin"),
        ("json_tracker", "JsonCompleteness"),
        ("maybe", "Maybe"),
        ("parallel", "ParallelModel"),
        ("simple_type", "is_simple_type"),
    ]
    for module_name, symbol in exports:
        legacy = import_module(f"instructor.dsl.{module_name}")
        current = import_module(f"instructor.v2.dsl.{module_name}")
        assert getattr(legacy, symbol) is getattr(current, symbol)

    legacy_calls = import_module("instructor.function_calls")
    current_calls = import_module("instructor.processing.function_calls")
    assert legacy_calls.ResponseSchema is current_calls.ResponseSchema


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_legacy_exceptions_and_hooks_warn_and_keep_their_exports() -> None:
    with pytest.warns(DeprecationWarning, match="instructor.exceptions"):
        exceptions = reload(import_module("instructor.exceptions"))
    assert exceptions.InstructorRetryException is import_module("instructor.core.exceptions").InstructorRetryException
    assert "InstructorRetryException" in exceptions.__all__

    hooks = import_module("instructor.hooks")
    assert not hasattr(hooks, "__path__") and not hasattr(hooks, "missing_hook")
    with pytest.warns(DeprecationWarning, match="instructor.core.hooks.Hooks"):
        hook_type = hooks.__getattr__("Hooks")
    assert hook_type is import_module("instructor.core.hooks").Hooks


def test_legacy_provider_and_utility_lazy_exports_have_clear_missing_errors() -> None:
    providers = import_module("instructor.providers")
    providers.__dict__.pop("from_openai", None)
    exported = providers.__getattr__("from_openai")
    current = import_module("instructor.v2.providers.openai.client")
    assert exported is current.from_openai
    assert providers.from_openai is exported

    with pytest.raises(AttributeError, match="missing_provider"):
        providers.__getattr__("missing_provider")

    compat = import_module("instructor.providers._compat")
    from instructor.providers.openai import utils as legacy_tools

    assert not hasattr(legacy_tools, "__path__")
    resolved = compat.resolve_provider_attr("openai", ("handlers", "client"), "from_openai")
    assert resolved is current.from_openai
    assert compat.make_getattr("openai", ("client",))("from_openai") is resolved
    with pytest.raises(AttributeError, match="missing_factory"):
        compat.resolve_provider_attr("openai", ("handlers",), "missing_factory")

    utils = import_module("instructor.utils")
    gemini_utils = import_module("instructor.v2.providers.gemini.utils")
    anthropic_handlers = import_module("instructor.v2.providers.anthropic.handlers")
    assert utils.__getattr__("map_to_gemini_function_schema") is gemini_utils.map_to_gemini_function_schema
    assert utils.__getattr__("combine_system_messages") is anthropic_handlers.combine_system_messages
    with pytest.raises(AttributeError, match="missing_utility"):
        utils.__getattr__("missing_utility")
