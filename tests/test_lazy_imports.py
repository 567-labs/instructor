"""Check import boundaries without replacing modules in pytest's interpreter."""

import subprocess
import sys

import pytest
from hypothesis import given, settings, strategies as st

import instructor
from instructor.v2.core.provider_specs import FACTORIES


def probe(code: str, *args: str) -> None:
    subprocess.run([sys.executable, "-c", code, *args], check=True, timeout=30)


@pytest.mark.parametrize("symbol", ["from_provider", "Instructor", "AsyncInstructor", "Mode", "Partial", "Maybe"])
def test_core_symbols_load_without_openai(symbol):
    probe(
        """
import sys
import instructor

assert getattr(instructor, sys.argv[1]) is not None
assert not any(name.startswith("openai") for name in sys.modules)
""",
        symbol,
    )


@pytest.mark.parametrize("first,second", [("genai", "gemini"), ("gemini", "genai")])
@pytest.mark.parametrize("blocked", ["google.genai", "google.generativeai", ""])
def test_google_adapters_are_order_independent_and_need_no_sdk(first, second, blocked):
    probe(
        """
import sys
from importlib import import_module

if blocked := sys.argv[3]:
    sys.modules[blocked] = None
for provider in sys.argv[1:3]:
    import_module(f"instructor.v2.providers.{provider}.client")

from instructor.providers.gemini import utils as legacy
from instructor import utils
from instructor.v2.providers.gemini import utils as gemini
from instructor.v2.providers.genai import request

assert legacy.update_genai_kwargs is gemini.update_genai_kwargs
assert utils.update_genai_kwargs is request.update_genai_kwargs
assert not any(sys.modules.get(sdk) for sdk in ("google.genai", "google.generativeai"))
""",
        first,
        second,
        blocked,
    )


def test_cold_imports_and_selective_reload():
    probe("""
import sys
import instructor

def modules():
    return {m for m in sys.modules if m.split(".")[0] == "instructor"}

assert modules() == {"instructor"}
assert not any(name.startswith("openai") for name in sys.modules)
v2 = instructor.v2
assert modules() == {"instructor", "instructor.v2"}
assert instructor.Mode.TOOLS.value == "tool_call"
assert modules() == {"instructor", "instructor.v2", "instructor.v2.core", "instructor.v2.core.mode"}

from instructor import Maybe
from instructor.v2 import dsl, validation
assert dsl.Maybe is Maybe
assert not {"instructor.v2.dsl.partial", "instructor.v2.dsl.citation", "instructor.v2.dsl.iterable"} & modules()
assert not {"instructor.v2.validation.llm_validators", "instructor.v2.validation.async_validators"} & modules()
from instructor.v2 import auto_client
assert "instructor.v2.providers.bedrock.client" not in sys.modules
adapter = "instructor.v2.providers.openai.client"
assert adapter not in sys.modules
original = v2.from_openai
del sys.modules[adapter], sys.modules["instructor"]
import instructor
assert instructor.from_openai is sys.modules[adapter].from_openai
assert instructor.from_openai is not original

# Loading a sibling protocol must not re-register every OpenAI gateway.
registry, P, M = v2.mode_registry, v2.Provider, v2.Mode
def custom(**kw):
    return kw
registry.register(P.OPENAI, M.TOOLS, custom, custom, custom)
registry.get_handlers(P.OPENAI, M.JSON)
assert registry.get_handler(P.OPENAI, M.TOOLS) is custom
assert set(registry._handlers) == {(P.OPENAI, M.TOOLS), (P.OPENAI, M.JSON)}
""")


@given(st.sets(st.sampled_from(sorted({s.sdk_module for s in FACTORIES.values() if s.sdk_module}))))
@settings(max_examples=25)
def test_exports_match_each_subset_of_installed_sdks(available):
    """ee7e1260, bd1e3b90. Discovery preserves the optional top-level and full v2 exports."""
    from unittest.mock import patch

    from instructor.v2 import auto_client

    assert set(auto_client._PROVIDER_BUILDERS) == set(auto_client.supported_providers)
    assert FACTORIES.keys() <= set(instructor.v2.__all__)
    assert instructor.v2.from_zai is instructor.from_zai
    with patch.dict(vars(instructor)), patch("instructor._optional._available", available.__contains__):
        vars(instructor).pop("__all__", None)
        names = instructor.__all__
        assert set(names) & FACTORIES.keys() == {
            name for name, spec in FACTORIES.items() if spec.sdk_module in available
        }


def test_legacy_package_exports_and_submodules_resolve_to_the_same_objects():
    from instructor import batch, processing

    for package, child, symbol in ((batch, "models", "BatchStatus"), (processing, "response", "process_response")):
        lookup = vars(package)["__getattr__"]
        assert lookup(symbol) is getattr(lookup(child), symbol)
        assert all(lookup(name) is getattr(package, name) for name in package.__all__)


@given(st.permutations(("dsl", "validation", "processing")))
def test_legacy_facades_are_order_independent(order):
    """c2f61b48. Loading validators, schemas or DSL helpers must never create an import cycle."""
    probe(
        """
import sys
from importlib import import_module

for name in sys.argv[1:]:
    import_module("instructor." + name)
assert "pydantic" not in sys.modules

from instructor import dsl, processing, validation, v2
assert dsl.Maybe is v2.dsl.Maybe
assert validation.Validator is processing.Validator
assert processing.OpenAISchema is processing.function_calls.OpenAISchema
assert "instructor.v2.validation.llm_validators" not in sys.modules
from instructor.providers.openai.utils import function_tool
assert "instructor.v2.providers.openai.templating" not in sys.modules
assert "openai" not in sys.modules
""",
        *order,
    )
