"""Check the import contract in a fresh isolated interpreter against the wheel."""

import sys
from importlib.util import find_spec

import instructor
from instructor import batch, processing

assert instructor.Mode.TOOLS.value == "tool_call"
assert instructor.Provider.ANTHROPIC.value == "anthropic"
assert "BatchJob" in batch.__all__
assert "ResponseSchema" in processing.__all__
assert {"typing", "urllib.parse"}.isdisjoint(sys.modules)
assert callable(instructor.from_provider)
if sys.version_info >= (3, 11):
    assert "typing_extensions" not in sys.modules
assert instructor.RequestOptions(cache_ttl=10) == {"cache_ttl": 10}
assert instructor.Message(role="assistant") == {"role": "assistant"}
for provider in filter(find_spec, ("openai", "anthropic")):
    assert callable(getattr(instructor, f"from_{provider}"))
# Legacy entry points and pure helpers must stay independent of validation.
from instructor.core import Hooks, patch
from instructor.utils import extract_json_from_codeblock, is_async

assert patch is instructor.patch
assert Hooks is instructor.hooks.Hooks
assert not is_async(patch)
assert extract_json_from_codeblock("answer [1]") == "[1]"
assert instructor.BatchJob is batch.BatchJob
assert callable(batch.BatchJob.parse_from_string)
assert not {"instructor.v2.core.retry", "instructor.batch.request", "instructor.batch.processor"} & sys.modules.keys()
# Every registry export is usable without loading its provider or parsing engine.
from instructor.v2.core.provider_specs import PROVIDER_SPECS, PUBLIC_FACTORY_ATTRS

for name in PUBLIC_FACTORY_ATTRS:
    exported = getattr(instructor.v2, name)
    assert callable(exported) and exported is getattr(instructor, name), name
    assert exported.__name__ == name

sdk_modules = {s.sdk_module for s in PROVIDER_SPECS.values() if s.sdk_module}
eager = sdk_modules | {"pydantic", "tenacity", "jinja2", "requests", "typer", "httpx", "httpx2", "grpc", "jiter"}
assert eager.isdisjoint(sys.modules), eager.intersection(sys.modules)


# A native Anthropic schema supplies its own description.
from pydantic import BaseModel

from instructor.v2.providers.anthropic.schema import tool_schema


class Named(BaseModel):
    """Describe a count."""

    count: int


assert tool_schema(Named)["description"] == Named.__doc__
assert not {"docstring_parser", "instructor.v2.providers.openai.schema"}.intersection(sys.modules)


# Offline result parsing needs neither a provider backend nor a chat SDK.
backends = {f"instructor.batch.providers.{p}" for p in ("openai", "anthropic", "mistral")}
assert (sdk_modules | backends).isdisjoint(sys.modules)


class Plain(BaseModel):
    n: int


# Local batch work remains possible even when both chat SDKs are absent.
for provider in ("openai", "anthropic"):
    batch = instructor.BatchProcessor(f"{provider}/local", Plain)
    assert batch.create_batch_from_messages([[{"role": "system", "content": "Extract the answer"}]])
    assert batch.parse_results("{}")[0].success is False
    assert f"instructor.v2.providers.{provider}.handlers" not in sys.modules
assert (sdk_modules | backends).isdisjoint(sys.modules)


# Handlers load the validation engine, but resolving them needs no SDK.
from instructor.v2.core.registry import mode_registry

for provider, mode in mode_registry.list_modes():
    assert callable(mode_registry.get_handlers(provider, mode).response_parser)
assert not sdk_modules.intersection(sys.modules), sdk_modules.intersection(sys.modules)


# Plain tool declarations and the built-in retry policy need neither library.
from types import SimpleNamespace


def reply(**kwargs):
    name = kwargs["tools"][0]["function"]["name"]
    call = SimpleNamespace(function=SimpleNamespace(name=name, arguments='{"n":1}'))
    message = SimpleNamespace(tool_calls=[call])
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


assert instructor.patch(create=reply)(Plain).n == 1
assert not {"docstring_parser", "tenacity", *sdk_modules}.intersection(sys.modules)
