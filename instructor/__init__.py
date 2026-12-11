"""Structured outputs with on-demand providers and features."""

__version__ = "2.0.0.dev0"


def _paths(*groups: tuple[str, ...]) -> dict[str, str]:
    """Each row names the module followed by its exports, in public order."""
    return {name: module for module, *names in groups for name in names}


# A bare import does not probe SDKs, initialize Pydantic, or import typing.
_CORE = _paths(
    (".v2.core.client", "Instructor", "AsyncInstructor"),
    (".cache", "BaseCache"),
    (".decisions.client", "AsyncDecisionsClient", "DecisionsClient"),
    ("._factory", "from_provider"),
    (".models", "KnownModelName"),
    (".v2.core.mode", "Mode"),
    ("._types", "Message", "RequestOptions"),
    (".v2.core.providers", "Provider"),
    (".v2.core.patch", "patch", "apatch"),
    (".core.hooks", "hooks"),
    (".v2", "v2"),
    (".v2.core.multimodal", "Image", "Audio", "PDF"),
    (".v2.core.multimodal", "ImageWithCacheControl", "PDFWithCacheControl", "PDFWithGenaiFile"),
    (".v2.dsl", "CitationMixin", "IterableModel", "Maybe", "Partial"),
    (".v2.core.function_calls", "ResponseSchema", "response_schema", "OpenAISchema", "openai_schema"),
    (".v2.providers.openai.schema", "generate_openai_schema"),
    (".v2.providers.anthropic.schema", "generate_anthropic_schema"),
    (".v2.providers.gemini.schema", "generate_gemini_schema"),
    (".v2.validation", "llm_validator", "openai_moderation"),
    (".batch", "BatchProcessor", "BatchRequest", "BatchJob"),
    (".v2.core.schema_analyzer", "analyze_schema", "SchemaAnalysis"),
    (".v2.core.auto_mode", "select_mode"),
)


def _export(namespace: dict, name: str, path: str | None, *, module: bool = False):
    """Resolve a public name once, keeping its identity across legacy import paths."""
    from importlib import import_module

    owner = namespace["__name__"]
    if path is None:
        raise AttributeError(f"module {owner!r} has no attribute {name!r}")
    target = import_module(path, owner)
    namespace[name] = value = target if module else getattr(target, name)
    return value


def _public(namespace: dict, *groups: tuple[str, ...], modules: tuple[str, ...] = ()):
    """Derive star imports and lazy lookups from the same ordered names."""

    paths = _paths(*groups)

    def lookup(name: str):
        if name in modules:
            return _export(namespace, name, "." + name, module=True)
        return _export(namespace, name, paths.get(name))

    return list(paths), lookup


def __getattr__(name: str):
    path = _CORE.get(name)
    if path is None and (name == "__all__" or name.startswith("from_")):
        from ._optional import _available
        from .v2.core.provider_specs import FACTORIES

        if name == "__all__":
            sdks = {spec.sdk_module for spec in FACTORIES.values()}
            installed = {sdk for sdk in sdks if _available(sdk)}
            globals()[name] = exports = [*_CORE, *(n for n, s in FACTORIES.items() if s.sdk_module in installed)]
            return exports
        if (spec := FACTORIES.get(name)) and _available(spec.sdk_module):
            path = spec.client_module
    return _export(globals(), name, path, module=name in ("hooks", "v2"))
