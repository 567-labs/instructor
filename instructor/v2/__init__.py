"""Instructor v2 public exports with lazy loading."""

from instructor import _export, _paths

_EXPORTS = (
    (".providers", "Provider"),
    (".mode", "Mode"),
    (".registry", "mode_registry", "ModeRegistry", "ModeHandlers"),
    (".protocols", "RequestHandler", "ReaskHandler", "ResponseParser"),
    (".registry", "normalize_mode"),
    (".schema_analyzer", "analyze_schema", "SchemaAnalysis", "SchemaFinding"),
    (".auto_mode", "select_mode"),
)
_CORE = _paths(*_EXPORTS, (".handler", "ModeHandler"), (".patch", "patch_v2"), (".decorators", "register_mode_handler"))


def __getattr__(name: str):
    if name == "providers":
        return _export(globals(), name, ".providers", module=True)
    if name == "__all__" or name.startswith("from_"):
        from instructor.v2.core.provider_specs import PUBLIC_FACTORY_ATTRS

        if name == "__all__":
            globals()[name] = exports = [*_CORE, "providers", *PUBLIC_FACTORY_ATTRS]
            return exports
        target = PUBLIC_FACTORY_ATTRS.get(name)
        return _export(globals(), name, target[0] if target else None)
    path = _CORE.get(name)
    return _export(globals(), name, ".core" + path if path else None)
