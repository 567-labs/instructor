"""Public provider symbols, resolved without importing unrelated SDKs."""

from collections.abc import Callable
from typing import TYPE_CHECKING as TYPE_CHECKING
from typing import Any


def _exports(ns: dict[str, Any]) -> Callable[[str], Any]:
    targets = {n: (".client" if n.startswith("from_") else ".handlers", n) for n in ns["__all__"]}
    ns["_LAZY_ATTRS"] = targets
    package = ns["__package__"]

    def lookup(name: str) -> Any:
        if name not in targets:
            raise AttributeError(name)
        suffix, attr = targets[name]
        try:
            if not package:
                # runpy exposes a plain dictionary instead of a module object.
                path = f"instructor.v2.providers.{name.removeprefix('from_')}{suffix}"
                module = __import__(path, fromlist=(attr,))
            else:
                module = __import__(suffix[1:], ns, None, (attr,), 1)
        except ImportError as exc:
            expected = package or f"instructor.v2.providers.{name.removeprefix('from_')}"
            if suffix != ".client" or (exc.name and exc.name != expected + suffix):
                raise
            return None
        ns[name] = value = getattr(module, attr)
        return value

    for name in targets:
        ns.pop(name, None)
        if not package and name.startswith("from_"):
            ns[name] = lookup(name)
    return lookup
