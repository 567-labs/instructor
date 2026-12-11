"""Fireworks SDK client bindings."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from instructor._optional import sdk_attribute
from instructor.v2.core.providers import Provider
from instructor.v2.providers._clients import SDKFactory, as_async, client_exports, sdk_factory

if TYPE_CHECKING:
    from fireworks.client import AsyncFireworks, Fireworks


def _sdk():
    for name, method in (("fireworks", "create"), ("fireworks.client", "acreate")):
        module = sdk_attribute(name)
        if hasattr(module, "Fireworks") and hasattr(module, "AsyncFireworks"):
            return module.Fireworks, module.AsyncFireworks, method
    return None, None, "acreate"


__getattr__ = client_exports(globals(), Fireworks=lambda: _sdk()[0], AsyncFireworks=lambda: _sdk()[1])


def _create(client: Any):
    if not isinstance(client, __getattr__("AsyncFireworks")):
        return client.chat.completions.create
    create = getattr(client.chat.completions, _sdk()[2])

    return as_async(partial(create, stream=False))


from_fireworks: SDKFactory[Fireworks, AsyncFireworks] = sdk_factory(
    Provider.FIREWORKS, lambda: (__getattr__("Fireworks"), __getattr__("AsyncFireworks")), "fireworks-ai", _create
)
