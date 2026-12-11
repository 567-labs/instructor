from __future__ import annotations

from typing import TYPE_CHECKING

from instructor.v2.core.providers import Provider
from instructor.v2.providers._clients import SDKFactory, client_exports, sdk_factory

if TYPE_CHECKING:
    from fireworks import AsyncFireworks, Fireworks

__getattr__ = client_exports(globals(), Fireworks="fireworks:Fireworks", AsyncFireworks="fireworks:AsyncFireworks")
from_fireworks: SDKFactory[Fireworks, AsyncFireworks] = sdk_factory(
    Provider.FIREWORKS, lambda: (__getattr__("Fireworks"), __getattr__("AsyncFireworks")), "fireworks-ai"
)
