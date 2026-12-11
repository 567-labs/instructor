from __future__ import annotations

from typing import TYPE_CHECKING

from instructor.v2.core.providers import Provider
from instructor.v2.providers._clients import SDKFactory, client_exports, sdk_factory

if TYPE_CHECKING:
    from cerebras.cloud.sdk import AsyncCerebras, Cerebras

__getattr__ = client_exports(
    globals(), Cerebras="cerebras.cloud.sdk:Cerebras", AsyncCerebras="cerebras.cloud.sdk:AsyncCerebras"
)
from_cerebras: SDKFactory[Cerebras, AsyncCerebras] = sdk_factory(
    Provider.CEREBRAS, lambda: (__getattr__("Cerebras"), __getattr__("AsyncCerebras")), "cerebras-cloud-sdk"
)
