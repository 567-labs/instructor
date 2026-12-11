from __future__ import annotations

from typing import TYPE_CHECKING

from instructor.v2.core.providers import Provider
from instructor.v2.providers._clients import SDKFactory, client_exports, sdk_factory

if TYPE_CHECKING:
    from writerai import AsyncWriter, Writer

__getattr__ = client_exports(globals(), Writer="writerai:Writer", AsyncWriter="writerai:AsyncWriter")
from_writer: SDKFactory[Writer, AsyncWriter] = sdk_factory(
    Provider.WRITER, lambda: (__getattr__("Writer"), __getattr__("AsyncWriter")), "writer-sdk", lambda c: c.chat.chat
)
