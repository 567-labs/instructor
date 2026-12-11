from __future__ import annotations

from typing import TYPE_CHECKING

from instructor.v2.core.providers import Provider
from instructor.v2.providers._clients import SDKFactory, client_exports, sdk_factory

if TYPE_CHECKING:
    from groq import AsyncGroq, Groq

__getattr__ = client_exports(globals(), groq="groq")
from_groq: SDKFactory[Groq, AsyncGroq] = sdk_factory(
    Provider.GROQ, lambda: (sdk.Groq, sdk.AsyncGroq) if (sdk := __getattr__("groq")) else (None, None), "groq"
)
