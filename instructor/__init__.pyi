from collections.abc import Callable
from typing import Any

from . import v2 as v2
from ._factory import from_provider as from_provider
from ._types import Message as Message
from ._types import RequestOptions as RequestOptions
from ._types.factories import *  # noqa: F403
from .batch import BatchJob as BatchJob
from .batch import BatchProcessor as BatchProcessor
from .batch import BatchRequest as BatchRequest
from .cache import BaseCache as BaseCache
from .core import hooks as hooks
from .core.client import AsyncInstructor as AsyncInstructor
from .core.client import Instructor as Instructor
from .core.patch import apatch as apatch  # ty: ignore[deprecated]
from .core.patch import patch as patch
from .decisions.client import AsyncDecisionsClient as AsyncDecisionsClient
from .decisions.client import DecisionsClient as DecisionsClient
from .mode import Mode as Mode
from .models import KnownModelName as KnownModelName
from .utils.providers import Provider as Provider
from .v2.core.auto_mode import select_mode as select_mode
from .v2.core.function_calls import OpenAISchema as OpenAISchema
from .v2.core.function_calls import ResponseSchema as ResponseSchema
from .v2.core.function_calls import openai_schema as openai_schema
from .v2.core.function_calls import response_schema as response_schema
from .v2.core.multimodal import PDF as PDF
from .v2.core.multimodal import Audio as Audio
from .v2.core.multimodal import Image as Image
from .v2.core.multimodal import ImageWithCacheControl as ImageWithCacheControl
from .v2.core.multimodal import PDFWithCacheControl as PDFWithCacheControl
from .v2.core.multimodal import PDFWithGenaiFile as PDFWithGenaiFile
from .v2.core.schema import generate_anthropic_schema as generate_anthropic_schema
from .v2.core.schema import generate_gemini_schema as generate_gemini_schema
from .v2.core.schema import generate_openai_schema as generate_openai_schema
from .v2.core.schema_analyzer import SchemaAnalysis as SchemaAnalysis
from .v2.core.schema_analyzer import analyze_schema as analyze_schema
from .v2.dsl import CitationMixin as CitationMixin
from .v2.dsl import IterableModel as IterableModel
from .v2.dsl import Maybe as Maybe
from .v2.dsl import Partial as Partial
from .v2.validation import llm_validator as llm_validator
from .v2.validation import openai_moderation as openai_moderation

__version__: str
__all__: list[str]

def _paths(*groups: tuple[str, ...]) -> dict[str, str]: ...
def _export(namespace: dict, name: str, path: str | None, *, module: bool = False) -> Any: ...
def _public(
    namespace: dict, *groups: tuple[str, ...], modules: tuple[str, ...] = ()
) -> tuple[list[str], Callable[[str], Any]]: ...
