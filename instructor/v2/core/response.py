"""Parse provider completions and prepare requests through the mode registry."""

from __future__ import annotations

import inspect
import logging
import os
from functools import partial
from typing import Any

from typing_extensions import Unpack

from instructor.v2.core.errors import InstructorError
from instructor.v2.core.handler import _finish
from instructor.v2.core.messages import isolate_retry_kwargs
from instructor.v2.core.protocols import Context, Model, Payload, Request, TypeForm, _ParseOptions, parse
from instructor.v2.core.providers import Mode, Provider, _resolve
from instructor.v2.core.registry import mode_registry
from instructor.v2.core.response_model import is_typed_dict as is_typed_dict
from instructor.v2.core.response_model import prepare_response_model as prepare_response_model
from instructor.v2.core.utils import reject_async_validators
from instructor.v2.dsl.iterable import IterableBase
from instructor.v2.dsl.parallel import ParallelBase
from instructor.v2.dsl.partial import PartialBase

logger = logging.getLogger("instructor")


def _legacy_parser(response: Any, model: Any, stream: bool, provider: Provider) -> Any:
    """Honor non-Chat iterable overrides, including those that predate the provider keyword."""
    if stream or IterableBase not in getattr(model, "__mro__", ()) or hasattr(response, "choices"):
        return None
    parser = getattr(model, "from_response", None)
    if parser is None:
        return None
    parameters = inspect.signature(parser).parameters.values()
    if any(p.name == "provider" or p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters):
        return partial(parser, provider=provider)
    return parser


async def process_response_async(
    response: Any, *, response_model: Model | None, stream: bool = False, **options: Unpack[_ParseOptions]
) -> Any:
    """Use the same defaults and validation as the sync parser, with async streams."""
    return process_response(response, response_model=response_model, stream=stream, is_async=True, **options)


def process_response(
    response: Any,
    *,
    response_model: Model | None = None,
    stream: bool,
    validation_context: Context = None,
    strict: bool | None = None,
    mode: Mode = Mode.TOOLS,
    provider: Provider = Provider.OPENAI,
    is_async: bool = False,
) -> Any:
    """Validate a response or expose its stream, attaching the raw completion."""
    if logger.isEnabledFor(logging.DEBUG) and os.getenv("INSTRUCTOR_LOG_RAW_RESPONSES") == "1":
        logger.debug("Instructor Raw Response: %s", response)

    if response_model is None:
        return response
    reject_async_validators(response_model)

    provider, mode = _resolve(mode, provider)

    if (legacy := _legacy_parser(response, response_model, stream, provider)) is not None:
        result = legacy(response, validation_context=validation_context, strict=strict, mode=mode)
        return _finish(result, response)

    handler = mode_registry.get_handlers(provider, mode)
    result = parse(handler.response_parser, response, response_model, validation_context, strict, stream, is_async)
    if stream and PartialBase in getattr(response_model, "__mro__", ()):
        return result
    return _finish(result, response, parallel=isinstance(response_model, ParallelBase))


def handle_response_model(
    response_model: TypeForm[Any] | None, mode: Mode = Mode.TOOLS, provider: Provider = Provider.OPENAI, **kwargs: Any
) -> Request:
    """Prepare the response annotation and provider request together."""

    provider, mode = _resolve(mode, provider)
    handlers = mode_registry.get_handlers(provider, mode)
    prepared, new_kwargs = handlers.prepare(response_model, kwargs, mode in Mode.parallel_modes())

    if logger.isEnabledFor(logging.DEBUG):
        info = {"mode": mode.value, "response_model": getattr(prepared, "__name__", None)}
        logger.debug("Instructor Request: mode=%(mode)s, response_model=%(response_model)s", info, extra=info)
    return prepared, new_kwargs


def handle_reask_kwargs(
    kwargs: Payload,
    mode: Mode,
    response: Any,
    exception: Exception,
    provider: Provider = Provider.OPENAI,
    failed_attempts: list[Any] | None = None,
) -> Payload:
    """Build a correction request without mutating the failed request."""
    failure = InstructorError.from_exception(exception, failed_attempts=failed_attempts)
    handler = mode_registry.get_handlers(*_resolve(mode, provider)).reask_handler
    request = isolate_retry_kwargs(kwargs)
    # Legacy handlers can have arbitrary parameter names. Bind before calling
    # so a TypeError inside a handler can never cause a second invocation.
    try:
        inspect.signature(handler).bind(request, response, failure)
    except ValueError:
        pass  # Some native callables have no inspectable signature.
    except TypeError:
        return handler(kwargs=request, response=response, exception=failure)
    return handler(request, response, failure)
