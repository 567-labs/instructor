from __future__ import annotations

import warnings
from collections import defaultdict, deque
from copy import deepcopy
from enum import Enum
from inspect import CO_VARKEYWORDS, Parameter, signature
from types import FunctionType
from typing import Any, Literal, Protocol, TypeVar

T = TypeVar("T")


class HookName(Enum):
    COMPLETION_KWARGS = "completion:kwargs"
    COMPLETION_RESPONSE = "completion:response"
    COMPLETION_ERROR = "completion:error"
    COMPLETION_LAST_ATTEMPT = "completion:last_attempt"
    COMPLETION_USAGE = "completion:usage"
    PARSE_ERROR = "parse:error"


class CompletionKwargsHandler(Protocol):
    def __call__(self, *args: Any, **kwargs: Any) -> None: ...


class CompletionResponseHandler(Protocol):
    def __call__(self, response: Any) -> None: ...


class CompletionErrorHandler(Protocol):
    def __call__(
        self,
        error: Exception,
        *,
        attempt_number: int = ...,
        max_attempts: int | None = ...,
        is_last_attempt: bool = ...,
    ) -> None: ...


class CompletionUsageHandler(Protocol):
    def __call__(self, usage: Any, *, attempt_number: int = ...) -> None: ...


class ParseErrorHandler(Protocol):
    def __call__(self, error: Exception, **kwargs: Any) -> None: ...


HookNameType = (
    HookName
    | Literal[
        "completion:kwargs",
        "completion:response",
        "completion:error",
        "completion:last_attempt",
        "completion:usage",
        "parse:error",
    ]
)

HandlerType = (
    CompletionKwargsHandler
    | CompletionResponseHandler
    | CompletionErrorHandler
    | CompletionUsageHandler
    | ParseErrorHandler
)


def _metadata(handler: HandlerType, positional: int, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Forward accepted keywords without retrying a callback that raises TypeError."""
    if isinstance(handler, FunctionType) and not handler.__dict__:
        # Plain functions need no Signature objects or annotation evaluation.
        code = handler.__code__
        bound = min(positional, code.co_argcount)
        used = code.co_varnames[code.co_posonlyargcount : bound]
        accepts_any = bool(code.co_flags & CO_VARKEYWORDS)
        names = code.co_varnames[code.co_posonlyargcount : code.co_argcount + code.co_kwonlyargcount]
    else:
        try:
            params = tuple(signature(handler).parameters.values())
        except (TypeError, ValueError):
            return {}
        used = tuple(p.name for p in params[:positional] if p.kind == Parameter.POSITIONAL_OR_KEYWORD)
        accepts_any = any(p.kind == Parameter.VAR_KEYWORD for p in params)
        names = tuple(p.name for p in params if p.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY))
    if accepts_any and not used:
        return kwargs
    return {k: v for k, v in kwargs.items() if (accepts_any or k in names) and k not in used}


class Hooks:
    """Register callbacks for SDK responses, retries, usage and validation errors."""

    def __init__(self) -> None:
        self._handlers: defaultdict[HookName, list[HandlerType]] = defaultdict(list)

    def on(self, hook_name: HookNameType, handler: HandlerType) -> None:
        """Register an event handler for a specific event."""
        self._handlers[self.get_hook_name(hook_name)].append(handler)

    def get_hook_name(self, hook_name: HookNameType) -> HookName:
        """Convert a string hook name to its corresponding enum value."""
        try:
            return HookName(hook_name)
        except ValueError as err:
            raise ValueError(f"Invalid hook name: {hook_name}") from err

    def emit(self, hook_name: HookName, *args: Any, **kwargs: Any) -> None:
        """Call a snapshot of the registered handlers and warn on callback failures."""
        for handler in tuple(self._handlers.get(hook_name, ())):
            try:
                values = deepcopy(args) if hook_name is HookName.COMPLETION_USAGE else args
                handler(*values, **(_metadata(handler, len(args), kwargs) if kwargs else kwargs))
            except Exception as error:
                try:
                    warnings.warn(f"Error in {hook_name.value} handler ({type(error).__name__})", stacklevel=1)
                except UserWarning as warning:
                    # Warning-as-error must not expose the provider or handler traceback.
                    raise warning from None

    def emit_completion_arguments(self, *args: Any, **kwargs: Any) -> None:
        self.emit(HookName.COMPLETION_KWARGS, *args, **kwargs)

    def emit_completion_response(self, response: Any) -> None:
        self.emit(HookName.COMPLETION_RESPONSE, response)

    def emit_completion_error(self, error: Exception, **kwargs: Any) -> None:
        self.emit(HookName.COMPLETION_ERROR, error, **kwargs)

    def emit_completion_last_attempt(self, error: Exception, **kwargs: Any) -> None:
        self.emit(HookName.COMPLETION_LAST_ATTEMPT, error, **kwargs)

    def emit_completion_usage(self, usage: Any, **kwargs: Any) -> None:
        """Give each listener an independent snapshot of cumulative completion usage."""
        self.emit(HookName.COMPLETION_USAGE, usage, **kwargs)

    def emit_parse_error(self, error: Exception, **kwargs: Any) -> None:
        self.emit(HookName.PARSE_ERROR, error, **kwargs)

    def off(self, hook_name: HookNameType, handler: HandlerType) -> None:
        """Unregister one occurrence of a handler."""
        key = self.get_hook_name(hook_name)
        handlers = self._handlers.get(key)
        if handlers and handler in handlers:
            handlers.remove(handler)
            if not handlers:
                del self._handlers[key]

    def clear(self, hook_name: HookNameType | None = None) -> None:
        """Clear handlers for a specific event or all events."""
        if hook_name is not None:
            self._handlers.pop(self.get_hook_name(hook_name), None)
        else:
            self._handlers.clear()

    def __add__(self, other: Hooks) -> Hooks:
        if not isinstance(other, Hooks):
            return NotImplemented
        return Hooks.combine(self, other)

    def __iadd__(self, other: Hooks) -> Hooks:
        """Add another Hooks instance to this one in-place."""
        if not isinstance(other, Hooks):
            return NotImplemented

        for hook_name, handlers in other._handlers.items():
            self._handlers[hook_name].extend(handlers)

        return self

    @classmethod
    def combine(cls, *hooks_instances: Hooks) -> Hooks:
        """Combine multiple Hooks instances into a new one."""
        combined = cls()

        for hooks_instance in hooks_instances:
            if not isinstance(hooks_instance, cls):
                raise TypeError(f"Expected Hooks instance, got {type(hooks_instance)}")
            combined += hooks_instance

        return combined

    def copy(self) -> Hooks:
        """Copy the lists, preserving callback identity."""
        return Hooks.combine(self)


def _capture_raw(hooks: Hooks | None) -> tuple[Hooks, deque[Any]]:
    latest: deque[Any] = deque(maxlen=1)
    hooks = hooks.copy() if hooks else Hooks()
    hooks.on(HookName.COMPLETION_RESPONSE, latest.append)
    return hooks, latest
