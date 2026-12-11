"""Typed, lazy bindings between provider SDKs and the shared request engine."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from inspect import isawaitable
from operator import attrgetter
from types import FunctionType
from typing import TYPE_CHECKING, Any, Literal, ParamSpec, Protocol, TypeVar, cast, overload

from instructor._optional import sdk_attribute

if TYPE_CHECKING:
    from instructor.v2.core.client import AsyncInstructor, Instructor
from instructor.v2.core.provider_specs import PROVIDER_SPECS
from instructor.v2.core.providers import Mode, Provider

Sync = Literal[False]
Async = Literal[True]
S = TypeVar("S", contravariant=True)
A = TypeVar("A", contravariant=True)


def client_exports(namespace: dict[str, Any], **bindings: str | Callable[[], Any]) -> Callable[[str], Any]:
    """Expose SDK types and the patch function lazily, honoring module-level overrides."""

    def lookup(name: str) -> Any:
        if name == "patch_v2":
            from instructor.v2.core.patch import patch_v2

            return namespace.get(name, patch_v2)
        if name not in bindings:
            raise AttributeError(name)
        if name in namespace:
            return namespace[name]
        binding = bindings[name]
        return binding() if callable(binding) else sdk_attribute(binding)

    # reload() reuses the old namespace. A standalone script has no lookup hook.
    for name in bindings:
        namespace.pop(name, None)
        if not namespace.get("__package__"):
            namespace[name] = lookup(name)
    return lookup


def require_sdk(sdk: S | None, provider: Provider) -> S:
    if sdk is None:
        from instructor.v2.core.errors import ClientError

        raise ClientError(PROVIDER_SPECS[provider].sdk_hint())
    return sdk


def check_type(client: object, expected: type | tuple[type, ...] | None, name: str = "") -> None:
    if expected is None or not isinstance(client, expected):
        from instructor.v2.core.errors import ClientError

        if not name and isinstance(expected, tuple):
            name = "one of: " + ", ".join(t.__name__ for t in expected)
        raise ClientError(f"Client must be an instance of {name}. Got: {type(client).__name__}")


def bind(
    exports: Callable[[str], Any],
    provider: Provider,
    mode: Mode | None,
    client: Any,
    create: Callable[..., Any] | str,
    asynchronous: bool,
    defaults: dict[str, Any],
    **options: Any,
) -> Instructor | AsyncInstructor:
    from instructor.v2.core.client import AsyncInstructor, Instructor
    from instructor.v2.core.registry import require_mode

    spec = PROVIDER_SPECS[provider]
    mode = require_mode(provider, mode or spec.default_mode(options.get("default_model")))
    if isinstance(create, str):
        create = attrgetter(create)(client)
    wrapper = AsyncInstructor if asynchronous else Instructor
    return wrapper._from_sdk(exports("patch_v2"), client, create, spec.client_provider, mode, defaults, **options)


class SDKFactory(Protocol[S, A]):
    @overload
    def __call__(self, client: S, mode: Mode = ..., model: str | None = None, **kwargs: Any) -> Instructor: ...

    @overload
    def __call__(self, client: A, mode: Mode = ..., model: str | None = None, **kwargs: Any) -> AsyncInstructor: ...


def name_factory(factory: FunctionType, provider: Provider) -> None:
    spec = PROVIDER_SPECS[provider]
    factory.__name__ = factory.__qualname__ = cast(str, spec.from_function)
    factory.__module__ = cast(str, spec.client_module)
    factory.__doc__ = f"Wrap a sync or async {provider.value} SDK client."


def sdk_factory(
    provider: Provider,
    classes: Callable[[], tuple[type[S] | None, type[A] | None]],
    resolve: Callable[[Any], Any] = attrgetter("chat.completions.create"),
) -> SDKFactory[S, A]:
    def factory(client: Any, mode: Mode = Mode.TOOLS, model: str | None = None, **kwargs: Any):
        from instructor.v2.core.client import AsyncInstructor, Instructor
        from instructor.v2.core.patch import patch_v2
        from instructor.v2.core.registry import require_mode

        sync, asynchronous = (require_sdk(t, provider) for t in classes())
        mode = require_mode(provider, mode)
        check_type(client, (sync, asynchronous))
        wrapper = Instructor if isinstance(client, sync) else AsyncInstructor
        return wrapper._from_sdk(patch_v2, client, resolve(client), provider, mode, kwargs, default_model=model)

    name_factory(factory, provider)
    return cast(SDKFactory[S, A], factory)


P = ParamSpec("P")


def as_async(call: Callable[P, Any]) -> Callable[P, Awaitable[Any]]:
    """Some SDK streams return async iterators directly, others return awaitables."""

    async def invoke(*args: P.args, **kwargs: P.kwargs) -> Any:
        result = call(*args, **kwargs)
        return await result if isawaitable(result) else result

    return invoke
