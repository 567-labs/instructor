from functools import partial
from typing import Any, NamedTuple

import pytest

import instructor


class ClientCase(NamedTuple):
    create: str
    client_type: type[instructor.Instructor] | type[instructor.AsyncInstructor]


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(ClientCase("completion", instructor.Instructor), id="sync"),
        pytest.param(ClientCase("acompletion", instructor.AsyncInstructor), id="async"),
    ],
)
def test_litellm_client(config: ClientCase) -> None:
    litellm = pytest.importorskip("litellm")
    client = instructor.from_litellm(getattr(litellm, config.create))
    assert isinstance(client, config.client_type)


def _sync_completion(**_kwargs: Any) -> dict[str, Any]:
    return {}


async def _async_completion(**_kwargs: Any) -> dict[str, Any]:
    return {}


class _AsyncCallable:
    async def __call__(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


class _SyncCallable:
    def __call__(self, **_kwargs: Any) -> dict[str, Any]:
        return {}


def test_from_litellm_detects_wrapped_async_callables() -> None:
    assert isinstance(
        instructor.from_litellm(partial(_async_completion, model="gpt-4o-mini")),
        instructor.AsyncInstructor,
    )
    assert isinstance(
        instructor.from_litellm(_AsyncCallable()),
        instructor.AsyncInstructor,
    )


def test_from_litellm_detects_sync_and_partial_sync_callables() -> None:
    assert isinstance(
        instructor.from_litellm(_sync_completion),
        instructor.Instructor,
    )
    assert isinstance(
        instructor.from_litellm(partial(_sync_completion, model="gpt-4o-mini")),
        instructor.Instructor,
    )
    assert isinstance(
        instructor.from_litellm(_SyncCallable()),
        instructor.Instructor,
    )


def test_from_litellm_respects_explicit_async_client_override() -> None:
    assert isinstance(
        instructor.from_litellm(_sync_completion, async_client=True),
        instructor.AsyncInstructor,
    )
    assert isinstance(
        instructor.from_litellm(_async_completion, async_client=False),
        instructor.Instructor,
    )
    assert isinstance(
        instructor.from_litellm(
            partial(_async_completion, model="gpt-4o-mini"),
            async_client=False,
        ),
        instructor.Instructor,
    )
    assert isinstance(
        instructor.from_litellm(_AsyncCallable(), async_client=False),
        instructor.Instructor,
    )
