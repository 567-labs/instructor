import asyncio
import warnings
from inspect import isawaitable
from typing import Any

from tests.coverage._streams import resolve


def close_idle_event_loop() -> None:
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=r"There is no current event loop", category=DeprecationWarning)
            loop = asyncio.get_event_loop()
    except (RuntimeError, DeprecationWarning):
        return

    if not loop.is_running():
        loop.close()
        asyncio.set_event_loop(None)


def close_provider_client(client: Any, *, async_client: bool = False) -> None:
    exit_args = (None, None, None)
    methods = (
        {"aclose": (), "close": (), "__aexit__": exit_args} if async_client else {"close": (), "__exit__": exit_args}
    )
    for name, args in methods.items():
        if not callable(close := getattr(client, name, None)):
            continue
        if isawaitable(result := close(*args)):
            asyncio.run(resolve(result, True))
        return
