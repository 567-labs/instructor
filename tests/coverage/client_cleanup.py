from __future__ import annotations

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


def _close(client: Any, asynchronous: bool) -> Any:
    for name in ("aclose", "close", "__aexit__") if asynchronous else ("close", "__exit__"):
        if callable(method := getattr(client, name, None)):
            return method(None, None, None) if name.endswith("exit__") else method()
    return None


def close_provider_client(client: Any, *, async_client: bool = False) -> None:
    if isawaitable(result := _close(client, async_client)):
        asyncio.run(resolve(result, True))
