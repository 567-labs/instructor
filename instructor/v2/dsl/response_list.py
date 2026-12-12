"""Materialized results with request metadata."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, SupportsIndex, TypeVar, overload

T = TypeVar("T")


class ListResponse(list[T]):
    """Slicing preserves the completion and usage from the original request."""

    def __init__(self, iterable: Iterable[T] = (), _raw_response: Any = None, _total_usage: Any = None) -> None:
        super().__init__(iterable)
        self._raw_response = _raw_response
        self._total_usage = _total_usage

    @classmethod
    def from_list(cls, items: list[T], *, raw_response: Any, total_usage: Any = None) -> ListResponse[T]:
        return cls(items, _raw_response=raw_response, _total_usage=total_usage)

    def get_raw_response(self) -> Any:
        return self._raw_response

    def get_total_usage(self) -> Any:
        return self._total_usage

    @overload
    def __getitem__(self, key: SupportsIndex, /) -> T: ...
    @overload
    def __getitem__(self, key: slice, /) -> ListResponse[T]: ...
    def __getitem__(self, key: SupportsIndex | slice) -> T | ListResponse[T]:
        if isinstance(key, slice):
            return type(self)(super().__getitem__(key), self._raw_response, self._total_usage)
        return super().__getitem__(key)


# Backwards-friendly alias
ResponseList = ListResponse
