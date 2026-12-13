"""Completeness of dotted and indexed JSON paths in streamed snapshots."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from jiter import from_json

from instructor.v2.core.json import _CONTAINER_ENDS


def _parse_prefix(text: str, mode: Any = "trailing-strings", parsed: Any = None) -> tuple[Any, bool]:
    """Try a complete parse only if the closing delimiter could have arrived."""
    if not (trimmed := text.strip()):
        return {}, False
    raw = text.encode()
    if trimmed.endswith(_CONTAINER_ENDS.get(trimmed[0], "")):
        try:
            return from_json(raw), True
        except ValueError:
            pass
    return (from_json(raw, partial_mode=mode) if parsed is None else parsed), False


def is_json_complete(json_str: str) -> bool:
    try:
        from_json(json_str.encode())
        return True
    except ValueError:
        return False


def _open_key(data: dict[str, Any], complete: bool) -> str | None:
    return None if complete else next(reversed(data), None)


def _child_path(path: str, key: str | int) -> str:
    if isinstance(key, str):
        return f"{path}.{key}" if path else key
    return f"{path}[{key}]"


def _location(data: Any, parts: Sequence[str | int], complete: bool) -> tuple[Any, str, bool] | None:
    """Resolve an exact location and its legacy spelling. Negative indices count from the end."""
    path = ""
    for key in parts:
        match data:
            case dict() if isinstance(key, str) and key in data:
                complete = key != _open_key(data, complete)
            case list() | tuple() if type(key) is int and -len(data) <= key < len(data):
                key %= len(data)  # Normalize a negative index.
                complete = complete or key < len(data) - 1
            case _:
                return None
        data = data[key]
        path = _child_path(path, key)
    return data, path, complete


class JsonCompleteness:
    """In an unfinished container, only its last child could still be open."""

    def __init__(self) -> None:
        self.document_complete = False
        self._complete_paths: set[str] = set()
        self._complete_subtrees: dict[str, list[Any]] = {}
        self._prefix_lengths: set[int] = set()
        self._shared_json: str | None = None
        self._data: Any = None

    def analyze(self, json_str: str) -> None:
        """Analyze a JSON string and determine completeness of each path."""
        self._analyze(json_str)

    def _analyze(self, json_str: str, parsed_partial: Any = None) -> None:
        self.document_complete = False
        self._shared_json = None
        self._complete_paths.clear()
        self._complete_subtrees.clear()
        self._prefix_lengths = set()
        try:
            self._data, self.document_complete = _parse_prefix(json_str, parsed=parsed_partial)
        except ValueError:
            self._data = None
            return
        if not self.document_complete and parsed_partial is not None:
            self._shared_json = json_str
        self._walk(self._data, "", self.document_complete, defer=True)

    def _detach(self) -> None:
        if self._shared_json is not None:
            # A validator may have mutated a shared subtree. Rebuild once from
            # the original JSON before inspecting any descendants.
            self.analyze(self._shared_json)

    def _expand(self, path: str) -> None:
        self._detach()
        for data in self._complete_subtrees.pop(path, ()):
            self._walk(data, path, complete=True)

    def _walk(self, data: Any, path: str, complete: bool = False, defer: bool = False) -> None:
        if complete:
            self._complete_paths.add(path)
        match data:
            case dict() | list() if complete and defer and data:
                self._complete_subtrees.setdefault(path, []).append(data)
                self._prefix_lengths.add(len(path))
                return
            case dict():
                items = data.items()
            case list():
                items = enumerate(data)
            case _:
                return
        last_open = None if complete else len(data) - 1
        for index, (key, child) in enumerate(items):
            self._walk(child, _child_path(path, key), index != last_open, defer)

    def is_path_complete(self, path: str | tuple[str | int, ...]) -> bool:
        """Use an exact tuple of keys and indices, or a legacy dotted/indexed string."""
        if isinstance(path, tuple):
            self._detach()
            match = _location(self._data, path, self.document_complete)
            return match is not None and match[2]
        if path in self._complete_paths:
            return True
        # Bound prefix checks by actual ancestors, even for keys made of punctuation.
        ancestors = (path[:n] for n in self._prefix_lengths if not n or path.startswith((".", "["), n))
        for prefix in self._complete_subtrees.keys() & ancestors:
            self._expand(prefix)
        return path in self._complete_paths

    def get_complete_paths(self) -> set[str]:
        """Return all paths that are complete."""
        for path in list(self._complete_subtrees):
            self._expand(path)
        return self._complete_paths.copy()

    def is_root_complete(self) -> bool:
        """Legacy empty-path lookup. Use document_complete to distinguish empty keys."""
        return "" in self._complete_paths
