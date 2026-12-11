"""Bounded JSON extraction from prose, Markdown and streamed chunks."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator, Generator, Iterable
from dataclasses import dataclass

MAX_JSON_EXTRACTION_CHARS = 1024 * 1024
MAX_JSON_DEPTH = 128
# Every delimiter is a separate token. Other runs cannot change nesting or quoting.
_JSON_RUNS = re.compile(r'[^"\\`{}\[\]]+|.', re.DOTALL)
_BOUNDARY = re.compile(r"[,\[\]{}\\]")
_JSON_START = re.compile(r"[\[{]")
_NESTED_VALUE = re.compile(r":\s*[\[{]")

_DECODE = json.JSONDecoder().raw_decode
# Retain every child container, even under duplicate object keys.
_SHAPE = json.JSONDecoder(object_pairs_hook=lambda pairs: [v for _, v in pairs if type(v) is list]).raw_decode


def extract_json_from_codeblock(content: str) -> str:
    """Select the last complete span so a quoted example cannot override the final answer."""
    return _last_json_span(content) or content


def _last_json_span(content: str) -> str | None:
    size = len(content)
    if size > MAX_JSON_EXTRACTION_CHARS:
        raise ValueError("JSON extraction input exceeds the 1 MiB character limit")
    # Each ancestor contributes a distinct "[" or a colon before a container.
    # At depth > limit at least one of these markers lies at index >= limit - 1.
    late = MAX_JSON_DEPTH - 1
    deep = size > 2 * MAX_JSON_DEPTH and (
        content.find("[", late) >= 0
        or (content.find(":", late) >= 0 and _NESTED_VALUE.search(content, late) is not None)
    )
    decode = _SHAPE if deep else _DECODE
    last = None
    position = 0
    # A failed decode may inspect the entire remaining suffix (including an
    # unterminated string). Charge that upper bound, not the error position.
    # Successful spans are disjoint. This bounds total decoding work linearly
    # while retaining recovery after malformed brackets or quoted prose.
    remaining_work = 16 * size
    while match := _JSON_START.search(content, position):
        index = match.start()
        if remaining_work < size - index:
            raise ValueError("JSON extraction malformed-input work limit exceeded")
        try:
            value, end = decode(content, index)
        except json.JSONDecodeError:
            remaining_work -= size - index
            position = index + 1
            continue
        except RecursionError as exc:
            raise ValueError("JSON extraction nesting limit exceeded") from exc
        if deep:
            pending = [(value, 1)]
            while pending:
                node, depth = pending.pop()
                if depth > MAX_JSON_DEPTH:
                    raise ValueError("JSON extraction nesting exceeds the 128 level limit")
                pending.extend((child, depth + 1) for child in node if isinstance(child, list))
        remaining_work -= end - index
        last = content[index:end]
        position = end
    return last


@dataclass(slots=True, kw_only=True)
class _Delimiters:
    quoted: bool = False
    escaped: bool = False

    def _boundaries(self, chunk: str, pos: int) -> Generator[int]:
        """Yield unquoted delimiters. An escape can span two chunks."""
        while match := _BOUNDARY.search(chunk, pos):
            i = match.start()
            if chunk.count('"', pos, i) % 2:
                self.quoted = not self.quoted
            pos = i + 1
            if not self.quoted:
                yield i
            elif chunk[i] == "\\":
                self.escaped = pos == len(chunk)
                pos += 1
        if chunk.count('"', pos) % 2:
            self.quoted = not self.quoted


class _FencedRecord(_Delimiters):
    """Emit a single optionally fenced record as it arrives."""

    fenced: bool | None = None
    depth = 0

    def feed(self, part: str) -> str | None:
        if self.fenced is None and (first := part.lstrip()):
            self.fenced = first.startswith("`")
        if not self.fenced:
            return part
        if self.depth < 0:
            return None
        if not self.depth:
            start = _JSON_START.search(part)
            if start is None:
                return None
            part = part[start.start() :]
        pos = int(self.escaped)
        self.escaped = False
        for i in self._boundaries(part, pos):
            self.depth += (part[i] in "{[") - (part[i] in "}]")
            if not self.depth:
                self.depth = -1  # Ignore the closing fence even if it arrives in another event.
                return part[: i + 1]
        return part


class _JSONStream:
    """Select the final object or emit complete candidates while respecting Markdown fences."""

    def __init__(self, single_model: bool, prefer_fenced: bool, group_candidates: bool) -> None:
        self.single_model = single_model
        self.group_candidates = group_candidates
        self.prefer_fenced = prefer_fenced
        self.in_fence: bool | None = None  # None until the first fence.
        self.ticks = 0
        self.quoted = False
        self.escaped = False
        self.stack: list[str] = []
        self.buffer: list[str] = []
        self.deferred: list[str] = []
        self.last_invalid: str | None = None
        self.has_valid = False
        self.size = 0

    def _parts(self, candidate: str) -> Iterable[str]:
        # The Iterable scanner can consume a whole candidate. Preserve the
        # character-sized chunks returned by public extraction by default.
        return (candidate,) if self.group_candidates else candidate

    def feed(self, chunk: str) -> Iterable[str]:
        self.size += len(chunk)
        if self.size > MAX_JSON_EXTRACTION_CHARS:
            raise ValueError("JSON extraction input exceeds the 1 MiB character limit")
        if not chunk:
            return ()
        if self.single_model or (self.quoted and '"' not in chunk and "\\" not in chunk):
            self.escaped = False
            self.buffer.append(chunk)
            return ()
        return self._scan(chunk)

    def _scan(self, chunk: str) -> Generator[str]:
        tokens = chunk if len(chunk) < 64 else (m[0] for m in _JSON_RUNS.finditer(chunk))
        for char in tokens:
            if self.quoted:
                self.buffer.append(char)
                self.quoted = self.escaped or char != '"'
                self.escaped = not self.escaped and char == "\\"
                continue
            if char == "`":
                yield from self._tick()
                continue
            self.ticks = 0
            if not self.stack and (char not in "{[" or self.prefer_fenced and self.in_fence is False):
                continue

            self.buffer.append(char)
            if char == '"':
                self.quoted = True
            elif char in "{[":
                self.stack.append("}" if char == "{" else "]")
                if len(self.stack) > MAX_JSON_DEPTH:
                    raise ValueError("JSON extraction nesting exceeds the 128 level limit")
            elif char == self.stack[-1]:
                self.stack.pop()
                if not self.stack:
                    yield from self._candidate()

    def _tick(self) -> Generator[str]:
        self.ticks += 1
        if self.ticks < 3:
            return
        if self.in_fence and self.buffer:
            yield from "".join(self.buffer)
        if self.prefer_fenced and self.in_fence is None:
            self.deferred.clear()
            self.last_invalid = None
            self.has_valid = False
        self.in_fence = not self.in_fence
        self.ticks = 0
        self.stack.clear()
        self.buffer.clear()

    def _candidate(self) -> Iterable[str]:
        text = "".join(self.buffer)
        self.buffer.clear()
        try:
            json.loads(text)
        except ValueError:
            self.last_invalid = text
            return ()
        self.has_valid = True
        self.last_invalid = None
        if self.in_fence or not self.prefer_fenced:
            return self._parts(text)
        self.deferred.append(text)
        return ()

    def finish(self) -> Generator[str]:
        if self.single_model:
            content = "".join(self.buffer)
            span = _last_json_span(content)
            if span is None:
                # Truncated input can still produce partial models.
                yield from extract_json_from_stream(self.buffer)
            elif span == content.strip():
                yield from self.buffer  # Keep snapshot boundaries.
            else:
                yield span
            return
        for candidate in self.deferred:
            yield from self._parts(candidate)
        if self.buffer:
            yield from "".join(self.buffer)
        elif not self.has_valid and self.last_invalid is not None:
            yield from self.last_invalid


def extract_json_from_stream(
    chunks: Iterable[str], *, single_model: bool = False, prefer_fenced: bool = True, _group_candidates: bool = False
) -> Generator[str]:
    """Prefer fenced Markdown output; set prefer_fenced=False for eager bare JSON."""
    selection = _JSONStream(single_model, prefer_fenced, _group_candidates)
    for chunk in chunks:
        yield from selection.feed(chunk)
    yield from selection.finish()


async def extract_json_from_stream_async(
    chunks: AsyncGenerator[str],
    *,
    single_model: bool = False,
    prefer_fenced: bool = True,
    _group_candidates: bool = False,
) -> AsyncGenerator[str]:
    """Asynchronous counterpart of extract_json_from_stream."""
    selection = _JSONStream(single_model, prefer_fenced, _group_candidates)
    async for chunk in chunks:
        for part in selection.feed(chunk):
            yield part
    for part in selection.finish():
        yield part
