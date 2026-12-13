"""Bounded JSON extraction from prose, Markdown and streamed chunks."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator, Generator, Iterable
from dataclasses import dataclass, field

MAX_JSON_EXTRACTION_CHARS = 1024 * 1024
MAX_JSON_DEPTH = 128
# Every delimiter is a separate token. Other runs cannot change nesting or quoting.
_JSON_RUNS = re.compile(r'[^"\\`{}\[\]]+|.', re.DOTALL)
_BOUNDARY = re.compile(r"[,\[\]{}\\]")
_JSON_START = re.compile(r"[\[{]")
_NESTED_VALUE = re.compile(r":\s*[\[{]")
_CONTAINER_ENDS = {"{": "}", "[": "]"}

_DECODE = json.JSONDecoder().raw_decode
# Retain every child container, even under duplicate object keys.
_SHAPE = json.JSONDecoder(object_pairs_hook=lambda pairs: [v for _, v in pairs if type(v) is list]).raw_decode


def extract_json_from_codeblock(content: str) -> str:
    """Select the last complete span so a quoted example cannot override the final answer."""
    return _last_json_span(content) or content


def _checked_size(size: int) -> int:
    if size > MAX_JSON_EXTRACTION_CHARS:
        raise ValueError("JSON extraction input exceeds the 1 MiB character limit")
    return size


def _check_depth(depth: int) -> None:
    if depth > MAX_JSON_DEPTH:
        raise ValueError("JSON extraction nesting exceeds the 128 level limit")


def _decode_nested(content: str, index: int) -> tuple[object, int]:
    value, end = _SHAPE(content, index)
    pending = [(value, 1)]
    while pending:
        node, depth = pending.pop()
        _check_depth(depth)
        pending.extend((child, depth + 1) for child in node if isinstance(child, list))
    return value, end


def _last_json_span(content: str) -> str | None:
    size = _checked_size(len(content))
    # Each ancestor contributes a distinct "[" or a colon before a container.
    # At depth > limit at least one of these markers lies at index >= limit - 1.
    late = MAX_JSON_DEPTH - 1
    deep = size > 2 * MAX_JSON_DEPTH and (
        content.find("[", late) >= 0
        or (content.find(":", late) >= 0 and _NESTED_VALUE.search(content, late) is not None)
    )
    decode = _decode_nested if deep else _DECODE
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
            _, end = decode(content, index)
        except json.JSONDecodeError:
            remaining_work -= size - index
            position = index + 1
            continue
        except RecursionError as exc:
            raise ValueError("JSON extraction nesting limit exceeded") from exc
        remaining_work -= end - index
        last = content[index:end]
        position = end
    return last


@dataclass(slots=True, kw_only=True)
class _Delimiters:
    quoted: bool = False
    escaped: bool = False

    def _quote(self, token: str) -> None:
        if token == '"' and not self.escaped:
            self.quoted = not self.quoted
        self.escaped = token == "\\" and self.quoted and not self.escaped

    def _boundaries(self, chunk: str) -> Generator[int]:
        """Yield unquoted delimiters. An escape can span two chunks."""
        pos = 1 if self.escaped else 0
        self.escaped = False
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
        return part[: self._end(part)]

    def _end(self, part: str) -> int | None:
        for i in self._boundaries(part):
            self.depth += (part[i] in "{[") - (part[i] in "}]")
            if not self.depth:
                self.depth = -1  # Ignore the closing fence even if it arrives in another event.
                return i + 1
        return None


@dataclass(slots=True)
class _JSONStream(_Delimiters):
    """Select the final object or emit complete candidates while respecting Markdown fences."""

    single_model: bool
    prefer_fenced: bool
    group_candidates: bool
    in_fence: bool | None = None  # None until the first fence.
    ticks: int = 0
    size: int = 0
    stack: list[str] = field(default_factory=list)
    buffer: list[str] = field(default_factory=list)
    deferred: list[str] = field(default_factory=list)
    fallback: str | None = ""  # A valid candidate disables malformed-input recovery.

    def _parts(self, candidate: str) -> Iterable[str]:
        # The Iterable scanner can consume a whole candidate. Preserve the
        # character-sized chunks returned by public extraction by default.
        return (candidate,) if self.group_candidates else candidate

    def feed(self, chunk: str) -> Iterable[str]:
        self.size = _checked_size(self.size + len(chunk))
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
            self.quoted = char == '"'
            if self._closes_record(char):
                yield from self._candidate()

    def _closes_record(self, char: str) -> bool:
        if end := _CONTAINER_ENDS.get(char):
            self.stack.append(end)
            _check_depth(len(self.stack))
        elif char == self.stack[-1]:
            self.stack.pop()
        return not self.stack

    def _tick(self) -> Generator[str]:
        self.ticks += 1
        if self.ticks < 3:
            return
        if self.in_fence and self.buffer:
            yield from "".join(self.buffer)
        if self.prefer_fenced and self.in_fence is None:
            self.deferred.clear()
            self.fallback = ""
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
            if self.fallback is not None:
                self.fallback = text
            return ()
        self.fallback = None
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
            else:
                # Preserve snapshot boundaries when the entire response is a single record.
                yield from self.buffer if span == content.strip() else (span,)
            return
        for candidate in self.deferred:
            yield from self._parts(candidate)
        yield from "".join(self.buffer) or self.fallback or ""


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
